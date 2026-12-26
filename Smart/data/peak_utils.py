"""Utilities for Smart-seq+5' peak calling, signal extraction, and sequence windows."""

from __future__ import annotations

import gzip
import subprocess
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import pyBigWig
from tqdm import tqdm


# Pad 16 bp on each side of the 2114 bp DNA and 1000 bp profile for ±16 bp training jitter.
INPUT_SIZE = 2114
OUTPUT_SIZE = 1000
JITTER_MARGIN = 16
CACHE_INPUT = INPUT_SIZE + 2 * JITTER_MARGIN
CACHE_OUTPUT = OUTPUT_SIZE + 2 * JITTER_MARGIN
BASE_CHANNEL = np.full(256, -1, dtype=np.int8)
for _channel, _base in enumerate(b"ACGTacgt"):
    BASE_CHANNEL[_base] = _channel % 4
COMPLEMENT = str.maketrans("ACGTNacgtn", "TGCANtgcan")


def open_bigwigs(bigwig_dir: Path, stages):
    """Open plus/minus BigWigs for all stages in order."""
    stack = ExitStack()
    handles = []
    for stage in stages:
        stage_dir = bigwig_dir / stage
        handles.append((
            stack.enter_context(pyBigWig.open(str(stage_dir / f"{stage}.PlusStrand.rpm.bw"))),
            stack.enter_context(pyBigWig.open(str(stage_dir / f"{stage}.MinusStrand.rpm.bw"))),
        ))
    return stack, handles


def write_paraclu_input(plus_bw, minus_bw, output: Path, autosomes):
    """Expand non-zero stranded BigWigs into 1-based per-base Paraclu input."""
    with output.open("w", buffering=8 * 1024 * 1024) as handle:
        for bigwig, strand in ((plus_bw, "+"), (minus_bw, "-")):
            present = bigwig.chroms()
            for chrom in autosomes:
                if chrom not in present:
                    continue
                for start, end, value in bigwig.intervals(chrom) or ():
                    signal = abs(float(value))
                    if signal <= 0:
                        continue
                    for position in range(start, end):
                        handle.write(f"{chrom}\t{strand}\t{position + 1}\t{signal}\n")


def call_paraclu(stage, handles, peak_dir: Path, paraclu: Path,
                 paraclu_cut: Path, autosomes, min_value=1.0,
                 max_length=200, density_rise=2.0):
    """Run Paraclu and paraclu-cut for a single stage."""
    peak_dir.mkdir(parents=True, exist_ok=True)
    input_path = peak_dir / f"{stage}.paraclu_input.txt"
    clusters_path = peak_dir / f"{stage}.clusters.txt"
    cut_path = peak_dir / f"{stage}.clusters.cut.txt"
    outputs = (input_path, clusters_path, cut_path)
    if all(path.exists() and path.stat().st_size for path in outputs):
        print(f"REUSE PARACLU {stage}", flush=True)
        return cut_path
    print(f"PARACLU INPUT {stage}", flush=True)
    write_paraclu_input(*handles, input_path, autosomes)
    with clusters_path.open("w") as output:
        subprocess.run(
            [str(paraclu), str(min_value), str(input_path)],
            stdout=output, check=True,
        )
    with cut_path.open("w") as output:
        subprocess.run([
            str(paraclu_cut), "-l", str(max_length), "-d", str(density_rise),
            str(clusters_path),
        ], stdout=output, check=True)
    return cut_path


def read_clusters(path: Path, autosomes):
    """Read Paraclu clusters and convert starts from 1-based to 0-based."""
    allowed = set(autosomes)
    result = []
    with path.open() as handle:
        for line in handle:
            if not line.strip() or line.startswith("#"):
                continue
            fields = line.split()
            if len(fields) >= 4 and fields[0] in allowed:
                result.append((fields[0], fields[1], int(fields[2]) - 1, int(fields[3])))
    return result


def merge_intervals(intervals):
    """Merge overlapping or adjacent same-strand clusters across stages."""
    grouped = defaultdict(list)
    for chrom, strand, start, end in intervals:
        grouped[(chrom, strand)].append((start, end))
    result = []
    for (chrom, strand), values in grouped.items():
        values.sort()
        current_start, current_end = values[0]
        for start, end in values[1:]:
            if start > current_end:
                result.append((chrom, strand, current_start, current_end))
                current_start, current_end = start, end
            else:
                current_end = max(current_end, end)
        result.append((chrom, strand, current_start, current_end))
    return result


def peak_summits(clusters, bigwigs):
    """Select each merged cluster's summit by max summed same-strand signal."""
    peaks = []
    for chrom, strand, start, end in tqdm(clusters, desc="peak summits", unit="peak"):
        if end <= start:
            continue
        aggregate = np.zeros(end - start, dtype=np.float32)
        index = 0 if strand == "+" else 1
        for stage_handles in bigwigs:
            values = stage_handles[index].values(chrom, start, end, numpy=True)
            aggregate += np.nan_to_num(values, nan=0.0).astype(np.float32)
        offset = int(np.argmax(aggregate))
        peaks.append((chrom, strand, start + offset, float(aggregate[offset])))
    return peaks


def deduplicate_summits(peaks, radius=50):
    """Keep the strongest summit among nearby same-strand summits."""
    grouped = defaultdict(list)
    for peak in peaks:
        grouped[peak[:2]].append(peak)
    result = []
    for values in grouped.values():
        values.sort(key=lambda item: item[2])
        nearby = [values[0]]
        for peak in values[1:]:
            if peak[2] - nearby[-1][2] <= radius:
                nearby.append(peak)
            else:
                result.append(max(nearby, key=lambda item: item[3]))
                nearby = [peak]
        result.append(max(nearby, key=lambda item: item[3]))
    return sorted(result)


def bigwig_window(bigwig, chrom, center):
    """Extract a 1032 bp signal window centered on summit, zero-padded at edges."""
    start = int(center) - CACHE_OUTPUT // 2
    end = start + CACHE_OUTPUT
    chrom_size = bigwig.chroms(chrom)
    left, right = max(0, -start), max(0, end - chrom_size)
    values = np.zeros(CACHE_OUTPUT, dtype=np.float32)
    query_start, query_end = max(0, start), min(chrom_size, end)
    if query_end > query_start:
        queried = bigwig.values(chrom, query_start, query_end, numpy=True)
        values[left:CACHE_OUTPUT - right] = np.nan_to_num(queried, nan=0.0)
    return values


def extract_profiles(sites, bigwigs):
    """Extract all-stage profiles oriented 5'-to-3' (reversing minus strand)."""
    profiles = np.zeros((len(sites), len(bigwigs), CACHE_OUTPUT), dtype=np.float32)
    for row, (chrom, strand, center, *_) in enumerate(
            tqdm(sites, desc="profiles", unit="site")):
        index = 0 if strand == "+" else 1
        for stage, handles in enumerate(bigwigs):
            values = bigwig_window(handles[index], chrom, center)
            profiles[row, stage] = values if strand == "+" else values[::-1]
    return profiles


def load_chromosome(path: Path):
    """Read a single-record gzip FASTA as an uppercase string."""
    with gzip.open(path, "rt") as handle:
        next(handle)
        return "".join(line.strip() for line in handle).upper()


def sequence_window(sequence: str, center: int, strand: str):
    """Extract 2146 bp DNA, N-padded at edges and reverse-complemented on minus strand."""
    start = int(center) - CACHE_INPUT // 2
    end = start + CACHE_INPUT
    window = "N" * max(0, -start) + sequence[max(0, start):min(len(sequence), end)]
    window += "N" * max(0, end - len(sequence))
    return window if strand == "+" else window.translate(COMPLEMENT)[::-1]


def one_hot(sequence: str):
    """One-hot encode A/C/G/T as 4-channel uint8 (unknown bases all zero)."""
    channels = BASE_CHANNEL[np.frombuffer(sequence.encode("ascii"), dtype=np.uint8)]
    result = np.zeros((4, len(sequence)), dtype=np.uint8)
    valid = channels >= 0
    result[channels[valid], np.flatnonzero(valid)] = 1
    return result


def extract_sequences(sites, fasta_dir: Path):
    """Build one-hot sequences for all summits grouped by chromosome."""
    sequences = np.zeros((len(sites), 4, CACHE_INPUT), dtype=np.uint8)
    grouped = defaultdict(list)
    for row, site in enumerate(sites):
        grouped[site[0]].append((row, site))
    for chrom, records in tqdm(grouped.items(), desc="DNA", unit="chrom"):
        chromosome = load_chromosome(fasta_dir / f"{chrom}.fa.gz")
        for row, (_, strand, center, *_) in records:
            sequences[row] = one_hot(sequence_window(chromosome, center, strand))
    return sequences


def save_splits(sites, profiles, fasta_dir: Path, output_dir: Path, stages,
                val_chroms, test_chroms, source: str):
    """Split sites into train/val/test by chromosome and write compressed NPZs."""
    output_dir.mkdir(parents=True, exist_ok=True)
    sequences = extract_sequences(sites, fasta_dir)
    val_chroms, test_chroms = set(val_chroms), set(test_chroms)
    chroms = np.asarray([site[0] for site in sites])
    strands = np.asarray([site[1] for site in sites])
    centers = np.asarray([site[2] for site in sites], dtype=np.int64)
    scores = np.asarray([site[3] for site in sites], dtype=np.float32)
    for split in ("train", "val", "test"):
        if split == "val":
            rows = np.flatnonzero(np.isin(chroms, list(val_chroms)))
        elif split == "test":
            rows = np.flatnonzero(np.isin(chroms, list(test_chroms)))
        else:
            rows = np.flatnonzero(~np.isin(chroms, list(val_chroms | test_chroms)))
        path = output_dir / f"{split}_data_{INPUT_SIZE}bp.npz"
        temporary = Path(str(path) + ".partial")
        with temporary.open("wb") as handle:
            np.savez_compressed(
                handle, X=sequences[rows], Y=profiles[rows], chrom=chroms[rows],
                strand=strands[rows], center=centers[rows], summit_score=scores[rows],
                stages=np.asarray(stages), input_size=INPUT_SIZE,
                output_size=OUTPUT_SIZE, jitter_margin=JITTER_MARGIN,
                source=np.asarray(source),
            )
        temporary.replace(path)
        print(f"{split}: X{sequences[rows].shape}, Y{profiles[rows].shape} -> {path}", flush=True)
