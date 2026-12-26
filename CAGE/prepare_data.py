import argparse
from collections import defaultdict
from contextlib import ExitStack, closing
from pathlib import Path

import numpy as np
import py2bit
import pyBigWig
from tqdm import tqdm


from call_peak import STAGES


INPUT_SIZE, OUTPUT_SIZE = 2114, 1000
JITTER_MARGIN = 16
CACHE_INPUT_SIZE = INPUT_SIZE + 2 * JITTER_MARGIN
CACHE_OUTPUT_SIZE = OUTPUT_SIZE + 2 * JITTER_MARGIN
COMPLEMENT = str.maketrans("ACGTNacgtn", "TGCANtgcan")
BASE_TO_CHANNEL = np.full(256, -1, dtype=np.int8)
for channel, base in enumerate(b"ACGTacgt"):
    BASE_TO_CHANNEL[base] = channel % 4


def read_clusters(peak_dir):
    """Load the union of strand-specific Paraclu clusters across all stages."""
    clusters = set()
    for stage in tqdm(STAGES, desc="读取 peak", unit="stage"):
        with (peak_dir / f"{stage}_clusters.cut.txt").open() as handle:
            for line in handle:
                if not line.strip() or line.startswith("#"):
                    continue
                fields = line.split()
                clusters.add((fields[0], fields[1], int(fields[2]), int(fields[3])))
    return sorted(clusters)


def assign_summits(clusters, bigwigs):
    """Select each cluster's summit using max 12-stage summed same-strand signal."""
    grouped = defaultdict(list)
    for chrom, strand, start, end in clusters:
        grouped[(chrom, strand)].append((start - 1, end))  # Paraclu 1-based -> BED-like

    peaks = []
    for (chrom, strand), intervals in tqdm(grouped.items(), desc="确定 summit", unit="chrom/strand"):
        intervals.sort()
        strand_index = 0 if strand == "+" else 1

        # Accumulate the same float32 signal in stage order with one read per chromosome.
        aggregate = np.zeros(bigwigs[0][strand_index].chroms(chrom), dtype=np.float32)
        for pair in bigwigs:
            runs = pair[strand_index].intervals(chrom) or ()
            if not runs:
                continue
            left, right, value = np.asarray(runs).T
            left, right = left.astype(int), right.astype(int)
            if strand == "-":
                value = np.abs(value)
            single = right == left + 1
            aggregate[left[single]] += value[single].astype(np.float32)
            for j in np.flatnonzero(~single):
                aggregate[left[j]:right[j]] += np.float32(value[j])
        for start, end in intervals:
            offset = int(np.argmax(aggregate[start:end]))
            summit = start + offset + 1
            peaks.append((chrom, strand, summit, float(aggregate[summit - 1])))
    return peaks


def deduplicate_peaks(peaks, radius):
    """Merge nearby same-strand summits within radius, keeping the strongest."""
    grouped = defaultdict(list)
    for peak in peaks:
        grouped[peak[:2]].append(peak)

    result = []
    for group in grouped.values():
        group.sort(key=lambda peak: peak[2])
        current = [group[0]]
        for peak in group[1:]:
            if peak[2] - current[-1][2] < radius:
                current.append(peak)
            else:
                result.append(max(current, key=lambda item: item[3]))
                current = [peak]
        result.append(max(current, key=lambda item: item[3]))
    return sorted(result)


def get_sequence(genome, lengths, chrom, center, strand):
    center0 = center - 1
    start = center0 - CACHE_INPUT_SIZE // 2
    end = start + CACHE_INPUT_SIZE
    sequence = (
        "N" * max(0, -start)
        + genome.sequence(chrom, max(0, start), min(end, lengths[chrom]))
        + "N" * max(0, end - lengths[chrom])
    )
    return sequence if strand == "+" else sequence.translate(COMPLEMENT)[::-1]


def one_hot(sequence):
    channels = BASE_TO_CHANNEL[np.frombuffer(sequence.encode("ascii"), dtype=np.uint8)]
    result = np.zeros((4, len(sequence)), dtype=np.float32)
    valid = channels >= 0
    result[channels[valid], np.flatnonzero(valid)] = 1
    return result


def fill_profiles(bigwig, chrom, strand, positions, rows, y, stage):
    """Fill strand-oriented signal profiles for all peaks on one chromosome."""
    half = CACHE_OUTPUT_SIZE // 2
    chrom_length = bigwig.chroms()[chrom]
    query_start = max(0, int(positions[0]) - half)
    query_end = min(chrom_length, int(positions[-1]) + half)
    runs = bigwig.intervals(chrom, query_start, query_end) or ()
    if not runs:
        return
    starts, ends, _ = np.asarray(runs).T
    first_rows = np.searchsorted(positions, starts - half + 1)
    last_rows = np.searchsorted(positions, ends + half - 1, side="right")
    for j in np.flatnonzero(first_rows < last_rows):
        signal_start, signal_end, raw_value = runs[j]
        value = abs(float(raw_value)) if strand == "-" else float(raw_value)
        first = first_rows[j]
        last = last_rows[j]
        for index in range(first, last):
            window_start = int(positions[index]) - half
            start = max(signal_start, window_start)
            end = min(signal_end, window_start + CACHE_OUTPUT_SIZE)
            if start >= end:
                continue
            split, row = rows[index]
            left, right = start - window_start, end - window_start
            if strand == "+":
                y[split][row, stage, left:right] = value
            else:
                y[split][row, stage, CACHE_OUTPUT_SIZE - right:CACHE_OUTPUT_SIZE - left] = value


def main():
    parser = argparse.ArgumentParser(description="构建斑马鱼 CAGE 数据")
    parser.add_argument("--peak-dir", type=Path, default=Path("data/CAGE/processed"))
    parser.add_argument("--raw-dir", type=Path, default=Path("data/CAGE/raw"))
    parser.add_argument("--genome", type=Path, default=Path("data/CAGE/raw/danRer7.2bit"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/CAGE/input_data"))
    parser.add_argument("--dedup-radius", type=int, default=50)
    parser.add_argument("--val-chroms", nargs="*", default=["chr10"])
    parser.add_argument("--test-chroms", nargs="*", default=["chr8", "chr9"])
    args = parser.parse_args()

    if set(args.val_chroms) & set(args.test_chroms):
        parser.error("Validation and test chromosomes must be disjoint")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error("Select a new output directory")
    with ExitStack() as stack:
        bigwigs = [(
            stack.enter_context(pyBigWig.open(str(args.raw_dir / f"{stage}.plus.bw"))),
            stack.enter_context(pyBigWig.open(str(args.raw_dir / f"{stage}.minus.bw"))),
        ) for stage in STAGES]
        clusters = read_clusters(args.peak_dir)
        peaks = deduplicate_peaks(assign_summits(clusters, bigwigs), args.dedup_radius)
        print(f"cluster 并集: {len(clusters)}，strand/summit 去重后: {len(peaks)}")

        split_peaks = {"train": [], "val": [], "test": []}
        grouped = defaultdict(list)
        for chrom, strand, center, score in peaks:
            split = "test" if chrom in args.test_chroms else "val" if chrom in args.val_chroms else "train"
            row = len(split_peaks[split])
            split_peaks[split].append((chrom, strand, center, score))
            grouped[(chrom, strand)].append((center - 1, split, row))

        x = {s: np.zeros((len(p), 4, CACHE_INPUT_SIZE), np.float32) for s, p in split_peaks.items()}
        y = {s: np.zeros((len(p), len(STAGES), CACHE_OUTPUT_SIZE), np.float32) for s, p in split_peaks.items()}
        genome = stack.enter_context(closing(py2bit.open(str(args.genome))))
        lengths = genome.chroms()

        for (chrom, strand), records in tqdm(grouped.items(), desc="构建数据", unit="chrom/strand"):
            records.sort()
            positions = np.asarray([item[0] for item in records], dtype=np.int64)
            rows = [(item[1], item[2]) for item in records]
            for position, split, row in records:
                x[split][row] = one_hot(get_sequence(genome, lengths, chrom, position + 1, strand))
            strand_index = 0 if strand == "+" else 1
            for stage, handles in enumerate(bigwigs):
                fill_profiles(handles[strand_index], chrom, strand, positions, rows, y, stage)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for split, items in split_peaks.items():
        output = args.output_dir / f"{split}_data_{INPUT_SIZE}bp.npz"
        np.savez_compressed(
            output, X=x[split], Y=y[split],
            chrom=np.asarray([p[0] for p in items]),
            strand=np.asarray([p[1] for p in items]),
            center=np.asarray([p[2] for p in items], dtype=np.int64),
            summit_score=np.asarray([p[3] for p in items], dtype=np.float32),
            stages=np.asarray(STAGES), input_size=INPUT_SIZE, output_size=OUTPUT_SIZE,
            jitter_margin=JITTER_MARGIN,
        )
        print(f"{split}: X{x[split].shape}, Y{y[split].shape} -> {output}")


if __name__ == "__main__":
    main()
