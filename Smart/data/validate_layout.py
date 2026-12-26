#!/usr/bin/env python3
"""Tiered validation for retained Smart-seq+5' pipeline artifacts."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import zipfile
from pathlib import Path

import numpy as np
import pyBigWig

from species_config import (
    DEFAULT_DATA_ROOT, SPECIES, geo_stage, get_config, parse_stage,
)


LEVELS = {"config": 0, "raw": 1, "reference": 2, "tracks": 3, "input": 4, "features": 5, "all": 5}


def require(condition, message):
    """Assert condition with a descriptive error message."""
    if not condition:
        raise RuntimeError(message)


def array_shape(path: Path, key: str):
    """Read an NPY member header inside an NPZ without loading the array."""
    with zipfile.ZipFile(path) as archive, archive.open(f"{key}.npy") as handle:
        version = np.lib.format.read_magic(handle)
        if version == (1, 0):
            shape, _, _ = np.lib.format.read_array_header_1_0(handle)
        else:
            shape, _, _ = np.lib.format.read_array_header_2_0(handle)
    return shape


def expected_chromosomes(config, data_root: Path):
    """Infer model chromosomes from primary sizes or per-chromosome FASTAs."""
    sizes = config.primary_sizes_path(data_root)
    if sizes.exists():
        with sizes.open() as handle:
            return tuple(line.split()[0] for line in handle if line.strip())
    directory = config.chromosomes_dir(data_root)
    return tuple(path.name[:-6] for path in sorted(directory.glob("chr*.fa.gz")))


def configured_samples(config, data_root: Path):
    """Return manifest records matching configured species stages."""
    with config.runs_path(data_root).open(newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    return [row for row in rows if parse_stage(config, row["sample_title"]) is not None]


def validate_raw(config, data_root: Path):
    """Verify each manifest FASTQ exists and matches its expected compressed size."""
    fastq_dir = config.species_dir(data_root) / "raw_fastq/fastq"
    manifest = config.species_dir(data_root) / "raw_fastq/fastq_manifest.tsv"
    expected = {}
    if manifest.exists():
        with manifest.open(newline="") as handle:
            for row in csv.DictReader(handle, delimiter="\t"):
                expected[row["filename"]] = int(row["bytes"])
    else:
        with config.runs_path(data_root).open(newline="") as handle:
            for row in csv.DictReader(handle, delimiter="\t"):
                urls = row["fastq_ftp"].split(";")
                sizes = row["fastq_bytes"].split(";")
                for url, size in zip(urls, sizes):
                    expected[url.rsplit("/", 1)[-1]] = int(size)
    require(expected, f"no FASTQ manifest records for {config.key}")
    # Mouse has one rebuilt gzip with valid reads but a different container checksum; recorded in effective manifest.
    effective = {}
    effective_path = config.species_dir(data_root) / "raw_fastq/fastq_md5_effective.txt"
    if effective_path.exists():
        for line in effective_path.read_text().splitlines():
            checksum, name = line.split(None, 1)
            effective[Path(name.strip()).name] = checksum
    missing = []
    for name, size in expected.items():
        path = fastq_dir / name
        if not path.exists():
            missing.append(name)
            continue
        if path.stat().st_size != size:
            accepted = effective.get(name)
            digest = hashlib.md5()  # nosec: data-integrity check, not security
            if accepted:
                with path.open("rb") as handle:
                    for block in iter(lambda: handle.read(16 * 1024 * 1024), b""):
                        digest.update(block)
            if not accepted or digest.hexdigest() != accepted:
                missing.append(name)
    require(not missing, f"missing/wrong-size FASTQs ({len(missing)}): {missing[:5]}")
    print(f"raw FASTQ OK: {len(expected)} files (byte sizes match manifest)")


def validate_reference(config, data_root: Path, star_index: Path | None = None):
    """Validate model chromosome FASTAs and full reference + ERCC dictionary."""
    directory = config.chromosomes_dir(data_root)
    fastas = sorted(directory.glob("chr*.fa.gz"))
    primary_sizes = config.primary_sizes_path(data_root)
    with primary_sizes.open() as handle:
        expected_model_names = {line.split()[0] for line in handle if line.strip()}
    require(
        {path.name[:-6] for path in fastas} == expected_model_names,
        f"model chromosome FASTAs differ from {primary_sizes}",
    )
    for path in fastas:
        with gzip.open(path, "rt") as handle:
            require(handle.readline().strip() == f">{path.name[:-6]}", f"bad FASTA header: {path}")
    names = {path.name[:-6] for path in fastas}
    require(set(config.autosomes) <= names, f"missing autosome FASTAs for {config.key}")
    fasta = config.fasta_path(data_root)
    fai = Path(str(fasta) + ".fai")
    star_names = (star_index or config.star_index(data_root)) / "chrNameLength.txt"
    if fasta.exists() and fai.exists() and star_names.exists():
        reference_lengths = {}
        with fai.open() as handle:
            for line in handle:
                sequence, length = line.split("\t", 2)[:2]
                reference_lengths[sequence] = int(length)
        ercc = config.reference_dir(data_root) / "ERCC92.fa"
        require(ercc.exists(), f"missing ERCC reference: {ercc}")
        sequence = None
        with ercc.open() as handle:
            for line in handle:
                if line.startswith(">"):
                    sequence = line[1:].split()[0]
                    reference_lengths[sequence] = 0
                elif sequence:
                    reference_lengths[sequence] += len(line.strip())
        with star_names.open() as handle:
            indexed = {
                fields[0]: int(fields[1])
                for line in handle if len(fields := line.split()) >= 2
            }
        require(indexed == reference_lengths, "STAR index is not full assembly + ERCC92")
        official = next(
            iter(sorted((config.species_dir(data_root) / "bw").glob(
                "*FivePrime_BothStrands*.bw"
            ))), None,
        )
        if official:
            with pyBigWig.open(str(official)) as handle:
                require(
                    handle.chroms() == reference_lengths,
                    "reference/ERCC sequence names or lengths differ from official GEO BigWig",
                )
        rrna = config.rrna_path(data_root)
        require(rrna.exists() and rrna.stat().st_size, f"missing RepeatMasker rRNA BED: {rrna}")
        print(
            f"reference OK: {len(fastas)} model FASTAs; "
            f"{len(reference_lengths)} official-matched STAR sequences"
        )
    else:
        print(f"reference OK: {len(fastas)} chromosome FASTAs (compact layout)")


def validate_official_downloads(config, data_root: Path):
    """Validate official GEO count files, archives, and BothStrands BigWigs."""
    species_dir = config.species_dir(data_root)
    prefix = f"GSE225056_{config.title_prefix}"
    count_path = species_dir / f"{prefix}_count_5prime.txt.gz"
    archive = species_dir / f"{prefix}_norRNA.rpm.bw.tar.gz"
    require(count_path.exists() and count_path.stat().st_size, f"missing GEO counts: {count_path}")
    require(archive.exists() and archive.stat().st_size, f"missing GEO BigWig archive: {archive}")
    with gzip.open(count_path, "rb") as handle:
        require(bool(handle.read(1)), f"empty GEO counts: {count_path}")
    tracks = sorted((species_dir / "bw").glob("*.bw"))
    expected_count = 2 * len(config.stages)
    require(
        len(tracks) == expected_count,
        f"expected {expected_count} official BigWigs, found {len(tracks)}",
    )
    for path in tracks:
        with pyBigWig.open(str(path)) as handle:
            require(bool(handle.chroms()), f"invalid official BigWig: {path}")
    print(f"official GEO OK: {len(tracks)} BigWigs")


def validate_tracks(config, data_root: Path, expected, stranded: Path | None = None):
    """Validate per-stage plus/minus BigWigs and chromosome sets."""
    species_dir = config.species_dir(data_root)
    stranded = stranded or species_dir / "stranded_bw"
    for stage in config.stages:
        directory = stranded / stage
        for strand in ("Plus", "Minus"):
            path = directory / f"{stage}.{strand}Strand.rpm.bw"
            require(path.exists() and path.stat().st_size > 384, f"missing stranded BigWig: {path}")
            with pyBigWig.open(str(path)) as handle:
                require(set(handle.chroms()) == set(expected), f"wrong chromosomes: {path}")
    print(f"stranded tracks OK: {2 * len(config.stages)} final BigWigs")


def load_aliases(path: Path):
    """Read official sequence name to canonical chromosome mapping."""
    with path.open(newline="") as handle:
        return {
            row["source"]: row["chromosome"]
            for row in csv.DictReader(handle, delimiter="\t")
        }


def compare_official(config, data_root: Path, stranded: Path, bin_size: int):
    """Compare Plus+Minus tracks against GEO BothStrands on canonical autosomes."""
    aliases = load_aliases(config.species_dir(data_root) / "chrom_aliases.tsv")
    rows = []
    for stage in config.stages:
        official_stage = geo_stage(config, stage)
        official_path = (
            config.species_dir(data_root) / "bw" /
            f"{config.title_prefix}_{official_stage}.FivePrime_BothStrands."
            "Primary.Unique.Read2.sorted.norRNA.rpm.bw"
        )
        plus_path = stranded / stage / f"{stage}.PlusStrand.rpm.bw"
        minus_path = stranded / stage / f"{stage}.MinusStrand.rpm.bw"
        official_values, split_values = [], []
        with (
            pyBigWig.open(str(official_path)) as official,
            pyBigWig.open(str(plus_path)) as plus,
            pyBigWig.open(str(minus_path)) as minus,
        ):
            official_chroms = official.chroms()
            for source, chromosome in aliases.items():
                if chromosome not in config.autosomes or source not in official_chroms:
                    continue
                length = official_chroms[source]
                require(
                    plus.chroms().get(chromosome) == length
                    and minus.chroms().get(chromosome) == length,
                    f"length mismatch for {config.key} {source}/{chromosome}",
                )
                bins = max(1, (length + bin_size - 1) // bin_size)
                for handle, target in (
                    (official, official_values), (plus, split_values),
                ):
                    values = handle.stats(
                        source if handle is official else chromosome,
                        0, length, type="sum", nBins=bins, exact=True,
                    )
                    target.extend(0.0 if value is None else value for value in values)
                minus_values = minus.stats(
                    chromosome, 0, length, type="sum", nBins=bins, exact=True,
                )
                split_values[-bins:] = [
                    value + (0.0 if extra is None else extra)
                    for value, extra in zip(split_values[-bins:], minus_values)
                ]
        official_array = np.asarray(official_values, dtype=np.float64)
        split_array = np.asarray(split_values, dtype=np.float64)
        positive = (official_array != 0) | (split_array != 0)
        correlation = float(np.corrcoef(
            official_array[positive], split_array[positive],
        )[0, 1])
        official_sum, split_sum = official_array.sum(), split_array.sum()
        relative_l1 = float(
            np.abs(official_array - split_array).sum() / max(official_sum, 1e-12)
        )
        row = (config.key, stage, correlation, split_sum / official_sum, relative_l1)
        rows.append(row)
        print(
            f"official comparison: {stage}: r={correlation:.6f}; "
            f"sum_ratio={split_sum / official_sum:.6f}; rel_L1={relative_l1:.6f}"
        )
    return rows


def validate_input(config, data_root: Path, include_features: bool,
                   input_dir: Path | None = None):
    """Validate model NPZ shapes, stage order, chromosome splits, and optional Puffin features."""
    input_dir = input_dir or config.species_dir(data_root) / "input_data"
    split_sizes = {}
    for split in ("train", "val", "test"):
        path = input_dir / f"{split}_data_2114bp.npz"
        require(path.exists(), f"missing {path}")
        x_shape, y_shape = array_shape(path, "X"), array_shape(path, "Y")
        require(x_shape[1:] == (4, 2146), f"wrong X shape: {path}: {x_shape}")
        require(y_shape[1:] == (len(config.stages), 1032), f"wrong Y shape: {path}: {y_shape}")
        require(x_shape[0] == y_shape[0], f"X/Y row mismatch: {path}")
        with np.load(path) as data:
            require(tuple(data["stages"].astype(str)) == config.stages, f"wrong stages: {path}")
            chroms = set(data["chrom"].astype(str))
        if split == "val":
            require(chroms <= set(config.val_chroms), f"wrong val chromosomes: {chroms}")
        elif split == "test":
            require(chroms <= set(config.test_chroms), f"wrong test chromosomes: {chroms}")
        split_sizes[split] = x_shape[0]
        if include_features:
            feature = input_dir / f"{split}_puffin_d_features_2114bp.npz"
            require(feature.exists(), f"missing {feature}")
            feature_shape = array_shape(feature, "puffin_hidden")
            require(feature_shape == (x_shape[0], 64, 1032), f"wrong Puffin shape: {feature_shape}")
    if include_features:
        stats = input_dir / "puffin_train_channel_stats.npz"
        require(stats.exists(), f"missing {stats}")
        with np.load(stats) as data:
            require(data["mean"].shape == (64,) and data["std"].shape == (64,), "wrong Puffin stats")
            require(np.isfinite(data["mean"]).all() and np.isfinite(data["std"]).all(), "non-finite stats")
    label = "input + Puffin" if include_features else "input"
    print(f"{label} OK: {split_sizes}")


def arguments():
    """Parse validation level, directories, and track comparison options."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("species", choices=SPECIES)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--level", choices=LEVELS, default="all")
    parser.add_argument("--stranded-dir", type=Path)
    parser.add_argument(
        "--input-dir", type=Path,
        help="validate a candidate model-input directory before replacing input_data",
    )
    parser.add_argument(
        "--star-index", type=Path,
        help="validate a temporary/local STAR index instead of the configured one",
    )
    parser.add_argument("--compare-official", action="store_true")
    parser.add_argument("--comparison-output", type=Path)
    parser.add_argument("--comparison-bin-size", type=int, default=100_000)
    return parser.parse_args()


def main():
    """Run cumulative validation checks up to the requested level."""
    args = arguments()
    config = get_config(args.species)
    target = LEVELS[args.level]
    samples = configured_samples(config, args.data_root)
    print(
        f"config OK: {config.key}; stages={len(config.stages)}; "
        f"configured samples={len(samples)}; autosomes={config.autosome_count}"
    )
    if target == 0:
        return
    validate_raw(config, args.data_root)
    if target == 1:
        return
    validate_reference(config, args.data_root, args.star_index)
    expected = expected_chromosomes(config, args.data_root)
    if target >= 3:
        validate_official_downloads(config, args.data_root)
        stranded = args.stranded_dir or config.species_dir(args.data_root) / "stranded_bw"
        validate_tracks(config, args.data_root, expected, stranded)
        if args.compare_official:
            rows = compare_official(
                config, args.data_root, stranded, args.comparison_bin_size,
            )
            if args.comparison_output:
                args.comparison_output.parent.mkdir(parents=True, exist_ok=True)
                with args.comparison_output.open("w") as handle:
                    handle.write("species\tstage\tpearson_r\tsum_ratio\trelative_l1\n")
                    for row in rows:
                        handle.write(
                            f"{row[0]}\t{row[1]}\t{row[2]:.9g}\t"
                            f"{row[3]:.9g}\t{row[4]:.9g}\n"
                        )
    if target >= 4:
        validate_input(config, args.data_root, target >= 5, args.input_dir)
    print(f"{config.key}: validation complete through {args.level}")


if __name__ == "__main__":
    main()
