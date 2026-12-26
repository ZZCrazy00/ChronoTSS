#!/usr/bin/env python3
"""Unified CLI for the five-species Smart-seq+5' pipeline and safe intermediate cleanup."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from datetime import date
from pathlib import Path

from species_config import DEFAULT_DATA_ROOT, SPECIES, get_config


HERE = Path(__file__).resolve().parent
COMMANDS = {
    "reference": "prepare_genome.py",
    "tracks": "process_stranded_bw.py",
    "model-input": "prepare_paraclu.py",
    "validate": "validate_layout.py",
}


def allocated_bytes(path: Path) -> int:
    """Return disk usage in bytes without following symlinks."""
    if path.is_symlink() or path.is_file():
        return path.lstat().st_blocks * 512
    return sum(
        child.lstat().st_blocks * 512
        for child in path.rglob("*")
        if not child.is_dir()
    )


def cleanup_candidates(species: str, data_root: Path) -> list[tuple[Path, str]]:
    """List known removable intermediates while preserving raw data and final outputs."""
    config = get_config(species)
    root = config.species_dir(data_root).resolve()
    candidates: list[tuple[Path, str]] = []

    def add(path: Path, reason: str):
        """Add path to cleanup list only if it resides inside the species directory."""
        if path.exists() or path.is_symlink():
            resolved_parent = path.parent.resolve()
            if resolved_parent != root and root not in resolved_parent.parents:
                raise RuntimeError(f"cleanup target escapes species directory: {path}")
            candidates.append((path, reason))

    # Only list known peak-calling and temporary directories.
    for name in (
        "paraclu_peaks", "paraclu_peaks_official_v2", "full_depth_tmp",
    ):
        add(root / name, "peak, temporary or superseded depth product")

    raw = root / "raw_fastq"
    for name in (
        "Smartseq5", "aborted_tmp", "failed_official_attempt",
        "legacy_layout", "workflow_cache", "raw_fastq", "__pycache__",
    ):
        add(raw / name, "obsolete code, cache or failed temporary data")
    for name in (
        "download_fastq.py", "fastq_to_stranded_bw.py",
        "fastq_to_stranded_bw.sh", "fastq_to_stranded_bw.log",
        "fastq_to_stranded_bw.pid",
    ):
        add(raw / name, "obsolete species-local processing code/log")
    fastq_dir = raw / "fastq"
    if fastq_dir.exists():
        for path in fastq_dir.iterdir():
            if path.is_file() and not path.name.endswith(".fastq.gz"):
                add(path, "incomplete or non-FASTQ download artifact")

    # STAR indices are rebuildable; keep toplevel FASTA, FAI/sizes, and rRNA BED for provenance.
    reference = config.reference_dir(data_root)
    add(reference / "star_index", "rebuildable STAR index")
    stamp = reference / "assembly_accession.txt"
    if stamp.exists() and config.ncbi_accession:
        # Remove superseded GCF archive once the exact GCA assembly is ready.
        add(reference / f"{config.assembly}.fa.gz", "superseded RefSeq reference archive")
        add(reference / f"{config.assembly}.gff.gz", "superseded RefSeq annotation archive")
        add(
            root / f"{config.assembly}.gff.gz",
            "compatibility link to superseded RefSeq annotation",
        )
    for path in reference.iterdir() if reference.exists() else ():
        if path.name == "star_index.log":
            add(path, "rebuildable STAR log")
        elif path.name.startswith("GCF_") and path.name.endswith("_assembly_report.txt"):
            add(path, "superseded RefSeq assembly report")
        elif path.name.endswith(".partial"):
            add(path, "incomplete reference download")
        elif path.suffix in {".gff", ".gtf"}:
            add(path, "rebuildable uncompressed annotation derivative")

    primary_sizes = config.primary_sizes_path(data_root)
    chromosomes = config.chromosomes_dir(data_root)
    if primary_sizes.exists() and chromosomes.exists():
        with primary_sizes.open() as handle:
            expected = {f"{line.split()[0]}.fa.gz" for line in handle if line.strip()}
        for path in chromosomes.glob("chr*.fa.gz"):
            if path.name not in expected:
                add(path, "stale chromosome FASTA from a superseded reference")

    # Keep only stranded BigWigs and TSV manifests; BAM/BAI/bedGraph/logs are rebuildable.
    stranded = root / "stranded_bw"
    if stranded.exists():
        for path in stranded.rglob("*"):
            if not (path.is_file() or path.is_symlink()):
                continue
            relative = path.relative_to(stranded)
            final_bw = (
                len(relative.parts) == 2
                and path.name in {
                    f"{relative.parts[0]}.PlusStrand.rpm.bw",
                    f"{relative.parts[0]}.MinusStrand.rpm.bw",
                }
            )
            provenance = len(relative.parts) == 1 and path.suffix == ".tsv"
            if not final_bw and not provenance:
                add(path, "stranded-track intermediate")
        add(stranded / "bam", "per-sample BAM intermediates")
        add(stranded / "logs", "processing logs after successful validation")

    add(root / "read.py", "obsolete species-local helper")
    if species == "pig":
        for name in ("susScr11.fa.gz", "susScr11.gff.gz", "susScr11.chrom.sizes"):
            add(root / name, "obsolete susScr11 compatibility alias")

    # Skip children if their parent directory is already listed.
    ordered = sorted(candidates, key=lambda item: (len(item[0].parts), str(item[0])))
    result: list[tuple[Path, str]] = []
    for path, reason in ordered:
        if any(parent == path or parent in path.parents for parent, _ in result):
            continue
        result.append((path, reason))
    return result


def clean(species_names: list[str], data_root: Path, apply: bool):
    """Write cleanup audit table; delete entries only when apply=True."""
    all_targets = []
    for species in species_names:
        all_targets.extend(
            (species, path, reason, allocated_bytes(path))
            for path, reason in cleanup_candidates(species, data_root)
        )
    total = sum(row[3] for row in all_targets)
    audit_dir = HERE / "audits"
    audit_dir.mkdir(parents=True, exist_ok=True)
    mode = "applied" if apply else "dryrun"
    manifest = audit_dir / f"cleanup_manifest_{date.today().isoformat()}_{mode}.tsv"
    with manifest.open("w") as handle:
        handle.write("species\tallocated_bytes\treason\tpath\n")
        for species, path, reason, size in all_targets:
            handle.write(f"{species}\t{size}\t{reason}\t{path}\n")
    verb = "DELETE" if apply else "DRY-RUN"
    print(f"{verb}: {len(all_targets)} targets; {total / 2**30:.2f} GiB allocated")
    print(f"manifest: {manifest}")
    if not apply:
        return
    for _species, path, _reason, _size in all_targets:
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path)
        else:
            path.unlink(missing_ok=True)
    # Remove empty subdirectories left under stranded_bw.
    for species in species_names:
        stranded = get_config(species).species_dir(data_root) / "stranded_bw"
        if stranded.exists():
            for path in sorted(stranded.rglob("*"), reverse=True):
                if path.is_dir():
                    try:
                        path.rmdir()
                    except OSError:
                        pass
    print("cleanup complete")


def arguments():
    """Parse top-level arguments and forward remaining flags to subcommands."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=(*COMMANDS, "clean"))
    parser.add_argument("species", choices=(*SPECIES, "all"))
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument(
        "--apply", action="store_true",
        help="perform cleanup; without this flag clean only writes a dry-run manifest",
    )
    return parser.parse_known_args()


def main():
    """Run cleanup or dispatch to the requested pipeline step."""
    args, remainder = arguments()
    if args.command == "clean":
        if remainder:
            raise ValueError(f"unknown clean arguments: {' '.join(remainder)}")
        names = list(SPECIES) if args.species == "all" else [args.species]
        clean(names, args.data_root, args.apply)
        return
    if args.apply:
        raise ValueError("--apply is only valid with clean")
    names = list(SPECIES) if args.species == "all" else [args.species]
    if args.species == "all" and args.command != "validate":
        raise ValueError("species=all is supported only by validate and clean")
    for species in names:
        command = [
            sys.executable, HERE / COMMANDS[args.command], species,
            "--data-root", args.data_root, *remainder,
        ]
        subprocess.run([str(item) for item in command], check=True, env=os.environ.copy())


if __name__ == "__main__":
    main()
