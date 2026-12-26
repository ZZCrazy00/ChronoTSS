#!/usr/bin/env python3
"""Run Paraclu peak calling for a species and build model-ready NPZ splits."""

from __future__ import annotations

import argparse
from pathlib import Path

from peak_utils import (
    call_paraclu, deduplicate_summits, extract_profiles, merge_intervals,
    open_bigwigs, peak_summits, read_clusters, save_splits,
)
from species_config import DEFAULT_DATA_ROOT, SPECIES, get_config


DEFAULT_TOOLS = Path("/usr/local/bin")


def arguments():
    """Parse peak-calling thresholds, paths, and chromosome split options."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("species", choices=SPECIES)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--fasta-dir", type=Path)
    parser.add_argument("--bigwig-dir", type=Path)
    parser.add_argument("--peak-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--paraclu", type=Path, default=DEFAULT_TOOLS / "paraclu")
    parser.add_argument("--paraclu-cut", type=Path, default=DEFAULT_TOOLS / "paraclu-cut")
    parser.add_argument("--min-value", type=float, default=1.0)
    parser.add_argument("--max-length", type=int, default=200)
    parser.add_argument("--density-rise", type=float, default=2.0)
    parser.add_argument("--dedup-radius", type=int, default=50)
    parser.add_argument("--val-chroms", nargs="+")
    parser.add_argument("--test-chroms", nargs="+")
    parser.add_argument("--check-config", action="store_true")
    return parser.parse_args()


def main():
    """Run per-stage peak calling, cross-stage union, summit assignment, and window extraction."""
    args = arguments()
    config = get_config(args.species)
    species_dir = config.species_dir(args.data_root)
    args.fasta_dir = args.fasta_dir or config.chromosomes_dir(args.data_root)
    args.bigwig_dir = args.bigwig_dir or species_dir / "stranded_bw"
    args.peak_dir = args.peak_dir or species_dir / "paraclu_peaks"
    args.output_dir = args.output_dir or species_dir / "input_data"
    args.val_chroms = args.val_chroms or list(config.val_chroms)
    args.test_chroms = args.test_chroms or list(config.test_chroms)
    if args.check_config:
        print(
            f"species={config.key}\nstages={','.join(config.stages)}\n"
            f"autosomes={','.join(config.autosomes)}\nfasta={args.fasta_dir}\n"
            f"bigwig={args.bigwig_dir}\npeaks={args.peak_dir}\noutput={args.output_dir}"
        )
        return

    stack, bigwigs = open_bigwigs(args.bigwig_dir, config.stages)
    with stack:
        # Call peaks per stage before taking the union so weak stage-specific sites are preserved.
        clusters = []
        for stage, handles in zip(config.stages, bigwigs):
            path = call_paraclu(
                stage, handles, args.peak_dir, args.paraclu, args.paraclu_cut,
                config.autosomes, args.min_value, args.max_length,
                args.density_rise,
            )
            clusters.extend(read_clusters(path, config.autosomes))
        merged = merge_intervals(clusters)
        sites = deduplicate_summits(
            peak_summits(merged, bigwigs), args.dedup_radius,
        )
        profiles = extract_profiles(sites, bigwigs)
    if not sites:
        raise RuntimeError("Paraclu produced no usable summits")
    print(
        f"clusters={len(clusters):,}; merged={len(merged):,}; "
        f"summits={len(sites):,}", flush=True,
    )
    save_splits(
        sites, profiles, args.fasta_dir, args.output_dir, config.stages,
        args.val_chroms, args.test_chroms,
        f"{config.key}_{len(config.stages)}_stage_Paraclu_peak_union_"
        "stranded_FivePrime_RPM",
    )


if __name__ == "__main__":
    main()
