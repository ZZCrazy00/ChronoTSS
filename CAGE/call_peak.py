import argparse
import subprocess
from pathlib import Path

import pyBigWig


STAGES = [
    "unfertilized.egg",
    "fertilized.egg",
    "64cells",
    "512cells",
    "high",
    "oblong",
    "sphere.dome",
    "30p.dome",
    "shield",
    "somites",
    "prim6",
    "prim20",
]


def write_paraclu_input(stage: str, raw_dir: Path, output: Path) -> None:
    """Convert the plus/minus BigWig files to Paraclu's text format."""
    with output.open("w", buffering=8 * 1024 * 1024) as handle:
        for strand, symbol in (("plus", "+"), ("minus", "-")):
            with pyBigWig.open(str(raw_dir / f"{stage}.{strand}.bw")) as bigwig:
                for chrom in bigwig.chroms():
                    for start, end, value in bigwig.intervals(chrom) or ():
                        value = abs(float(value))
                        if value > 0:
                            handle.writelines(
                                f"{chrom}\t{symbol}\t{position + 1}\t{value}\n"
                                for position in range(start, end)
                            )


def call_peaks(stage: str, args: argparse.Namespace) -> None:
    paraclu_input = args.output_dir / f"{stage}_paraclu_input.txt"
    clusters = args.output_dir / f"{stage}_clusters.txt"
    cut_clusters = args.output_dir / f"{stage}_clusters.cut.txt"

    print(f"[{stage}] creating Paraclu input", flush=True)
    write_paraclu_input(stage, args.raw_dir, paraclu_input)

    print(f"[{stage}] calling peaks", flush=True)
    with clusters.open("w") as output:
        subprocess.run([
            args.paraclu, str(args.min_value), str(paraclu_input)
        ], stdout=output, check=True,
        )

    with cut_clusters.open("w") as output:
        subprocess.run([
                args.paraclu_cut,
                "-l", str(args.max_length),
                "-d", str(args.density_rise),
                str(clusters),
            ], stdout=output, check=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Call CAGE peaks with Paraclu")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/CAGE/raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/CAGE/processed"))
    parser.add_argument("--min-value", type=float, default=1.0)
    parser.add_argument("--max-length", type=int, default=200)
    parser.add_argument("--density-rise", type=float, default=2.0)
    parser.add_argument("--paraclu", default="paraclu")
    parser.add_argument("--paraclu-cut", default="paraclu-cut")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for stage in STAGES:
        call_peaks(stage, args)


if __name__ == "__main__":
    main()
