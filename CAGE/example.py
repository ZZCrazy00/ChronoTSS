"""Make a tiny real training subset and one held-out FASTA for a software check."""
import argparse
from contextlib import closing
from pathlib import Path

import numpy as np
import py2bit

from features import window


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=Path("data/CAGE/input_data"))
    p.add_argument("--genome", type=Path, default=Path("data/CAGE/raw/danRer7.2bit"))
    p.add_argument("--out", type=Path, default=Path("work/cage_example"))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    for split, n in [("train", 6), ("val", 2), ("test", 2)]:
        name = f"{split}_data_2114bp.npz"
        with np.load(args.data_dir / name) as data:
            strand = data["strand"]
            idx = np.concatenate([np.flatnonzero(strand == s)[:n // 2] for s in "+-"])
            if len(idx) != n:
                raise ValueError("Need both strands in each split")
            per_site = {"X", "Y", "chrom", "strand", "center", "summit_score"}
            subset = {k: data[k][idx] if k in per_site else data[k] for k in data.files}
            np.savez_compressed(args.out / name, **subset)
    chrom, center = subset["chrom"][0], subset["center"][0]
    with closing(py2bit.open(str(args.genome))) as genome:
        seq = window(genome, genome.chroms(), chrom, center)
    (args.out / "query.fa").write_text(f">{chrom}_{center}_plus\n{seq}\n")


if __name__ == "__main__":
    main()
