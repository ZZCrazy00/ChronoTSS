"""Discover motifs from ChronoTSS hypothetical EIG scores."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="EIG .npz from attribution.py")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-seqlets", type=int, default=1000000)
    args = parser.parse_args(argv)
    exe = shutil.which("modisco")
    if not exe:
        parser.error("Activate the environment and run python -m pip install -r requirements.txt")
    if args.out.exists() or args.max_seqlets < 1:
        parser.error("Use a new directory and a positive seqlet cap")
    with np.load(args.input) as z:
        x, h = z["one_hot"], z["hypothetical"]
    if x.shape != h.shape or x.ndim != 3 or x.shape[1:] != (4, 1000):
        parser.error("Expected matching N x 4 x 1000 one_hot and hypothetical arrays")
    if not np.isfinite(h).all() or not np.isin(x, [0, 1]).all() or (x.sum(1) > 1).any():
        parser.error("Invalid one-hot DNA or nonfinite EIG scores")
    if len(x) < 2:
        parser.error("One site is insufficient. Use a cohort or examples/workflow/mouse_oocyte_eig.npz")
    import hdf5plugin  # register HDF5 filters before reading results
    from Smart.downstream_analysis.motif_analysis import export_patterns_and_meme
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as folder:
        tmp = Path(folder)
        dest = tmp / "motifs"
        dest.mkdir()
        result = dest / "modisco_results.h5"
        np.save(tmp / "dna.npy", x)
        np.save(tmp / "eig.npy", h)
        subprocess.run([sys.executable, exe, "motifs", "-s", str(tmp / "dna.npy"),
                        "-a", str(tmp / "eig.npy"), "-w", "1000", "-n", str(args.max_seqlets),
                        "-o", str(result), "-v"], check=True)
        patterns = export_patterns_and_meme(result, dest)
        dest.rename(args.out)
    print(f"Exported {len(patterns)} patterns to {args.out}")


if __name__ == "__main__":
    main()
