"""Extract frozen Puffin-D features for 1-based CAGE summits on danRer7."""
import argparse
from contextlib import closing
from pathlib import Path
import sys

import numpy as np
import py2bit
import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from predict import encode, load_weights, pf, puffin_path


def window(genome, lengths, chrom, center):
    """Return a forward genomic window. CAGE stores one-based centers."""
    start = int(center) - 1 - 50000
    end = start + 100000
    n = lengths[chrom]
    if not 1 <= center <= n:
        raise ValueError(f"Invalid center {chrom}:{center}")
    return ("N" * max(0, -start) + genome.sequence(chrom, max(0, start), min(end, n))
            + "N" * max(0, end - n))


@torch.inference_mode()
def extract(split, args, genome, lengths, model):
    path = args.data_dir / f"{split}_data_2114bp.npz"
    out = args.data_dir / f"{split}_puffin_d_features_2114bp.npz"
    if out.exists():
        raise FileExistsError(out)
    with np.load(path) as data:
        meta = {k: data[k] for k in ("chrom", "center", "strand", "jitter_margin")}
        local = data["X"]
    width = 1000 + 2 * int(meta["jitter_margin"])
    features = np.empty((len(local), 64, width), dtype=np.float16)
    for i in tqdm(range(0, len(local), args.batch_size), desc=split):
        rows = slice(i, i + args.batch_size)
        batch = np.stack([encode(window(genome, lengths, chrom, center), strand)
                          for chrom, center, strand in zip(meta["chrom"][rows],
                          meta["center"][rows], meta["strand"][rows])])
        left = (100000 - local.shape[-1]) // 2
        if not np.array_equal(batch[:, :, left:left + local.shape[-1]], local[rows]):
            raise ValueError(f"Sequence or strand mismatch in {split} near row {i}")
        hidden = model.forward_features(torch.from_numpy(batch).to(args.device))
        crop = (hidden.shape[-1] - width) // 2
        features[rows] = hidden[..., crop:crop + width].cpu().numpy()
    if not np.isfinite(features).all():
        raise ValueError("Non-finite Puffin-D features")
    tmp = out.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, puffin_hidden=features, **meta)
    tmp.replace(out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=Path("data/CAGE/input_data"))
    p.add_argument("--genome", type=Path, default=Path("data/CAGE/raw/danRer7.2bit"))
    p.add_argument("--puffin", type=Path)
    p.add_argument("--device", default="cpu")
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--splits", nargs="+", choices=("train", "val", "test"),
                   default=["train", "val", "test"])
    args = p.parse_args()
    if args.batch_size < 1:
        p.error("Use a positive batch size")
    model = load_weights(pf.PuffinD(), puffin_path(args.puffin), args.device)
    with closing(py2bit.open(str(args.genome))) as genome:
        lengths = genome.chroms()
        for split in args.splits:
            extract(split, args, genome, lengths, model)


if __name__ == "__main__":
    main()
