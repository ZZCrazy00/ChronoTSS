"""Train a ChronoTSS model from 100 kb windows and aligned stage profiles."""
import argparse
import json
from pathlib import Path
import random
import shutil
import tempfile

import numpy as np
import torch

from predict import bed_records, digest, encode, fasta_records, load_weights, pf, puffin_path
from Smart.main import parse_args as training_options
from dataset import prepare_dataloaders
from trainer import run_experiment

SPLITS = ("train", "val", "test")


def signals(path):
    with np.load(path) as a:
        ids, split, stages = (a[k].astype(str) for k in ("ids", "split", "stages"))
        y = a["Y"].astype(np.float32, copy=False)
    if any(t.ndim != 1 for t in (ids, split, stages)):
        raise ValueError("ids, split and stages must be one-dimensional")
    if len(set(ids)) != len(ids) or len(set(stages)) != len(stages) or not len(stages):
        raise ValueError("Use unique site IDs and unique stage names")
    if any(not s.strip() for s in list(ids) + list(stages)):
        raise ValueError("Empty name in ids or stages")
    if len(split) != len(ids) or set(split) != set(SPLITS):
        raise ValueError("Assign every site to train, val or test and include all three sets")
    if y.shape != (len(ids), len(stages), 1000) or not np.isfinite(y).all() or (y < 0).any():
        raise ValueError("Y must contain finite nonnegative values shaped [sites, stages, 1000]")
    return ids, split, stages, y


@torch.inference_mode()
def prepare(args, folder):
    ids, splits, stages, y = signals(args.signals)
    records = (bed_records(args.bed, args.genome) if args.bed
               else fasta_records(args.fasta, args.strand or "+"))
    net = load_weights(pf.PuffinD(), puffin_path(args.puffin), args.device)
    lookup = {name: i for i, name in enumerate(ids)}
    x = np.memmap(folder/"x.bin", mode="w+", dtype="uint8", shape=(len(ids), 4, 2114))
    h = np.memmap(folder/"h.bin", mode="w+", dtype="float16", shape=(len(ids), 64, 1000))
    strands = np.empty(len(ids), dtype="U1")
    for name, strand, seq in records:
        if name not in lookup:
            raise ValueError(f"Unknown or repeated sequence ID: {name}")
        i = lookup.pop(name)
        dna = encode(seq, strand)
        strands[i] = strand
        x[i] = dna[:, 48943:51057]
        feats = net.forward_features(torch.from_numpy(dna[None]).to(args.device))
        h[i] = feats[0, :, 49500:50500].cpu().numpy()
        if not np.isfinite(h[i]).all():
            raise ValueError(f"Nonfinite features for {name}")
    if lookup:
        raise ValueError(f"Missing sequence for {next(iter(lookup))}")
    for split in SPLITS:
        take = splits == split
        # Each ID names a separate 100 kb reference window with a local anchor.
        meta = dict(chrom=ids[take], center=np.full(take.sum(), 50000), strand=strands[take],
                    jitter_margin=0)
        np.savez(folder/f"{split}_data_2114bp.npz", X=x[take], Y=y[take], stages=stages,
                 input_size=2114, output_size=1000, **meta)
        np.savez(folder/f"{split}_puffin_d_features_2114bp.npz", puffin_hidden=h[take], **meta)
        print(f"{split}: {take.sum()} sites", flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--fasta", type=Path)
    source.add_argument("--bed", type=Path, help="BED6 with unique site names")
    p.add_argument("--genome", type=Path)
    p.add_argument("--strand", choices=["+", "-"], help="FASTA strand, default +")
    p.add_argument("--signals", type=Path, required=True, help="NPZ with ids, split, stages, Y")
    p.add_argument("--out", type=Path, required=True, help="new model directory")
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--seed", type=int, default=23)
    p.add_argument("--puffin", type=Path)
    a = p.parse_args(argv)
    if bool(a.bed) != bool(a.genome) or (a.bed and a.strand):
        p.error("Use --bed with --genome, or --fasta with optional --strand")
    if a.out.exists() or min(a.epochs, a.threads, a.batch_size) < 1:
        p.error("Use a new output directory and positive training settings")
    torch.set_num_threads(a.threads)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=a.out.parent) as tmp:
        root = Path(tmp)
        prepare(a, root)
        # Reuse the paper trainer with fixed windows and no random jitter.
        opts = training_options(["--data-dir", str(root), "--output-dir", str(root),
                                 "--device", a.device, "--epochs", str(a.epochs),
                                 "--batch-size", str(a.batch_size), "--seed", str(a.seed),
                                 "--workers", "0", "--jitter-bp", "0"])
        opts.species, opts.experiment_name, opts.sweep_id = "custom", "custom", "run"
        random.seed(a.seed)
        np.random.seed(a.seed)
        torch.manual_seed(a.seed)
        device = torch.device(a.device)
        datasets, loaders, mean, std = prepare_dataloaders(opts, device)
        run_experiment(opts, datasets, loaders, device, mean, std)
        model = root/"custom_run"
        stats = model/"puffin_train_channel_stats.npz"
        shutil.copyfile(root/stats.name, stats)
        cfg = json.loads((model/"config.json").read_text())
        for key in ("output_dir", "data_dir"):
            cfg.pop(key, None)
        cfg.update(checkpoint_sha256=digest(model/"best_model.pt"), stats_sha256=digest(stats),
                   signals_sha256=digest(a.signals), sequences_sha256=digest(a.fasta or a.bed))
        (model/"config.json").write_text(json.dumps(cfg, indent=2))
        model.rename(a.out)
    print(f"Saved model to {a.out}")


if __name__ == "__main__":
    main()
