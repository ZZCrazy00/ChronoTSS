"""Train from split NPZ files and matching Puffin-D caches, then export for predict.py."""
import argparse
import json
from pathlib import Path
import random
import shutil
import tempfile

import numpy as np
import torch

from train import SPLITS, digest, prepare_dataloaders, run_experiment, training_options


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=23)
    a = parser.parse_args()
    if a.out.exists() or min(a.epochs, a.batch_size, a.threads) < 1:
        parser.error("Use a new output directory and positive training settings")
    torch.set_num_threads(a.threads)
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=a.out.parent) as tmp:
        root = Path(tmp)
        # Keep input files read-only and recompute normalization on training rows only.
        for split in SPLITS:
            for suffix in ("data", "puffin_d_features"):
                name = f"{split}_{suffix}_2114bp.npz"
                (root / name).symlink_to((a.data_dir / name).resolve(strict=True))
        opts = training_options(["--data-dir", str(root), "--output-dir", str(root),
                                 "--device", a.device, "--epochs", str(a.epochs),
                                 "--batch-size", str(a.batch_size), "--seed", str(a.seed),
                                 "--workers", "0"])
        opts.species, opts.experiment_name, opts.sweep_id = "custom", "custom", "run"
        device = torch.device(a.device)
        datasets, loaders, mean, std = prepare_dataloaders(opts, device)
        run_experiment(opts, datasets, loaders, device, mean, std)
        model = root / "custom_run"
        stats = model / "puffin_train_channel_stats.npz"
        shutil.copyfile(root / stats.name, stats)
        config = model / "config.json"
        cfg = json.loads(config.read_text())
        for key in ("output_dir", "data_dir"):
            cfg.pop(key, None)
        cfg.update(checkpoint_sha256=digest(model / "best_model.pt"), stats_sha256=digest(stats))
        config.write_text(json.dumps(cfg, indent=2))
        model.rename(a.out)
    print(f"Saved model to {a.out}")


if __name__ == "__main__":
    main()
