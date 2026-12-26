"""训练DNA局部特征与Puffin-D全局特征融合模型。"""

import argparse
import random
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from dataset import prepare_dataloaders
from trainer import run_experiment


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "data"))
from species_config import SPECIES  # noqa: E402


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--species", choices=SPECIES, default="pig")
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, default=HERE.parent / "results")
    parser.add_argument("--experiment-name")
    parser.add_argument(
        "--resume-experiment", type=Path,
        help=(
            "resume an interrupted experiment directory; a full last_state.pt "
            "is used when available, otherwise the best checkpoint and history "
            "provide a safe warm restart"
        ),
    )
    parser.add_argument(
        "--device", default="cuda:0" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--channels", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--attention-heads", type=int, default=4)
    parser.add_argument("--attention-window", type=int, default=33)
    parser.add_argument("--activity-weight", type=float, default=0.1)
    parser.add_argument("--count-weight", type=float, default=0.5)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--persistent-workers", action=argparse.BooleanOptionalAction, default=True,
        help="reuse data-loader workers between epochs for large in-memory NPZ files",
    )
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--min-delta", type=float, default=0.0)
    parser.add_argument("--jitter-bp", type=int, default=16)
    parser.add_argument("--jitter-fraction", type=float, default=1.0)
    args = parser.parse_args(argv)
    if args.data_dir is None:
        args.data_dir = HERE.parent / "data/Smart" / args.species / "input_data"
    if args.experiment_name is None:
        args.experiment_name = f"Smart/{args.species}/bpnet_puffin_attention_final"
    return args


def main():
    args = parse_args()
    args.sweep_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device(args.device)
    datasets, loaders, mean, std = prepare_dataloaders(args, device)
    run_experiment(args, datasets, loaders, device, mean, std)


if __name__ == "__main__":
    main()
