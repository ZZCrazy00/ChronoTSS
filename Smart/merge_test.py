"""Jointly train on two species over shared stages and evaluate each test set separately."""

from __future__ import annotations

import argparse
import json
import random
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader

from cross_test import (
    DEFAULT_SPECIES,
    PROJECT_ROOT,
    StageSubsetDataset,
    infer_common_stages,
    metrics_dict,
    read_stage_labels,
    stage_indices,
)
from dataset import load_dataset, puffin_statistics
from loss import ProfileCountLoss
from model.bpnet_puffin_attention import BPNetPuffinAttention
from trainer import append_csv, run_epoch


class CombinedDataset(ConcatDataset):
    """ConcatDataset exposing model input/output shape metadata."""

    def __init__(self, datasets):
        super().__init__(datasets)
        first = datasets[0]
        self.input_shape = first.input_shape
        self.puffin_shape = first.puffin_shape
        self.target_shape = first.target_shape
        for dataset in datasets[1:]:
            shapes = (
                dataset.input_shape, dataset.puffin_shape, dataset.target_shape,
            )
            expected = (self.input_shape, self.puffin_shape, self.target_shape)
            if shapes != expected:
                raise ValueError(
                    f"合并数据维度不一致: {shapes} != {expected}"
                )


def make_loader(dataset, args, shuffle=False):
    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=shuffle,
        num_workers=args.workers,
        pin_memory=args.device_obj.type == "cuda",
        persistent_workers=args.persistent_workers and args.workers > 0,
    )


def pooled_puffin_statistics(
    train_datasets, data_dirs, cache_path: Path, species_pair,
):
    """Combine per-species training mean/std via weighted first and second moments without concatenating arrays."""
    means, seconds, weights, source_shapes = [], [], [], []
    for species in species_pair:
        raw_dataset = train_datasets[species].dataset
        stats_path = data_dirs[species] / "puffin_train_channel_stats.npz"
        mean, std = puffin_statistics(raw_dataset.puffin, stats_path)
        shape = tuple(int(value) for value in raw_dataset.puffin.shape)
        weight = shape[0] * shape[2]
        means.append(mean.astype(np.float64))
        seconds.append(std.astype(np.float64) ** 2 + mean.astype(np.float64) ** 2)
        weights.append(weight)
        source_shapes.append(shape)

    channel_counts = {len(mean) for mean in means}
    if len(channel_counts) != 1:
        raise ValueError("两个物种的 Puffin-D 通道数不一致")
    total_weight = float(sum(weights))
    pooled_mean = sum(mean * weight for mean, weight in zip(means, weights)) / total_weight
    pooled_second = (
        sum(second * weight for second, weight in zip(seconds, weights)) / total_weight
    )
    pooled_std = np.sqrt(np.maximum(pooled_second - pooled_mean ** 2, 1e-12))
    pooled_mean = pooled_mean.astype(np.float32)
    pooled_std = pooled_std.astype(np.float32)
    np.savez(
        cache_path,
        mean=pooled_mean,
        std=pooled_std,
        species=np.asarray(species_pair),
        source_shapes=np.asarray(source_shapes, dtype=np.int64),
        position_weights=np.asarray(weights, dtype=np.int64),
    )
    return pooled_mean, pooled_std, source_shapes, weights


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--species", nargs=2, default=list(DEFAULT_SPECIES), metavar=("A", "B"),
        help="要合并训练的两个物种（默认: mouse rabbit）",
    )
    parser.add_argument(
        "--data-root", type=Path, default=PROJECT_ROOT / "data/Smart",
    )
    parser.add_argument(
        "--output-dir", type=Path,
        help="合并训练运行目录；默认 cross_species/<物种对>/merge_runs",
    )
    parser.add_argument(
        "--experiment-name",
        help="实验目录前缀；默认根据 --species 自动生成",
    )
    parser.add_argument(
        "--resume-experiment", type=Path,
        help="从已有实验目录的 last_state.pt 精确续训",
    )
    parser.add_argument(
        "--stages", nargs="+",
        help="两个物种联合训练的对齐阶段；默认自动推断",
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
    )
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--min-delta", type=float, default=0.0)
    parser.add_argument("--jitter-bp", type=int, default=16)
    parser.add_argument("--jitter-fraction", type=float, default=1.0)
    args = parser.parse_args()
    args.data_root = args.data_root.resolve()
    args.species = tuple(args.species)
    if len(set(args.species)) != 2:
        parser.error("--species 必须是两个不同的物种")
    if args.output_dir is None:
        args.output_dir = (
            PROJECT_ROOT / "results/Smart/cross_species"
            / "_".join(args.species) / "merge_runs"
        )
    args.output_dir = args.output_dir.resolve()
    if args.experiment_name is None:
        args.experiment_name = "bpnet_puffin_attention_" + "_".join(args.species)
    if args.resume_experiment:
        args.resume_experiment = args.resume_experiment.resolve()
    args.device_obj = torch.device(args.device)
    if args.epochs < 1 or args.batch_size < 1 or args.workers < 0:
        parser.error("epochs、batch-size 必须 >= 1，workers 必须 >= 0")
    if args.jitter_bp < 0 or not 0 <= args.jitter_fraction <= 1:
        parser.error("jitter-bp 必须 >= 0，jitter-fraction 必须位于 [0, 1]")
    return args


def build_datasets(args, requested_stages, species_pair):
    """Load two species and build aligned train/val/test splits."""
    data_dirs = {
        species: args.data_root / species / "input_data" for species in species_pair
    }
    labels = {species: read_stage_labels(data_dirs[species]) for species in species_pair}
    indices = {
        species: stage_indices(labels[species], requested_stages, species)
        for species in species_pair
    }
    datasets = {species: {} for species in species_pair}
    for species in species_pair:
        for split in ("train", "val", "test"):
            raw = load_dataset(
                data_dirs[species], split,
                jitter_bp=args.jitter_bp if split == "train" else 0,
                jitter_fraction=args.jitter_fraction if split == "train" else 0,
            )
            datasets[species][split] = StageSubsetDataset(
                raw, indices[species], requested_stages,
            )
    return datasets, data_dirs, labels, indices


def experiment_directory(args):
    if args.resume_experiment:
        if not args.resume_experiment.is_dir():
            raise FileNotFoundError(args.resume_experiment)
        return args.resume_experiment
    sweep_id = uuid4().hex[:12]
    path = args.output_dir / f"{args.experiment_name}_{sweep_id}"
    path.mkdir(parents=True, exist_ok=False)
    return path


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    species_pair = args.species
    label_preview = {
        species: read_stage_labels(args.data_root / species / "input_data")
        for species in species_pair
    }
    requested_stages = (
        tuple(args.stages) if args.stages
        else infer_common_stages([label_preview[species] for species in species_pair])
    )
    experiment_dir = experiment_directory(args)
    datasets, data_dirs, labels, indices = build_datasets(
        args, requested_stages, species_pair,
    )
    combined_train = CombinedDataset([
        datasets[species]["train"] for species in species_pair
    ])
    combined_val = CombinedDataset([
        datasets[species]["val"] for species in species_pair
    ])
    train_loader = make_loader(combined_train, args, shuffle=True)
    val_loader = make_loader(combined_val, args)
    test_loaders = {
        species: make_loader(datasets[species]["test"], args)
        for species in species_pair
    }

    stats_cache = experiment_dir / "puffin_merged_channel_stats.npz"
    mean, std, source_shapes, stats_weights = pooled_puffin_statistics(
        {species: datasets[species]["train"] for species in species_pair},
        data_dirs, stats_cache, species_pair,
    )
    mean = torch.as_tensor(mean, device=args.device_obj).view(1, -1, 1)
    std = torch.as_tensor(std, device=args.device_obj).view(1, -1, 1)

    input_channels, input_size = combined_train.input_shape
    puffin_channels, puffin_size = combined_train.puffin_shape
    stage_count, output_size = combined_train.target_shape
    if puffin_size != output_size:
        raise ValueError("Puffin-D 与目标 profile 长度不一致")
    model = BPNetPuffinAttention(
        input_channels=input_channels,
        puffin_channels=puffin_channels,
        num_stages=stage_count,
        input_size=input_size,
        output_size=output_size,
        channels=args.channels,
        num_dilated_layers=9,
        attention_heads=args.attention_heads,
        attention_window=args.attention_window,
        dropout=args.dropout,
    ).to(args.device_obj)
    criterion = ProfileCountLoss(args.count_weight, args.activity_weight)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, factor=0.5, patience=3, min_lr=1e-6,
    )

    config_path = experiment_dir / "config.json"
    checkpoint = experiment_dir / "best_model.pt"
    last_state = experiment_dir / "last_state.pt"
    sample_counts = {
        species: {
            split: len(datasets[species][split])
            for split in ("train", "val", "test")
        }
        for species in species_pair
    }
    start_epoch = 1
    best_loss, best_epoch, bad_epochs = float("inf"), 0, 0
    if args.resume_experiment:
        config = json.loads(config_path.read_text())
        if tuple(config.get("common_stages", ())) != requested_stages:
            raise ValueError("续训时 --stages 必须与原实验完全一致")
        if not last_state.is_file():
            raise FileNotFoundError(
                f"续训需要完整优化器状态，但未找到 {last_state}"
            )
        state = torch.load(last_state, map_location=args.device_obj, weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start_epoch = int(state["epoch"]) + 1
        best_loss = float(state["best_loss"])
        best_epoch = int(state["best_epoch"])
        bad_epochs = int(state["bad_epochs"])
        config.setdefault("resume_events", []).append({
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "start_epoch": start_epoch,
        })
        config_path.write_text(json.dumps(config, indent=2, ensure_ascii=False))
    else:
        config = {
            key: value for key, value in vars(args).items()
            if key != "device_obj"
        }
        config.update({
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "species": list(species_pair),
            "common_stages": list(requested_stages),
            "original_stage_labels": {
                key: list(value) for key, value in labels.items()
            },
            "stage_indices": {key: list(value) for key, value in indices.items()},
            "sample_counts": sample_counts,
            "puffin_source_shapes": source_shapes,
            "puffin_position_weights": stats_weights,
            "species_weighting": "all sites once per epoch (natural sample counts)",
        })
        config_path.write_text(
            json.dumps(config, default=str, indent=2, ensure_ascii=False)
        )

    for epoch in range(start_epoch, args.epochs + 1):
        train_loss = run_epoch(
            model, train_loader, criterion, args.device_obj, mean, std,
            optimizer=optimizer,
        )
        val_loss, val_metrics = run_epoch(
            model, val_loader, criterion, args.device_obj, mean, std,
            evaluate=True,
        )
        learning_rate = optimizer.param_groups[0]["lr"]
        append_csv(experiment_dir / "history.csv", {
            "epoch": epoch,
            "learning_rate": learning_rate,
            "train_total": train_loss[0],
            "train_profile": train_loss[1],
            "train_count": train_loss[2],
            "train_activity": train_loss[3],
            "val_total": val_loss[0],
            "val_profile": val_loss[1],
            "val_count": val_loss[2],
            "val_activity": val_loss[3],
            **{f"val_{key}": value for key, value in val_metrics.items()},
        })
        print(
            f"epoch {epoch:03d} | train {train_loss[0]:.4f} | "
            f"val {val_loss[0]:.4f} | "
            f"total-r {val_metrics['stage_total_log_pearson']:.4f} | "
            f"profile-r {val_metrics['profile_pearson']:.4f} | "
            f"JSD {val_metrics['profile_jsd']:.4f} | lr {learning_rate:.2e}",
            flush=True,
        )

        if val_loss[0] < best_loss - args.min_delta:
            best_loss, best_epoch, bad_epochs = float(val_loss[0]), epoch, 0
            torch.save(model.state_dict(), checkpoint)
        else:
            bad_epochs += 1
        scheduler.step(val_loss[0])
        torch.save({
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "best_loss": best_loss,
            "best_epoch": best_epoch,
            "bad_epochs": bad_epochs,
        }, last_state)
        if args.patience > 0 and bad_epochs >= args.patience:
            break

    model.load_state_dict(
        torch.load(checkpoint, map_location=args.device_obj, weights_only=True)
    )
    test_results = {}
    for species in species_pair:
        print(f"TEST merged model -> {species}", flush=True)
        losses, metrics = run_epoch(
            model, test_loaders[species], criterion, args.device_obj, mean, std,
            evaluate=True,
        )
        test_results[species] = {
            "test_samples": len(datasets[species]["test"]),
            **metrics_dict(losses, metrics),
        }

    result = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "experiment_dir": str(experiment_dir),
        "best_epoch": best_epoch,
        "best_combined_val_loss": best_loss,
        "common_stages": list(requested_stages),
        "sample_counts": sample_counts,
        "test_results": test_results,
    }
    result_path = experiment_dir / "test_results.json"
    result_path.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    for species, metrics in test_results.items():
        append_csv(args.output_dir / "experiment_results.csv", {
            "timestamp": result["timestamp"],
            "experiment_dir": str(experiment_dir),
            "best_epoch": best_epoch,
            "best_combined_val_loss": best_loss,
            "test_species": species,
            **metrics,
        })
    print(json.dumps(result, indent=2, ensure_ascii=False))
    print(f"结果已保存: {result_path}", flush=True)

    # Keep only the best checkpoint on completion; last_state.pt is only for resuming.
    last_state.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
