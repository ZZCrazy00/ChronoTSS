"""Evaluate trained models on within-species and cross-species test sets using training-domain Puffin-D stats."""

from __future__ import annotations

import argparse
import json
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from dataset import load_dataset
from loss import ProfileCountLoss
from model.bpnet_puffin_attention import BPNetPuffinAttention
from trainer import run_epoch


HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent
DEFAULT_SPECIES = ("mouse", "rabbit")
# Keep legacy import alias for compatibility; new workflows use --species.
SPECIES = DEFAULT_SPECIES
DEFAULT_COMMON_STAGES = ("Oocyte", "Zygote", "4-cell", "8-cell", "16-cell")
STAGE_EQUIVALENTS = {
    # Map singular/plural spelling variants between pig and cow stages.
    "5-8cell": "5-8cells",
}


def canonical_stage(stage: str) -> str:
    """Return canonical stage name for cross-species alignment."""

    return STAGE_EQUIVALENTS.get(stage, stage)


def infer_common_stages(stage_labels) -> tuple[str, ...]:
    """Infer common stages across species in the first species' chronological order."""

    label_sets = [
        {canonical_stage(stage) for stage in labels}
        for labels in stage_labels
    ]
    if not label_sets:
        raise ValueError("至少需要一个物种的阶段标签")
    common = tuple(
        canonical_stage(stage)
        for stage in stage_labels[0]
        if all(canonical_stage(stage) in labels for labels in label_sets[1:])
    )
    if not common:
        raise ValueError("两个物种没有可对齐的共有阶段")
    if len(set(common)) != len(common):
        raise ValueError(f"阶段别名对齐后存在重复: {common}")
    return common


def read_stage_labels(data_dir: Path, split: str = "train") -> tuple[str, ...]:
    """Read only the small stages metadata without loading X/Y arrays."""
    path = data_dir / f"{split}_data_2114bp.npz"
    if not path.is_file():
        raise FileNotFoundError(path)
    with np.load(path) as data:
        if "stages" not in data:
            raise KeyError(f"{path} 缺少 stages 字段")
        return tuple(data["stages"].astype(str).tolist())


def read_model_stage_labels(
    checkpoint: Path, data_stages: tuple[str, ...],
) -> tuple[str, ...]:
    """Return canonical stage names for raw checkpoint output channels (restoring legacy permutations)."""

    config_path = checkpoint.parent / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(config_path)
    config = json.loads(config_path.read_text())
    explicit = config.get("model_output_stage_order")
    if explicit:
        output_stages = tuple(canonical_stage(str(stage)) for stage in explicit)
    else:
        canonical = config.get("canonical_stage_order")
        permutation = config.get("canonical_output_permutation")
        if canonical is not None and permutation is not None:
            canonical = tuple(canonical_stage(str(stage)) for stage in canonical)
            permutation = tuple(int(index) for index in permutation)
            if sorted(permutation) != list(range(len(canonical))):
                raise ValueError(
                    f"{config_path}: canonical_output_permutation 无效: {permutation}"
                )
            raw_order = [None] * len(canonical)
            for canonical_index, raw_index in enumerate(permutation):
                raw_order[raw_index] = canonical[canonical_index]
            output_stages = tuple(raw_order)
        else:
            output_stages = tuple(canonical_stage(stage) for stage in data_stages)

    normalized_data = tuple(canonical_stage(stage) for stage in data_stages)
    if (
        len(output_stages) != len(normalized_data)
        or set(output_stages) != set(normalized_data)
    ):
        raise ValueError(
            f"{config_path}: 模型输出阶段 {output_stages} 与数据阶段 "
            f"{normalized_data} 不一致"
        )
    return output_stages


def stage_indices(
    available: tuple[str, ...], requested: tuple[str, ...], species: str,
) -> tuple[int, ...]:
    """Map stage names to channel indices, accepting registered spelling aliases."""

    normalized_available = tuple(canonical_stage(stage) for stage in available)
    normalized_requested = tuple(canonical_stage(stage) for stage in requested)
    if len(set(normalized_available)) != len(normalized_available):
        raise ValueError(f"{species} 阶段别名对齐后存在重复: {available}")
    if len(set(normalized_requested)) != len(normalized_requested):
        raise ValueError(f"--stages 包含重复阶段: {requested}")
    missing = [
        stage for stage, normalized in zip(requested, normalized_requested)
        if normalized not in normalized_available
    ]
    if missing:
        raise ValueError(
            f"{species} 缺少请求的阶段 {missing}；实际阶段为 {list(available)}"
        )
    return tuple(normalized_available.index(stage) for stage in normalized_requested)


class StageSubsetDataset(Dataset):
    """Keep DNA/Puffin inputs and select only the requested stage channels."""

    def __init__(self, dataset: Dataset, indices: tuple[int, ...], stages):
        self.dataset = dataset
        self.indices = tuple(indices)
        self.stages = tuple(stages)
        self.input_shape = dataset.input_shape
        self.puffin_shape = dataset.puffin_shape
        self.target_shape = (len(self.indices), dataset.target_shape[-1])

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        dna, puffin, target = self.dataset[index]
        return dna, puffin, target[list(self.indices)]


class StageSubsetModel(nn.Module):
    """Select source model output channels matching target stage labels."""

    def __init__(self, model: nn.Module, indices: tuple[int, ...]):
        super().__init__()
        self.model = model
        self.register_buffer(
            "stage_indices", torch.as_tensor(indices, dtype=torch.long),
            persistent=False,
        )

    def forward(self, dna, puffin, **forward_options):
        profile, count, activity = self.model(dna, puffin, **forward_options)
        indices = self.stage_indices
        return (
            profile.index_select(1, indices),
            count.index_select(1, indices),
            activity.index_select(1, indices),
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


def load_training_statistics(path: Path, device: torch.device):
    """Load Puffin-D stats from the training species (never the test species)."""
    if not path.is_file():
        raise FileNotFoundError(
            f"找不到训练集 Puffin-D 统计量: {path}；请先运行对应物种训练流程"
        )
    with np.load(path) as data:
        mean = data["mean"].astype(np.float32)
        std = data["std"].astype(np.float32)
    if mean.ndim != 1 or std.shape != mean.shape or np.any(std <= 0):
        raise ValueError(f"无效的 Puffin-D 统计文件: {path}")
    return (
        torch.as_tensor(mean, device=device).view(1, -1, 1),
        torch.as_tensor(std, device=device).view(1, -1, 1),
    )


def load_source_model(
    checkpoint: Path,
    source_stage_count: int,
    sample_dataset,
    device: torch.device,
):
    """Reconstruct the model from config.json alongside the checkpoint."""
    config_path = checkpoint.parent / "config.json"
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    if not config_path.is_file():
        raise FileNotFoundError(
            f"{checkpoint} 同目录缺少 config.json，无法可靠恢复模型结构"
        )
    config = json.loads(config_path.read_text())
    input_channels, input_size = sample_dataset.input_shape
    puffin_channels, puffin_size = sample_dataset.puffin_shape
    _, output_size = sample_dataset.target_shape
    if puffin_size != output_size:
        raise ValueError("Puffin-D 与目标 profile 长度不一致")
    model = BPNetPuffinAttention(
        input_channels=input_channels,
        puffin_channels=puffin_channels,
        num_stages=source_stage_count,
        input_size=input_size,
        output_size=output_size,
        channels=int(config.get("channels", 128)),
        num_dilated_layers=int(config.get("num_dilated_layers", 9)),
        attention_heads=int(config.get("attention_heads", 4)),
        attention_window=int(config.get("attention_window", 33)),
        dropout=float(config.get("dropout", 0.1)),
    ).to(device)
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model, config


def metrics_dict(losses, metrics):
    """Convert values to JSON-serializable Python scalars."""
    return {
        "total_loss": float(losses[0]),
        "profile_loss": float(losses[1]),
        "count_loss": float(losses[2]),
        "activity_loss": float(losses[3]),
        "stage_total_log_pearson": float(metrics["stage_total_log_pearson"]),
        "profile_pearson": float(metrics["profile_pearson"]),
        "profile_jsd": float(metrics["profile_jsd"]),
    }


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--species", nargs=2, default=list(DEFAULT_SPECIES), metavar=("A", "B"),
        help="要互相测试的两个物种（默认: mouse rabbit）",
    )
    parser.add_argument(
        "--data-root", type=Path, default=PROJECT_ROOT / "data/Smart",
        help="包含 mouse/input_data 和 rabbit/input_data 的目录",
    )
    parser.add_argument(
        "--results-root", type=Path, default=PROJECT_ROOT / "results/Smart",
        help="已有单物种模型结果目录",
    )
    parser.add_argument("--mouse-checkpoint", type=Path)
    parser.add_argument("--rabbit-checkpoint", type=Path)
    parser.add_argument(
        "--checkpoints", nargs=2, type=Path, metavar=("A_PT", "B_PT"),
        help="与 --species 顺序一致的 checkpoint；默认读取 results-root/物种/best_model.pt",
    )
    parser.add_argument(
        "--output-dir", type=Path,
        help="结果目录；默认 cross_species/<物种对>/cross",
    )
    parser.add_argument(
        "--stages", nargs="+",
        help="需比较的对齐阶段；默认自动推断两物种的全部共有阶段",
    )
    parser.add_argument(
        "--include-within-species", action=argparse.BooleanOptionalAction,
        default=True,
        help="同时计算同物种基线，形成公平的 2x2 transfer matrix",
    )
    parser.add_argument(
        "--device", default="cuda:0" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--persistent-workers", action=argparse.BooleanOptionalAction, default=True,
    )
    parser.add_argument("--count-weight", type=float, default=0.5)
    parser.add_argument("--activity-weight", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=23)
    args = parser.parse_args()
    args.data_root = args.data_root.resolve()
    args.results_root = args.results_root.resolve()
    args.species = tuple(args.species)
    if len(set(args.species)) != 2:
        parser.error("--species 必须是两个不同的物种")
    if args.output_dir is None:
        args.output_dir = (
            PROJECT_ROOT / "results/Smart/cross_species"
            / "_".join(args.species) / "cross"
        )
    args.output_dir = args.output_dir.resolve()
    if args.checkpoints:
        args.checkpoint_map = {
            species: path.resolve()
            for species, path in zip(args.species, args.checkpoints)
        }
    else:
        args.checkpoint_map = {
            species: (args.results_root / species / "best_model.pt").resolve()
            for species in args.species
        }
        if "mouse" in args.species and args.mouse_checkpoint:
            args.checkpoint_map["mouse"] = args.mouse_checkpoint.resolve()
        if "rabbit" in args.species and args.rabbit_checkpoint:
            args.checkpoint_map["rabbit"] = args.rabbit_checkpoint.resolve()
    args.device_obj = torch.device(args.device)
    if args.batch_size < 1 or args.workers < 0:
        parser.error("batch-size 必须 >= 1，workers 必须 >= 0")
    return args


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    species_pair = args.species
    data_dirs = {
        species: args.data_root / species / "input_data" for species in species_pair
    }
    data_stages = {
        species: read_stage_labels(data_dirs[species]) for species in species_pair
    }
    model_stages = {
        species: read_model_stage_labels(
            args.checkpoint_map[species], data_stages[species],
        )
        for species in species_pair
    }
    requested_stages = (
        tuple(args.stages) if args.stages
        else infer_common_stages([data_stages[species] for species in species_pair])
    )
    model_indices = {
        species: stage_indices(model_stages[species], requested_stages, species)
        for species in species_pair
    }
    target_indices = {
        species: stage_indices(data_stages[species], requested_stages, species)
        for species in species_pair
    }

    # Load each target test set once; StageSubsetDataset handles channel reordering.
    test_datasets = {}
    test_loaders = {}
    for species in species_pair:
        dataset = load_dataset(data_dirs[species], "test")
        subset = StageSubsetDataset(dataset, target_indices[species], requested_stages)
        test_datasets[species] = subset
        test_loaders[species] = make_loader(subset, args)

    checkpoints = args.checkpoint_map
    criterion = ProfileCountLoss(args.count_weight, args.activity_weight)
    results = {}
    for source_species in species_pair:
        checkpoint = checkpoints[source_species]
        # Both species share input dimensions; use any loaded test set for shape validation.
        model, _config = load_source_model(
            checkpoint, len(model_stages[source_species]),
            test_datasets[source_species], args.device_obj,
        )
        selected_model = StageSubsetModel(
            model, model_indices[source_species]
        ).to(args.device_obj)
        mean, std = load_training_statistics(
            data_dirs[source_species] / "puffin_train_channel_stats.npz",
            args.device_obj,
        )
        target_species_list = (
            species_pair if args.include_within_species
            else tuple(species for species in species_pair if species != source_species)
        )
        for target_species in target_species_list:
            print(
                f"EVALUATE {source_species} model -> {target_species} test; "
                f"stages={','.join(requested_stages)}",
                flush=True,
            )
            losses, metrics = run_epoch(
                selected_model, test_loaders[target_species], criterion,
                args.device_obj, mean, std, evaluate=True,
            )
            key = f"{source_species}_to_{target_species}"
            results[key] = {
                "train_species": source_species,
                "test_species": target_species,
                "checkpoint": str(checkpoint),
                "normalization_species": source_species,
                "source_stage_indices": list(model_indices[source_species]),
                "target_stage_indices": list(target_indices[target_species]),
                "test_samples": len(test_datasets[target_species]),
                **metrics_dict(losses, metrics),
            }
        del selected_model, model, mean, std
        if args.device_obj.type == "cuda":
            torch.cuda.empty_cache()

    output = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "description": (
            f"{species_pair[0]}/{species_pair[1]} stage-aligned "
            "cross-species evaluation"
        ),
        "species": list(species_pair),
        "common_stages": list(requested_stages),
        "stage_labels": {key: list(value) for key, value in data_stages.items()},
        "model_output_stage_labels": {
            key: list(value) for key, value in model_stages.items()
        },
        "include_within_species": args.include_within_species,
        "count_weight": args.count_weight,
        "activity_weight": args.activity_weight,
        "results": results,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.output_dir / "cross_test_results.json"
    output_path.write_text(json.dumps(output, indent=2, ensure_ascii=False))
    print(json.dumps(output, indent=2, ensure_ascii=False))
    print(f"结果已保存: {output_path}", flush=True)


if __name__ == "__main__":
    main()
