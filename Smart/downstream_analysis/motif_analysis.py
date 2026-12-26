#!/usr/bin/env python3
"""Five-species end-to-end EIG attribution and TF-MoDISco motif discovery."""

from __future__ import annotations

# Resolve shared training and analysis modules for direct script execution.
import sys as _smart_sys
from pathlib import Path as _SmartPath

_SMART_PROJECT = _SmartPath(__file__).resolve().parents[2]
for _smart_path in (_SMART_PROJECT / "Smart" / "downstream_analysis", _SMART_PROJECT / "Smart"):
    if str(_smart_path) not in _smart_sys.path:
        _smart_sys.path.insert(0, str(_smart_path))


import argparse
import csv
import gc
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import h5py
import numpy as np
import torch
from captum.attr import IntegratedGradients
from numpy.lib.format import open_memmap
from tqdm import tqdm

# Smart is added to sys.path automatically when run as a script.
from cross_test import (
    load_source_model,
    load_training_statistics,
    read_model_stage_labels,
    read_stage_labels,
    stage_indices,
)
from model.full_attribution import FullSequenceCountTarget
from pretrain_feature import (
    PUFFIN_INPUT_SIZE,
    load_chromosome,
    load_model as load_puffin_model,
    one_hot,
    sequence_window,
)


HERE = _SMART_PROJECT / "Smart"
PROJECT_ROOT = HERE.parent
sys.path.insert(0, str(HERE / "data"))
from species_config import get_config  # noqa: E402

ALL_SPECIES = ("mouse", "rabbit", "macaque", "pig", "cow")
DEFAULT_STAGE_GROUPS = ("Oocyte", "16-cell")
# Keep original indices for Oocyte and 16-cell so resume RNG backgrounds remain reproducible.
STAGE_GROUPS = (
    "Oocyte",
    "16-cell",
    "Zygote",
    "Early-2-cell",
    "Late-2-cell",
    "2-cell",
    "4-cell",
    "5-8cells",
    "8-cell",
    "Morula",
)
STAGE_MAP = {
    "mouse": {
        "Oocyte": "Oocyte",
        "Zygote": "Zygote",
        "Early-2-cell": "Early-2-cell",
        "Late-2-cell": "Late-2-cell",
        "4-cell": "4-cell",
        "8-cell": "8-cell",
        "16-cell": "16-cell",
    },
    "rabbit": {
        "Oocyte": "Oocyte",
        "Zygote": "Zygote",
        "2-cell": "2-cell",
        "4-cell": "4-cell",
        "8-cell": "8-cell",
        "16-cell": "16-cell",
        "Morula": "Morula",
    },
    "macaque": {
        "Oocyte": "Oocyte",
        "Zygote": "Zygote",
        "2-cell": "2-cell",
        "4-cell": "4-cell",
        "8-cell": "8-cell",
        "16-cell": "16-cell",
    },
    "pig": {
        "Oocyte": "Oocyte",
        "Zygote": "Zygote",
        "2-cell": "2-cell",
        "4-cell": "4-cell",
        "5-8cells": "5-8cells",
        "16-cell": "~16cells",
        "Morula": "Morula",
    },
    "cow": {
        "Oocyte": "Oocyte",
        "Zygote": "Zygote",
        "2-cell": "2-cell",
        "4-cell": "4-cell",
        "5-8cells": "5-8cells",
        "16-cell": "~16cells",
        "Morula": "Morula",
    },
}
BASES = np.asarray(list("ACGT"))
PIPELINE_STEPS = ("attribution", "modisco")


@dataclass(frozen=True)
class ModelShape:
    """Minimal shape metadata required by load_source_model."""

    input_shape: tuple[int, int]
    puffin_shape: tuple[int, int]
    target_shape: tuple[int, int]


@dataclass
class TestArrays:
    """Model inputs and coordinate metadata for one species test set."""

    dna: np.ndarray
    puffin: np.ndarray
    chrom: np.ndarray
    center: np.ndarray
    strand: np.ndarray
    stages: tuple[str, ...]
    margin: int
    indices: np.ndarray

    @property
    def input_size(self) -> int:
        return int(self.dna.shape[-1] - 2 * self.margin)

    @property
    def output_size(self) -> int:
        return int(self.puffin.shape[-1] - 2 * self.margin)

    def __len__(self) -> int:
        return len(self.indices)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--species", nargs="+", choices=ALL_SPECIES, default=list(ALL_SPECIES))
    stages = parser.add_mutually_exclusive_group()
    stages.add_argument(
        "--stage-groups", nargs="+", choices=STAGE_GROUPS, default=list(DEFAULT_STAGE_GROUPS)
    )
    stages.add_argument("--all-stages", action="store_true", help="分析各物种全部阶段")
    parser.add_argument("--data-root", type=Path, default=PROJECT_ROOT / "data/Smart")
    parser.add_argument("--model-root", type=Path, default=PROJECT_ROOT / "results/Smart")
    parser.add_argument(
        "--output-dir", type=Path, default=PROJECT_ROOT / "results/Smart/motif_analysis_eig"
    )
    parser.add_argument("--device", default="cuda:2" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--backgrounds", type=int, default=25, help="每个位点的双核苷酸打乱背景数")
    parser.add_argument("--ig-steps", type=int, default=26, help="每条 IG 路径的 Gauss–Legendre 积分点数")
    parser.add_argument("--ig-internal-batch-size", type=int, default=1, help="同时计算的积分点数；按显存调整")
    parser.add_argument("--window", type=int, default=1000, help="保存并交给 TF-MoDISco 的中央窗口长度")
    parser.add_argument(
        "--max-seqlets", type=int, default=1_000_000, help="TF-MoDISco 每个 metacluster 的 seqlet 上限"
    )
    parser.add_argument(
        "--puffin-checkpoint", type=Path, default=PROJECT_ROOT / "data/external/puffin_D.pth"
    )
    parser.add_argument("--verify-puffin-sites", type=int, default=3, help="核对动态 Puffin-D 与缓存的位点数")
    parser.add_argument("--puffin-atol", type=float, default=0.05)
    parser.add_argument("--puffin-rtol", type=float, default=0.005)
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--save-every", type=int, default=25, help="归因断点保存间隔（位点数）")
    parser.add_argument("--max-sites", type=int, default=0, help="调试用前 N 个测试位点；0 为全部")
    parser.add_argument("--steps", nargs="+", choices=PIPELINE_STEPS, default=list(PIPELINE_STEPS))
    parser.add_argument("--check-only", action="store_true", help="仅检查依赖、文件和阶段映射")
    parser.add_argument(
        "--skip-shared-metadata", action="store_true", help="并行 worker 不改写根目录 README/run_config"
    )
    parser.add_argument(
        "--modisco-exe", type=Path, default=PROJECT_ROOT / "tools/tfmodisco-lite/modisco"
    )
    # Keep flags compatible with existing EIG schedulers.
    parser.add_argument(
        "--attribution-method", choices=("eig",), default="eig", help=argparse.SUPPRESS
    )
    parser.add_argument(
        "--attribution-mode", choices=("full-model",), default="full-model", help=argparse.SUPPRESS
    )
    parser.add_argument("--skip-combined-summary", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.ig_steps < 2 or args.ig_internal_batch_size < 1:
        parser.error("--ig-steps 至少为 2，--ig-internal-batch-size 至少为 1")
    if args.backgrounds < 1:
        parser.error("--backgrounds 至少为 1")
    if args.window < 2 or args.window % 2:
        parser.error("--window 必须为正偶数")
    if args.max_sites < 0 or args.verify_puffin_sites < 0:
        parser.error("--max-sites 和 --verify-puffin-sites 不能小于 0")
    if args.save_every < 1 or args.max_seqlets < 1:
        parser.error("--save-every 和 --max-seqlets 必须大于 0")
    return args


def executable(path: Path, name: str) -> Path:
    """Resolve an executable from an explicit path or PATH."""

    if path.is_file() and os.access(path, os.X_OK):
        return path.resolve()
    found = shutil.which(name)
    if found:
        return Path(found).resolve()
    raise FileNotFoundError(f"找不到 {name}: {path}")


def atomic_json(path: Path, value: dict) -> None:
    """Atomically write JSON using a unique temp filename for parallel runs."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            dir=path.parent,
            prefix=path.name + ".",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            handle.write(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
        temporary_path.replace(path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def write_tsv(path: Path, rows: Sequence[dict], columns: Sequence[str]) -> None:
    """Atomically write TSV using a unique temp filename."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            newline="",
            dir=path.parent,
            prefix=path.name + ".",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            writer = csv.DictWriter(
                handle,
                fieldnames=list(columns),
                delimiter="\t",
                extrasaction="ignore",
            )
            writer.writeheader()
            writer.writerows(rows)
        temporary_path.replace(path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def natural_pattern_key(name: str) -> tuple[str, int]:
    prefix, _, suffix = name.rpartition("_")
    try:
        return prefix, int(suffix)
    except ValueError:
        return name, -1


def dinucleotide_shuffle(one_hot: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Dinucleotide-preserving shuffle treating N as a fifth symbol."""

    encoded = np.where(one_hot.sum(0) > 0, one_hot.argmax(0), 4)
    successors = []
    for base in range(5):
        indices = np.flatnonzero(encoded[:-1] == base) + 1
        indices = indices.copy()
        if len(indices) > 1:
            # Keep the last edge intact to preserve the Eulerian walk.
            rng.shuffle(indices[:-1])
        successors.append(indices)

    shuffled = np.empty_like(encoded)
    shuffled[0] = encoded[0]
    used = np.zeros(5, dtype=int)
    for position in range(1, len(encoded)):
        base = shuffled[position - 1]
        source_index = successors[base][used[base]]
        shuffled[position] = encoded[source_index]
        used[base] += 1

    result = np.zeros_like(one_hot)
    valid = shuffled < 4
    result[shuffled[valid], np.flatnonzero(valid)] = 1
    return result


class GenomeWindowCache:
    """Cache test chromosomes and extract oriented 100 kb windows matching Puffin-D training."""

    def __init__(self, fasta_dir: Path, max_chromosomes: int = 2) -> None:
        self.fasta_dir = Path(fasta_dir)
        self.max_chromosomes = int(max_chromosomes)
        self._sequences: OrderedDict[str, str] = OrderedDict()

    def chromosome(self, chrom: str) -> str:
        if chrom in self._sequences:
            self._sequences.move_to_end(chrom)
            return self._sequences[chrom]
        path = self.fasta_dir / f"{chrom}.fa.gz"
        if not path.is_file():
            raise FileNotFoundError(path)
        sequence = load_chromosome(path)
        self._sequences[chrom] = sequence
        while len(self._sequences) > self.max_chromosomes:
            self._sequences.popitem(last=False)
        return sequence

    def one_hot_window(self, chrom: str, center: int, strand: str) -> np.ndarray:
        sequence = self.chromosome(str(chrom))
        window = sequence_window(sequence, int(center), str(strand))
        encoded = one_hot(window)
        if encoded.shape != (4, PUFFIN_INPUT_SIZE):
            raise ValueError(
                f"Puffin-D genome window 应为 (4,{PUFFIN_INPUT_SIZE})，" f"实际为 {encoded.shape}"
            )
        return encoded


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(16 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stage_context(args: argparse.Namespace, species: str) -> dict:
    data_dir = args.data_root / species / "input_data"
    species_config = get_config(species)
    fasta_dir = species_config.chromosomes_dir(args.data_root)
    checkpoint = args.model_root / species / "best_model.pt"
    config = checkpoint.parent / "config.json"
    for path in (
        data_dir / "test_data_2114bp.npz",
        data_dir / "test_puffin_d_features_2114bp.npz",
        data_dir / "puffin_train_channel_stats.npz",
        checkpoint,
        config,
    ):
        if not path.is_file():
            raise FileNotFoundError(path)
    if "attribution" in args.steps and not fasta_dir.is_dir():
        raise FileNotFoundError(fasta_dir)
    data_stages = read_stage_labels(data_dir, "test")
    model_stages = read_model_stage_labels(checkpoint, data_stages)
    requested_groups = tuple(STAGE_MAP[species]) if args.all_stages else tuple(args.stage_groups)
    missing = [group for group in requested_groups if group not in STAGE_MAP[species]]
    if missing:
        raise ValueError(f"{species} 不包含所请求阶段 {missing}；可用阶段：" f"{list(STAGE_MAP[species])}")
    selected = {}
    for group in requested_groups:
        data_stage = STAGE_MAP[species][group]
        data_index = stage_indices(data_stages, (data_stage,), species)[0]
        model_index = stage_indices(model_stages, (data_stage,), species)[0]
        selected[group] = {
            "data_stage": data_stage,
            "data_index": data_index,
            "model_index": model_index,
        }
    return {
        "species": species,
        "data_dir": data_dir,
        "fasta_dir": fasta_dir,
        "checkpoint": checkpoint,
        "data_stages": data_stages,
        "model_stages": model_stages,
        "selected": selected,
    }


def check_environment(args: argparse.Namespace) -> list[dict]:
    if "modisco" in args.steps:
        args.modisco_exe = executable(args.modisco_exe, "modisco")
    if "attribution" in args.steps and not args.puffin_checkpoint.is_file():
        raise FileNotFoundError(args.puffin_checkpoint)
    if "attribution" in args.steps and args.device.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError(f"请求 {args.device}，但 PyTorch 无法使用 CUDA")
        device_index = int(args.device.split(":", 1)[1]) if ":" in args.device else 0
        if device_index >= torch.cuda.device_count():
            raise ValueError(f"不存在 GPU {device_index}")
    contexts = [stage_context(args, species) for species in args.species]
    print("EIG / TF-MoDISco 依赖和阶段映射检查通过：", flush=True)
    print(f"  启用步骤: {', '.join(args.steps)}", flush=True)
    for context in contexts:
        mapping = ", ".join(
            f"{group}->{item['data_stage']} (model channel {item['model_index']})"
            for group, item in context["selected"].items()
        )
        print(f"  {context['species']}: {mapping}", flush=True)
    return contexts


def load_test_arrays(context: dict, max_sites: int) -> TestArrays:
    """Load test DNA, cached features, and coordinates without loading Y."""

    data_dir: Path = context["data_dir"]
    with np.load(data_dir / "test_data_2114bp.npz") as data:
        dna = data["X"]
        chrom = data["chrom"].astype(str)
        center = data["center"].astype(np.int64)
        strand = data["strand"].astype(str)
        stages = tuple(data["stages"].astype(str).tolist())
        margin = int(data["jitter_margin"]) if "jitter_margin" in data else 0
    with np.load(data_dir / "test_puffin_d_features_2114bp.npz") as data:
        puffin = data["puffin_hidden"]
        feature_chrom = data["chrom"].astype(str)
        feature_center = data["center"].astype(np.int64)
        feature_strand = data["strand"].astype(str)
        feature_margin = int(data["jitter_margin"]) if "jitter_margin" in data else 0
    if not (len(dna) == len(puffin) == len(chrom)):
        raise ValueError(f"{context['species']}: DNA、Puffin-D 和坐标数量不一致")
    if not all(
        (
            np.array_equal(chrom, feature_chrom),
            np.array_equal(center, feature_center),
            np.array_equal(strand, feature_strand),
        )
    ):
        raise ValueError(f"{context['species']}: DNA 与 Puffin-D 坐标/顺序不一致")
    if margin != feature_margin:
        raise ValueError(f"{context['species']}: DNA/Puffin-D jitter margin 不一致")
    if stages != context["data_stages"]:
        raise ValueError(f"{context['species']}: stages 元数据在检查后发生变化")
    count = len(dna) if max_sites == 0 else min(max_sites, len(dna))
    indices = np.arange(count, dtype=np.int64)
    return TestArrays(dna, puffin, chrom, center, strand, stages, margin, indices)


def validate_window(arrays: TestArrays, window: int) -> tuple[int, int, int]:
    if arrays.input_size <= 0 or arrays.output_size <= 0:
        raise ValueError("中央裁剪后的 DNA/Puffin-D 长度无效")
    if window > arrays.input_size or window > arrays.output_size:
        raise ValueError(
            f"motif window {window} 超过模型输入/输出长度 " f"{arrays.input_size}/{arrays.output_size}"
        )
    dna_window_start = arrays.margin + (arrays.input_size - window) // 2
    model_dna_start = arrays.margin
    model_puffin_start = arrays.margin
    return model_dna_start, model_puffin_start, dna_window_start


def prepare_common_inputs(
    species_dir: Path,
    arrays: TestArrays,
    window: int,
) -> Path:
    """Save shared central sequences and original test indices."""

    species_dir.mkdir(parents=True, exist_ok=True)
    one_hot_path = species_dir / f"one_hot_{window}bp.npy"
    expected_shape = (len(arrays), 4, window)
    if one_hot_path.exists():
        existing = np.load(one_hot_path, mmap_mode="r")
        if existing.shape != expected_shape or existing.dtype != np.uint8:
            raise ValueError(f"已有 {one_hot_path} 的形状或类型不一致")
    else:
        output = open_memmap(one_hot_path, mode="w+", dtype=np.uint8, shape=expected_shape)
        _, _, start = validate_window(arrays, window)
        for chunk_start in range(0, len(arrays), 256):
            chunk_end = min(chunk_start + 256, len(arrays))
            source = arrays.indices[chunk_start:chunk_end]
            output[chunk_start:chunk_end] = arrays.dna[source, :, start : start + window]
        output.flush()
        del output

    metadata_path = species_dir / "site_metadata.npz"
    expected_indices = arrays.indices
    if metadata_path.exists():
        with np.load(metadata_path) as data:
            if not np.array_equal(data["original_test_index"], expected_indices):
                raise ValueError(f"已有 {metadata_path} 与当前测试位点不一致")
    else:
        np.savez_compressed(
            metadata_path,
            site_index=np.arange(len(arrays), dtype=np.int64),
            original_test_index=expected_indices,
            chrom=arrays.chrom[expected_indices],
            center=arrays.center[expected_indices],
            strand=arrays.strand[expected_indices],
        )
    return one_hot_path


def open_or_create_memmap(
    path: Path,
    shape: tuple[int, ...],
    dtype: np.dtype,
) -> np.memmap:
    if path.exists():
        array = np.load(path, mmap_mode="r+")
        if array.shape != shape or array.dtype != np.dtype(dtype):
            raise ValueError(f"{path} 的形状或 dtype 与当前配置不一致")
        return array
    return open_memmap(path, mode="w+", dtype=dtype, shape=shape)


def attribution_progress(path: Path, expected: dict) -> int:
    if not path.exists():
        return 0
    progress = json.loads(path.read_text())
    for key, value in expected.items():
        if progress.get(key) != value:
            raise ValueError(f"{path}: 断点参数 {key}={progress.get(key)!r}，当前为 {value!r}")
    return int(progress.get("next_index", 0))


def write_attribution_progress(path: Path, expected: dict, next_index: int) -> None:
    atomic_json(
        path,
        {
            **expected,
            "next_index": int(next_index),
            "complete": int(next_index) == int(expected["n_sites"]),
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
    )


def expected_integrated_gradients(
    wrapper: torch.nn.Module,
    dna: torch.Tensor,
    references: torch.Tensor,
    n_steps: int = 26,
    internal_batch_size: int = 1,
) -> tuple[np.ndarray, dict]:
    """Average 25 (by default) baseline-specific IG paths, without DeepLIFT hooks.

    TF-MoDISco needs hypothetical scores for all four possible nucleotides.
    For EACH baseline b we project its integrated gradient g_b as
    h_b[c,p] = g_b[c,p] - sum_k(b[k,p] * g_b[k,p]), then average h_b.
    Averaging gradients and baselines separately is incorrect for nonlinear models.
    With one-hot DNA, sum_c x[c,p]*h[c,p] equals the mean actual IG at p.
    Full-model mode differentiates through BOTH DNA and dynamic Puffin-D branches.
    """
    if dna.ndim != 3 or dna.shape[0] != 1 or references.ndim != 3 or references.shape[0] < 1:
        raise ValueError("EIG expects one input sequence and at least one baseline")
    if dna.shape[1:] != references.shape[1:]:
        raise ValueError("Input and background shapes differ")
    if n_steps < 2 or internal_batch_size < 1:
        raise ValueError("Invalid IG integration settings")
    integrator = IntegratedGradients(wrapper, multiply_by_inputs=False)
    hypothetical = torch.zeros_like(dna)
    reference_sum = 0.0
    absolute_delta_sum = 0.0
    maximum_delta = 0.0
    with torch.no_grad():
        prediction = float(wrapper(dna)[0].item())
    for reference in references.split(1):
        gradient = integrator.attribute(
            dna,
            baselines=reference,
            n_steps=n_steps,
            method="gausslegendre",
            internal_batch_size=internal_batch_size,
        ).detach()
        hypothetical.add_(gradient - (gradient * reference).sum(dim=1, keepdim=True))
        actual_total = float((gradient * (dna - reference)).sum().item())
        with torch.no_grad():
            baseline_prediction = float(wrapper(reference)[0].item())
        delta = actual_total - (prediction - baseline_prediction)
        reference_sum += baseline_prediction
        absolute_delta_sum += abs(delta)
        maximum_delta = max(maximum_delta, abs(delta))
        del gradient
    hypothetical.div_(references.shape[0])
    reference_mean = reference_sum / references.shape[0]
    actual_total = float((hypothetical * dna).sum().item())
    qc = dict(
        predicted_log_count=prediction,
        baseline_log_count_mean=reference_mean,
        expected_count_difference=prediction - reference_mean,
        integrated_attribution_sum=actual_total,
        completeness_delta=actual_total - (prediction - reference_mean),
        mean_abs_path_delta=absolute_delta_sum / references.shape[0],
        max_abs_path_delta=maximum_delta,
    )
    if not torch.isfinite(hypothetical).all() or not all(math.isfinite(v) for v in qc.values()):
        raise FloatingPointError("Non-finite EIG attribution or completeness diagnostic")
    return hypothetical[0].cpu().numpy(), qc


def explain_stage(
    args: argparse.Namespace,
    context: dict,
    arrays: TestArrays,
    model: torch.nn.Module,
    mean: torch.Tensor,
    std: torch.Tensor,
    puffin_model: torch.nn.Module | None,
    genome_cache: GenomeWindowCache | None,
    puffin_checkpoint_sha256: str | None,
    stage_group: str,
) -> None:
    """Compute attributions across all test sites for one species and stage."""
    species = context["species"]
    stage = context["selected"][stage_group]
    analysis_dir = args.output_dir / species / stage_group
    analysis_dir.mkdir(parents=True, exist_ok=True)
    hypothetical_path = analysis_dir / "hypothetical_contribs.npy"
    predicted_path = analysis_dir / "predicted_log_count.npy"
    progress_path = analysis_dir / "attribution_progress.json"
    shape = (len(arrays), 4, args.window)
    hypothetical = open_or_create_memmap(hypothetical_path, shape, np.float32)
    predicted = open_or_create_memmap(predicted_path, (len(arrays),), np.float32)
    expected = {
        "species": species,
        "stage_group": stage_group,
        "model_stage": stage.get("model_stage", stage["data_stage"]),
        "model_stage_index": int(stage["model_index"]),
        "n_sites": len(arrays),
        "backgrounds": int(args.backgrounds),
        "window": int(args.window),
        "seed": int(args.seed),
        "target": "predicted_log_total_count",
        "attribution_mode": args.attribution_mode,
        "puffin_input_bp": PUFFIN_INPUT_SIZE,
        "puffin_checkpoint_sha256": puffin_checkpoint_sha256,
    }
    expected.update(
        attribution_method="eig",
        ig_steps=args.ig_steps,
        ig_integration="gausslegendre",
        shuffle="dinucleotide",
        hypothetical_projection="per-baseline-before-averaging",
        model_checkpoint_sha256=sha256(context["checkpoint"]),
    )
    # Cross-species callers explicitly record the predictor and its training normalization.
    # Native runs keep their existing configuration keys and resume compatibility.
    if "source_species" in context:
        expected.update(
            source_species=context["source_species"],
            target_species=species,
            data_stage=stage["data_stage"],
            stage_alignment=stage.get("stage_alignment", "exact"),
            source_statistics_sha256=sha256(context["source_statistics"]),
        )
    method_label = "EIG"
    if progress_path.exists():
        prior = json.loads(progress_path.read_text())
        if prior.get("attribution_method", "deeplift") != args.attribution_method:
            raise ValueError(
                "Attribution method differs from saved results; use a separate output directory"
            )
    start = attribution_progress(progress_path, expected)
    if start == len(arrays):
        print(f"[{species}/{stage_group}] {method_label} 已完成，跳过", flush=True)
        return
    if start < 0 or start > len(arrays):
        raise ValueError(f"{progress_path}: next_index 越界")
    (dna_start, puffin_start, window_start) = validate_window(arrays, args.window)
    crop_start = window_start - dna_start
    species_seed = ALL_SPECIES.index(species) * 10000000
    stage_seed = STAGE_GROUPS.index(stage_group) * 1000000
    iterator = tqdm(
        range(start, len(arrays)),
        initial=start,
        total=len(arrays),
        desc=f"{species}/{stage_group} {method_label}",
        unit="site",
    )
    eig_qc = None
    qc_keys = (
        "predicted_log_count",
        "baseline_log_count_mean",
        "expected_count_difference",
        "integrated_attribution_sum",
        "completeness_delta",
        "mean_abs_path_delta",
        "max_abs_path_delta",
    )
    eig_qc = open_or_create_memmap(
        analysis_dir / "eig_completeness.npy", (len(arrays), len(qc_keys)), np.float32
    )
    atomic_json(analysis_dir / "eig_completeness_columns.json", list(qc_keys))
    for output_index in iterator:
        source_index = int(arrays.indices[output_index])
        dna_np = np.ascontiguousarray(
            arrays.dna[source_index, :, dna_start : dna_start + arrays.input_size],
            dtype=np.float32,
        )
        cached_puffin_np = np.ascontiguousarray(
            arrays.puffin[source_index, :, puffin_start : puffin_start + arrays.output_size],
            dtype=np.float32,
        )
        rng = np.random.default_rng(args.seed + species_seed + stage_seed + source_index)
        references_np = np.stack(
            [dinucleotide_shuffle(dna_np, rng) for _ in range(args.backgrounds)]
        ).astype(np.float32, copy=False)
        dna = torch.from_numpy(dna_np).unsqueeze(0).to(args.device)
        references = torch.from_numpy(references_np).to(args.device)
        full_context = None
        if puffin_model is None or genome_cache is None:
            raise RuntimeError("full-model 归因缺少 Puffin-D 模型或基因组窗口")
        full_context_np = genome_cache.one_hot_window(
            arrays.chrom[source_index],
            int(arrays.center[source_index]),
            arrays.strand[source_index],
        )
        insert_start = (PUFFIN_INPUT_SIZE - arrays.input_size) // 2
        reference_center = full_context_np[:, insert_start : insert_start + arrays.input_size]
        if not np.array_equal(reference_center, dna_np):
            mismatch = float(np.mean(reference_center != dna_np))
            raise ValueError(
                f"{species} test index {source_index}: 100 kb参考窗口中央序列与模型DNA输入不一致，element mismatch={mismatch:.6g}"
            )
        full_context = torch.from_numpy(full_context_np).unsqueeze(0).to(args.device)
        wrapper = FullSequenceCountTarget(
            predictor=model,
            puffin_model=puffin_model,
            full_context=full_context,
            puffin_mean=mean,
            puffin_std=std,
            model_stage_index=stage["model_index"],
            dna_input_size=arrays.input_size,
            output_size=arrays.output_size,
        ).eval()
        if (
            stage_group == next(iter(context["selected"]))
            and output_index < args.verify_puffin_sites
        ):
            with torch.no_grad():
                dynamic = wrapper.puffin_features(dna).float().cpu().numpy()[0]
            if not np.allclose(
                dynamic, cached_puffin_np, atol=args.puffin_atol, rtol=args.puffin_rtol
            ):
                absolute = np.abs(dynamic - cached_puffin_np)
                raise ValueError(
                    f"{species} test index {source_index}: 动态 Puffin-D 与缓存不一致；max_abs={absolute.max():.6g}, mean_abs={absolute.mean():.6g}"
                )
        with torch.no_grad():
            predicted[output_index] = float(wrapper(dna)[0].item())
        (hypothetical_full, qc) = expected_integrated_gradients(
            wrapper, dna, references, args.ig_steps, args.ig_internal_batch_size
        )
        eig_qc[output_index] = [qc[key] for key in qc_keys]
        hypothetical[output_index] = hypothetical_full[:, crop_start : crop_start + args.window]
        if (output_index + 1) % args.save_every == 0:
            hypothetical.flush()
            predicted.flush()
            if eig_qc is not None:
                eig_qc.flush()
            write_attribution_progress(progress_path, expected, output_index + 1)
        del dna, references, full_context, wrapper, hypothetical_full
    hypothetical.flush()
    predicted.flush()
    if eig_qc is not None:
        eig_qc.flush()
    write_attribution_progress(progress_path, expected, len(arrays))
    atomic_json(analysis_dir / "analysis_config.json", expected)
    print(f"[{species}/{stage_group}] {method_label} 完成：{len(arrays):,} 个位点", flush=True)


def run_logged(
    command: Sequence[str], log_path: Path, cwd: Path = PROJECT_ROOT, env: dict | None = None
) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print("运行：" + " ".join(map(str, command)), flush=True)
    with log_path.open("a") as log:
        log.write("\n$ " + " ".join(map(str, command)) + "\n")
        log.flush()
        subprocess.run(
            list(map(str, command)),
            cwd=cwd,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )


def pattern_groups(handle: h5py.File) -> Iterable[tuple[str, str, h5py.Group]]:
    for group_name in ("pos_patterns", "neg_patterns"):
        if group_name not in handle:
            continue
        group = handle[group_name]
        for pattern_name in sorted(group.keys(), key=natural_pattern_key):
            yield group_name, pattern_name, group[pattern_name]


def pattern_seqlet_count(pattern: h5py.Group) -> int:
    if "seqlets" in pattern:
        seqlets = pattern["seqlets"]
        if isinstance(seqlets, h5py.Group):
            if "n_seqlets" in seqlets:
                return int(np.asarray(seqlets["n_seqlets"]).reshape(-1)[0])
            if "start" in seqlets:
                return len(seqlets["start"])
    if "seqlets/start" in pattern:
        return len(pattern["seqlets/start"])
    return 0


def normalize_pwm(sequence: np.ndarray) -> np.ndarray:
    pwm = np.asarray(sequence, dtype=np.float64)
    if pwm.ndim != 2:
        raise ValueError(f"motif sequence 应为二维矩阵，实际 {pwm.shape}")
    if pwm.shape[1] != 4 and pwm.shape[0] == 4:
        pwm = pwm.T
    if pwm.shape[1] != 4:
        raise ValueError(f"motif sequence 的碱基维应为 4，实际 {pwm.shape}")
    return pwm / np.maximum(pwm.sum(1, keepdims=True), 1e-12)


PATTERN_COLUMNS = (
    "de_novo_motif",
    "effect",
    "consensus",
    "motif_width",
    "n_seqlets",
    "total_abs_contribution",
)


def export_patterns_and_meme(modisco_h5: Path, analysis_dir: Path) -> list[dict]:
    """Export MEME motifs with unique IDs across pos/neg metaclusters."""

    rows = []
    matrices: list[tuple[str, np.ndarray]] = []
    with h5py.File(modisco_h5, "r") as handle:
        for group_name, pattern_name, pattern in pattern_groups(handle):
            motif_id = f"{group_name}.{pattern_name}"
            pwm = normalize_pwm(pattern["sequence"][:])
            contribution = np.asarray(pattern["contrib_scores"])
            rows.append(
                {
                    "de_novo_motif": motif_id,
                    "effect": "positive_count_contribution"
                    if group_name == "pos_patterns"
                    else "negative_count_contribution",
                    "consensus": "".join(BASES[pwm.argmax(1)]),
                    "motif_width": len(pwm),
                    "n_seqlets": pattern_seqlet_count(pattern),
                    "total_abs_contribution": float(np.abs(contribution).sum()),
                }
            )
            matrices.append((motif_id, pwm))

    write_tsv(analysis_dir / "de_novo_motifs.tsv", rows, PATTERN_COLUMNS)
    meme_path = analysis_dir / "de_novo_motifs.meme"
    with meme_path.open("w") as handle:
        handle.write(
            "MEME version 5\n\nALPHABET= ACGT\n\n"
            "Background letter frequencies\nA 0.25 C 0.25 G 0.25 T 0.25\n\n"
        )
        for motif_id, pwm in matrices:
            handle.write(f"MOTIF {motif_id}\n")
            handle.write(f"letter-probability matrix: alength= 4 w= {len(pwm)} nsites= 1\n")
            np.savetxt(handle, pwm, fmt="%.8f")
            handle.write("\n")
    return rows


def run_modisco(
    args: argparse.Namespace, species: str, stage_group: str, one_hot_path: Path
) -> list[dict]:
    analysis_dir = args.output_dir / species / stage_group
    attribution_path = analysis_dir / "hypothetical_contribs.npy"
    result_path = analysis_dir / "modisco_results.h5"
    progress = json.loads((analysis_dir / "attribution_progress.json").read_text())
    if progress.get("attribution_method") != "eig" or not progress.get("complete"):
        raise ValueError(
            "TF-MoDISco requires completed EIG scores, not partial or DeepLIFT outputs"
        )
    if not attribution_path.is_file() or not one_hot_path.is_file():
        raise FileNotFoundError(
            f"[{species}/{stage_group}] 缺少归因输入：{one_hot_path} / {attribution_path}"
        )
    sequence = np.load(one_hot_path, mmap_mode="r")
    attribution = np.load(attribution_path, mmap_mode="r")
    if sequence.shape != attribution.shape:
        raise ValueError(f"TF-MoDISco 输入形状不同: {sequence.shape} != {attribution.shape}")
    if not result_path.exists():
        run_logged(
            [
                sys.executable,
                str(args.modisco_exe),
                "motifs",
                "-s",
                str(one_hot_path),
                "-a",
                str(attribution_path),
                "-n",
                str(args.max_seqlets),
                "-w",
                str(args.window),
                "-o",
                str(result_path),
                "-v",
            ],
            analysis_dir / "modisco.log",
        )
    else:
        print(f"[{species}/{stage_group}] 复用已有 TF-MoDISco H5", flush=True)
    return export_patterns_and_meme(result_path, analysis_dir)


def write_readme(args: argparse.Namespace, contexts: Sequence[dict]) -> None:
    mapping = "\n".join(f"- {c['species']}: {', '.join(c['selected'])}" for c in contexts)
    text = f"""# EIG → TF-MoDISco

入口：`Smart/downstream_analysis/motif_analysis.py`。
步骤：{', '.join(args.steps)}。`--max-sites 0` 使用全部测试位点；阶段单独归因。

每个位点使用 {args.backgrounds} 条双核苷酸打乱背景，每条路径 {args.ig_steps} 个
Gauss–Legendre 积分点。归因目标为所选阶段预测 log-total count（完整输出窗口）。
中心 2114 bp 参与求导，100 kb 外侧参考背景固定；Puffin-D 特征动态计算。
对每条背景先投影 hypothetical scores 再平均，并记录完整性误差。
保存中央 {args.window} bp，TF-MoDISco 使用 sequence/hypothetical 数组发现正负 patterns。

## 阶段
{mapping}

## 文件
- `<species>/one_hot_{args.window}bp.npy`、`site_metadata.npz`：序列和原始测试索引。
- `<species>/<stage>/hypothetical_contribs.npy`：带符号 hypothetical scores。
- `predicted_log_count.npy`、`eig_completeness.npy`：预测目标及完整性诊断。
- `analysis_config.json`、`attribution_progress.json`：配置和断点；不匹配的参数拒绝续算。
- `modisco_results.h5`：完整 patterns/seqlets；`de_novo_motifs.tsv/.meme`：基础导出。

Tomtom/FiNeMo/DeepLIFT 等旧功能位于 `motif_analysis_legacy.py`。
"""
    (args.output_dir / "README.md").write_text(text)


def process_species(args: argparse.Namespace, context: dict) -> None:
    species = context["species"]
    species_dir = args.output_dir / species
    one_hot_path = species_dir / f"one_hot_{args.window}bp.npy"
    if "attribution" not in args.steps:
        for stage_group in context["selected"]:
            run_modisco(args, species, stage_group, one_hot_path)
        return

    print(f"\n=== {species}: 加载测试输入 ===", flush=True)
    arrays = load_test_arrays(context, args.max_sites)
    validate_window(arrays, args.window)
    one_hot_path = prepare_common_inputs(species_dir, arrays, args.window)
    shape = ModelShape(
        input_shape=(int(arrays.dna.shape[1]), arrays.input_size),
        puffin_shape=(int(arrays.puffin.shape[1]), arrays.output_size),
        target_shape=(len(context["data_stages"]), arrays.output_size),
    )
    device = torch.device(args.device)
    model, _ = load_source_model(
        context["checkpoint"], len(context["model_stages"]), shape, device
    )
    model.requires_grad_(False)
    mean, std = load_training_statistics(
        context["data_dir"] / "puffin_train_channel_stats.npz", device
    )
    print(f"[{species}] 加载冻结的 Puffin-D，启用端到端 EIG", flush=True)
    puffin_model = load_puffin_model(args.puffin_checkpoint, device)
    genome_cache = GenomeWindowCache(context["fasta_dir"])
    for stage_group in context["selected"]:
        explain_stage(
            args,
            context,
            arrays,
            model,
            mean,
            std,
            puffin_model,
            genome_cache,
            args.puffin_checkpoint_sha256,
            stage_group,
        )
        if "modisco" in args.steps:
            run_modisco(args, species, stage_group, one_hot_path)
    del model, mean, std, puffin_model, genome_cache, arrays
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def main() -> None:
    args = parse_args()
    contexts = check_environment(args)
    if args.check_only:
        return
    args.puffin_checkpoint_sha256 = (
        sha256(args.puffin_checkpoint) if "attribution" in args.steps else None
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if not args.skip_shared_metadata:
        write_readme(args, contexts)
        atomic_json(
            args.output_dir / "run_config.json",
            {
                "species": args.species,
                "all_stages": args.all_stages,
                "stage_groups": {c["species"]: list(c["selected"]) for c in contexts},
                "stage_mapping": {
                    c["species"]: {g: s["data_stage"] for g, s in c["selected"].items()}
                    for c in contexts
                },
                "uses_all_test_sites": args.max_sites == 0,
                "max_sites": args.max_sites,
                "backgrounds": args.backgrounds,
                "attribution_method": "eig",
                "ig_steps": args.ig_steps,
                "ig_integration": "gausslegendre",
                "shuffle": "dinucleotide",
                "window": args.window,
                "max_seqlets": args.max_seqlets,
                "device": args.device,
                "attribution_mode": "full-model",
                "puffin_checkpoint": str(args.puffin_checkpoint),
                "puffin_checkpoint_sha256": args.puffin_checkpoint_sha256,
                "puffin_input_bp": PUFFIN_INPUT_SIZE,
                "puffin_context_policy": "fixed reference flanks; attributed central 2114 bp inserted into 100 kb",
                "steps": args.steps,
                "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            },
        )
    for context in contexts:
        process_species(args, context)
    print("EIG / TF-MoDISco 完成。", flush=True)


if __name__ == "__main__":
    main()
