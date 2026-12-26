#!/usr/bin/env python3
"""五物种各发育阶段 count 输出的 motif 解释流程。

完整流程如下：

1. 对每个物种训练好的模型，分别解释所选阶段的预测 log-count；
2. 将中心 2114 bp DNA 嵌回该位点的 100 kb 参考背景，在 forward 内运行冻结的
   Puffin-D 和最终预测模型，对完整的 DNA→模型路径执行 DeepLIFT-SHAP 或 EIG；
3. 保存中央 1000 bp 的 hypothetical contribution scores；
4. 使用全部测试位点运行 TF-MoDISco，发现 de novo motifs；
5. 使用 TOMTOM 把 de novo motifs 匹配到 JASPAR；
6. 使用 Fi-NeMo 在相同的全部测试位点中定位 motif instances；
7. 按阶段汇总为 ``<stage>_motif_summary.tsv``。

这里的 ``finemo_site_fraction`` 定义为：至少含一个该 motif instance 的测试位点数
除以该物种该阶段参与分析的全部测试位点数。这个定义不会因为同一位点出现多个
instance 而产生超过 100% 的“占比”。

阶段目录使用统一的分析标签；mouse/rabbit/macaque 的 ``16-cell`` 直接映射到同名
模型通道，pig/cow 的 ``16-cell`` 映射到论文命名 ``~16cells``。模型输出通道通过
checkpoint 同目录的 config.json 恢复，因此兼容猪旧 checkpoint 的历史通道顺序。
"""

from __future__ import annotations

# Resolve shared training and analysis modules for direct script execution.
import sys as _smart_sys
from pathlib import Path as _SmartPath
_SMART_PROJECT = _SmartPath(__file__).resolve().parents[2]
for _smart_path in (_SMART_PROJECT / 'Smart' / 'downstream_analysis', _SMART_PROJECT / 'Smart'):
    if str(_smart_path) not in _smart_sys.path:
        _smart_sys.path.insert(0, str(_smart_path))


import argparse
import csv
import gc
import hashlib
import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from uuid import uuid4
import warnings
from collections import OrderedDict, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import h5py
import numpy as np
import torch
from captum.attr import DeepLiftShap, IntegratedGradients
from numpy.lib.format import open_memmap
from tqdm import tqdm

# 直接以 ``python Smart/downstream_analysis/motif_analysis.py`` 运行时，Smart 会自动位于 sys.path。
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


HERE = _SMART_PROJECT / 'Smart'
PROJECT_ROOT = HERE.parent
sys.path.insert(0, str(HERE / "data"))
from species_config import get_config  # noqa: E402

ALL_SPECIES = ("mouse", "rabbit", "macaque", "pig", "cow")
DEFAULT_STAGE_GROUPS = ("Oocyte", "16-cell")
# Oocyte 和 16-cell 保持原来的索引，确保断点续跑时随机背景与历史结果一致。
STAGE_GROUPS = (
    "Oocyte", "16-cell", "Zygote", "Early-2-cell", "Late-2-cell",
    "2-cell", "4-cell", "5-8cells", "8-cell", "Morula",
)
STAGE_MAP = {
    "mouse": {
        "Oocyte": "Oocyte", "Zygote": "Zygote",
        "Early-2-cell": "Early-2-cell", "Late-2-cell": "Late-2-cell",
        "4-cell": "4-cell", "8-cell": "8-cell", "16-cell": "16-cell",
    },
    "rabbit": {
        "Oocyte": "Oocyte", "Zygote": "Zygote", "2-cell": "2-cell",
        "4-cell": "4-cell", "8-cell": "8-cell", "16-cell": "16-cell",
        "Morula": "Morula",
    },
    "macaque": {
        "Oocyte": "Oocyte", "Zygote": "Zygote", "2-cell": "2-cell",
        "4-cell": "4-cell", "8-cell": "8-cell", "16-cell": "16-cell",
    },
    "pig": {
        "Oocyte": "Oocyte", "Zygote": "Zygote", "2-cell": "2-cell",
        "4-cell": "4-cell", "5-8cells": "5-8cells",
        "16-cell": "~16cells", "Morula": "Morula",
    },
    "cow": {
        "Oocyte": "Oocyte", "Zygote": "Zygote", "2-cell": "2-cell",
        "4-cell": "4-cell", "5-8cells": "5-8cells",
        "16-cell": "~16cells", "Morula": "Morula",
    },
}
BASES = np.asarray(list("ACGT"))
PIPELINE_STEPS = ("attribution", "modisco", "tomtom", "finemo", "summary")


@dataclass(frozen=True)
class ModelShape:
    """只提供 load_source_model 重建网络所需的形状信息。"""

    input_shape: tuple[int, int]
    puffin_shape: tuple[int, int]
    target_shape: tuple[int, int]


@dataclass
class TestArrays:
    """单个物种测试集的模型输入和坐标元数据。"""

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


class FixedPuffinCountTarget(torch.nn.Module):
    """旧版固定 Puffin-D 特征的标量 count 包装，仅用于敏感性对照。

    训练损失中的 ``predicted_log_total`` 就是模型的 count head 原始输出，因此这里
    不再叠加 activity logits。该模式遗漏 DNA→Puffin-D 路径，正式分析默认不使用。
    """

    def __init__(
        self,
        model: torch.nn.Module,
        puffin: torch.Tensor,
        model_stage_index: int,
    ) -> None:
        super().__init__()
        self.model = model
        self.puffin = puffin
        self.model_stage_index = int(model_stage_index)

    def forward(self, dna: torch.Tensor) -> torch.Tensor:
        puffin = self.puffin
        if puffin.shape[0] != dna.shape[0]:
            if puffin.shape[0] != 1:
                raise ValueError("DeepLIFT 展开背景时只能从单个位点扩展 Puffin-D")
            puffin = puffin.expand(dna.shape[0], -1, -1)
        count = self.model(dna, puffin)[1]
        return count[:, self.model_stage_index]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--species", nargs="+", choices=ALL_SPECIES,
                        default=list(ALL_SPECIES), help="要分析的物种")
    stage_selection = parser.add_mutually_exclusive_group()
    stage_selection.add_argument(
        "--stage-groups", nargs="+", choices=STAGE_GROUPS,
        default=list(DEFAULT_STAGE_GROUPS), help="要分析的统一阶段标签",
    )
    stage_selection.add_argument(
        "--all-stages", action="store_true",
        help="分析每个物种数据中存在的全部阶段",
    )
    parser.add_argument("--data-root", type=Path,
                        default=PROJECT_ROOT / "data/Smart")
    parser.add_argument("--model-root", type=Path,
                        default=PROJECT_ROOT / "results/Smart")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--attribution-method", choices=("deeplift", "eig"),
                        default="deeplift", help="DeepLIFT-SHAP 或多背景 Expected Integrated Gradients")
    parser.add_argument("--ig-steps", type=int, default=26,
                        help="EIG 每条路径的 Gauss–Legendre 积分采样点数")
    parser.add_argument("--ig-internal-batch-size", type=int, default=1,
                        help="EIG 同时计算的路径采样点数；端到端 Puffin-D 默认 1 以限制显存")
    parser.add_argument(
        "--jaspar", type=Path,
        help="JASPAR CORE 脊椎动物非冗余 MEME 文件。默认从 data/external 自动识别唯一匹配文件。",
    )
    parser.add_argument("--device", default="cuda:2" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--attribution-mode", choices=("full-model", "fixed-puffin"),
        default="full-model",
        help=(
            "full-model 在 forward 内从100 kb DNA动态计算冻结的Puffin-D；"
            "fixed-puffin 仅保留为旧方法敏感性对照"
        ),
    )
    parser.add_argument(
        "--puffin-checkpoint", type=Path,
        default=PROJECT_ROOT / "data/external/puffin_D.pth",
        help="官方 Puffin-D checkpoint",
    )
    parser.add_argument(
        "--verify-puffin-sites", type=int, default=3,
        help="每个物种抽取多少个位点核对动态计算与历史缓存特征",
    )
    # 历史缓存为 float16；特征幅度较大时单纯量化即可产生约 0.03 的绝对误差。
    parser.add_argument("--puffin-atol", type=float, default=0.05)
    parser.add_argument("--puffin-rtol", type=float, default=0.005)
    parser.add_argument("--backgrounds", type=int, default=None,
                        help="每个位点的 dinucleotide-shuffle 背景数；DeepLIFT 默认 8，EIG 默认 25")
    parser.add_argument("--window", type=int, default=1000,
                        help="保存并交给 motif 工具的中央 DNA 窗口长度")
    parser.add_argument("--max-seqlets", type=int, default=1_000_000,
                        help="TF-MoDISco 每个 metacluster 的安全上限；不是输入位点抽样数")
    parser.add_argument("--tomtom-qvalue", type=float, default=0.1)
    parser.add_argument("--tomtom-min-overlap", type=int, default=5)
    parser.add_argument("--finemo-lambda", type=float, default=0.7)
    parser.add_argument("--finemo-batch-size", type=int, default=1000)
    parser.add_argument("--finemo-mode", choices=("pp", "ph", "hp", "hh"),
                        default="pp", help="Fi-NeMo motif/input contribution 模式")
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--save-every", type=int, default=25,
                        help="每处理多少个位点写一次归因断点")
    parser.add_argument(
        "--max-sites", type=int, default=0,
        help="仅用于调试；0 表示使用全部测试位点，正式分析必须保持 0",
    )
    parser.add_argument("--steps", nargs="+", choices=PIPELINE_STEPS,
                        default=list(PIPELINE_STEPS))
    parser.add_argument("--check-only", action="store_true",
                        help="只检查依赖、阶段和文件，不加载大数组或运行分析")
    parser.add_argument(
        "--skip-combined-summary", action="store_true",
        help="并行 worker 使用：写各阶段结果，但暂不写跨物种阶段汇总表",
    )
    parser.add_argument(
        "--skip-shared-metadata", action="store_true",
        help="并行 worker 使用：避免并发改写根目录 README/run_config.json",
    )
    parser.add_argument("--modisco-exe", type=Path,
                        default=PROJECT_ROOT / "tools/tfmodisco-lite/modisco")
    parser.add_argument("--tomtom-exe", type=Path,
                        default=PROJECT_ROOT / "tools/meme/bin/tomtom")
    parser.add_argument("--finemo-exe", type=Path,
                        default=Path(sys.executable).parent / "finemo")
    args = parser.parse_args()
    if args.jaspar is None:
        external = PROJECT_ROOT / "data/external"
        suffix = "_CORE_vertebrates_non-redundant_pfms_meme.txt"
        matches = [p for p in external.glob("JASPAR*" + suffix) if p.is_file()]
        if len(matches) > 1:
            parser.error("检测到多个 JASPAR 数据库，请通过 --jaspar 指定文件")
        args.jaspar = matches[0] if matches else external / ("JASPAR" + suffix)
    if args.backgrounds is None:
        args.backgrounds = 25 if args.attribution_method == "eig" else 8
    if args.output_dir is None:
        args.output_dir = PROJECT_ROOT / "results/Smart" / (
            "motif_analysis_eig" if args.attribution_method == "eig" else "motif_analysis_full_model"
        )
    if args.ig_steps < 2 or args.ig_internal_batch_size < 1:
        parser.error("--ig-steps 至少为 2，--ig-internal-batch-size 至少为 1")
    if args.backgrounds < 2:
        parser.error("DeepLIFT-SHAP 要求 --backgrounds 至少为 2")
    if args.window < 2 or args.window % 2:
        parser.error("--window 必须为正偶数")
    if args.max_sites < 0:
        parser.error("--max-sites 不能小于 0")
    if args.save_every < 1:
        parser.error("--save-every 必须大于 0")
    if args.verify_puffin_sites < 0:
        parser.error("--verify-puffin-sites 不能小于 0")
    return args


def executable(path: Path, name: str) -> Path:
    """解析显式路径或 PATH 中的可执行程序。"""

    if path.is_file() and os.access(path, os.X_OK):
        return path.resolve()
    found = shutil.which(name)
    if found:
        return Path(found).resolve()
    raise FileNotFoundError(f"找不到 {name}: {path}")


def atomic_json(path: Path, value: dict) -> None:
    """原子写 JSON；临时文件名包含随机后缀，支持多物种并行运行。"""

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
    """原子写 TSV；使用唯一临时文件避免并行汇总时互相覆盖。"""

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


def read_tsv(path: Path) -> list[dict[str, str]]:
    """读取允许尾部以 # 开头注释的 MEME Suite TSV。"""

    with path.open() as handle:
        lines = [line for line in handle if line.strip() and not line.startswith("#")]
    if not lines:
        return []
    return list(csv.DictReader(lines, delimiter="\t"))


def natural_pattern_key(name: str) -> tuple[str, int]:
    prefix, _, suffix = name.rpartition("_")
    try:
        return prefix, int(suffix)
    except ValueError:
        return name, -1


def dinucleotide_shuffle(one_hot: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """保持二核苷酸组成打乱序列；N 碱基作为第五种字符参与。"""

    encoded = np.where(one_hot.sum(0) > 0, one_hot.argmax(0), 4)
    successors = []
    for base in range(5):
        indices = np.flatnonzero(encoded[:-1] == base) + 1
        indices = indices.copy()
        if len(indices) > 1:
            # 保留最后一条边可保证 Euler walk 不被破坏。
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
    """缓存少量测试染色体，并生成与 Puffin-D 训练一致的定向 100 kb 窗口。"""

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
                f"Puffin-D genome window 应为 (4,{PUFFIN_INPUT_SIZE})，"
                f"实际为 {encoded.shape}"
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
    for path in (data_dir / "test_data_2114bp.npz",
                 data_dir / "test_puffin_d_features_2114bp.npz",
                 data_dir / "puffin_train_channel_stats.npz",
                 checkpoint, config):
        if not path.is_file():
            raise FileNotFoundError(path)
    if args.attribution_mode == "full-model" and not fasta_dir.is_dir():
        raise FileNotFoundError(fasta_dir)
    data_stages = read_stage_labels(data_dir, "test")
    model_stages = read_model_stage_labels(checkpoint, data_stages)
    requested_groups = (
        tuple(STAGE_MAP[species]) if args.all_stages else tuple(args.stage_groups)
    )
    missing = [group for group in requested_groups if group not in STAGE_MAP[species]]
    if missing:
        raise ValueError(
            f"{species} 不包含所请求阶段 {missing}；可用阶段："
            f"{list(STAGE_MAP[species])}"
        )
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
    args.modisco_exe = executable(args.modisco_exe, "modisco")
    args.tomtom_exe = executable(args.tomtom_exe, "tomtom")
    args.finemo_exe = executable(args.finemo_exe, "finemo")
    if not args.jaspar.is_file():
        raise FileNotFoundError(args.jaspar)
    if importlib.util.find_spec("captum") is None:
        raise ModuleNotFoundError("captum")
    if importlib.util.find_spec("finemo") is None:
        raise ModuleNotFoundError("finemo；请在当前 Python 环境中执行 pip install finemo")
    if args.attribution_mode == "full-model" and not args.puffin_checkpoint.is_file():
        raise FileNotFoundError(args.puffin_checkpoint)
    if args.device.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError(f"请求 {args.device}，但 PyTorch 无法使用 CUDA")
        device_index = int(args.device.split(":", 1)[1]) if ":" in args.device else 0
        if device_index >= torch.cuda.device_count():
            raise ValueError(f"不存在 GPU {device_index}")
    contexts = [stage_context(args, species) for species in args.species]
    print("依赖和阶段映射检查通过：", flush=True)
    print(f"  TF-MoDISco: {args.modisco_exe}", flush=True)
    print(f"  TOMTOM:     {args.tomtom_exe}", flush=True)
    print(f"  Fi-NeMo:    {args.finemo_exe}", flush=True)
    print(f"  attribution: {args.attribution_mode}", flush=True)
    if args.attribution_mode == "full-model":
        print(f"  Puffin-D:    {args.puffin_checkpoint}", flush=True)
    for context in contexts:
        mapping = ", ".join(
            f"{group}->{item['data_stage']} (model channel {item['model_index']})"
            for group, item in context["selected"].items()
        )
        print(f"  {context['species']}: {mapping}", flush=True)
    return contexts


def load_test_arrays(context: dict, max_sites: int) -> TestArrays:
    """只加载 DeepLIFT 必需的 X/Puffin，不把大型 Y 标签读入内存。"""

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
    if not all((np.array_equal(chrom, feature_chrom),
                np.array_equal(center, feature_center),
                np.array_equal(strand, feature_strand))):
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
            f"motif window {window} 超过模型输入/输出长度 "
            f"{arrays.input_size}/{arrays.output_size}"
        )
    dna_window_start = arrays.margin + (arrays.input_size - window) // 2
    model_dna_start = arrays.margin
    model_puffin_start = arrays.margin
    return model_dna_start, model_puffin_start, dna_window_start


def prepare_common_inputs(
    species_dir: Path, arrays: TestArrays, window: int,
) -> Path:
    """保存两个阶段共同使用的中央 1000 bp 序列和位点元数据。"""

    species_dir.mkdir(parents=True, exist_ok=True)
    one_hot_path = species_dir / f"one_hot_{window}bp.npy"
    expected_shape = (len(arrays), 4, window)
    if one_hot_path.exists():
        existing = np.load(one_hot_path, mmap_mode="r")
        if existing.shape != expected_shape or existing.dtype != np.uint8:
            raise ValueError(f"已有 {one_hot_path} 的形状或类型不一致")
    else:
        output = open_memmap(one_hot_path, mode="w+", dtype=np.uint8,
                             shape=expected_shape)
        _, _, start = validate_window(arrays, window)
        for chunk_start in range(0, len(arrays), 256):
            chunk_end = min(chunk_start + 256, len(arrays))
            source = arrays.indices[chunk_start:chunk_end]
            output[chunk_start:chunk_end] = arrays.dna[source, :, start:start + window]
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
    path: Path, shape: tuple[int, ...], dtype: np.dtype,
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
            raise ValueError(
                f"{path}: 断点参数 {key}={progress.get(key)!r}，当前为 {value!r}"
            )
    return int(progress.get("next_index", 0))


def write_attribution_progress(path: Path, expected: dict, next_index: int) -> None:
    atomic_json(path, {
        **expected,
        "next_index": int(next_index),
        "complete": int(next_index) == int(expected["n_sites"]),
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    })


def expected_integrated_gradients(
    wrapper: torch.nn.Module, dna: torch.Tensor, references: torch.Tensor,
    n_steps: int = 26, internal_batch_size: int = 1,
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
            dna, baselines=reference, n_steps=n_steps, method="gausslegendre",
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
    qc = dict(predicted_log_count=prediction, baseline_log_count_mean=reference_mean,
              expected_count_difference=prediction - reference_mean,
              integrated_attribution_sum=actual_total,
              completeness_delta=actual_total - (prediction - reference_mean),
              mean_abs_path_delta=absolute_delta_sum / references.shape[0],
              max_abs_path_delta=maximum_delta)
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
    """对一个物种、一个阶段的全部测试位点计算指定方法的归因。"""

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
        "model_stage": stage["data_stage"],
        "model_stage_index": int(stage["model_index"]),
        "n_sites": len(arrays),
        "backgrounds": int(args.backgrounds),
        "window": int(args.window),
        "seed": int(args.seed),
        "target": "predicted_log_total_count",
        "attribution_mode": args.attribution_mode,
        "puffin_input_bp": (
            PUFFIN_INPUT_SIZE if args.attribution_mode == "full-model" else None
        ),
        "puffin_checkpoint_sha256": puffin_checkpoint_sha256,
    }
    if args.attribution_method == "eig":
        expected.update(attribution_method="eig", ig_steps=args.ig_steps,
                        ig_integration="gausslegendre", shuffle="dinucleotide",
                        hypothetical_projection="per-baseline-before-averaging",
                        model_checkpoint_sha256=sha256(context["checkpoint"]))
    method_label = "EIG" if args.attribution_method == "eig" else "DeepLIFT"
    # Never resume another method's outputs, including old DeepLIFT checkpoints.
    if progress_path.exists():
        prior = json.loads(progress_path.read_text())
        if prior.get("attribution_method", "deeplift") != args.attribution_method:
            raise ValueError("Attribution method differs from saved results; use a separate output directory")
    start = attribution_progress(progress_path, expected)
    if start == len(arrays):
        print(f"[{species}/{stage_group}] {method_label} 已完成，跳过", flush=True)
        return
    if start < 0 or start > len(arrays):
        raise ValueError(f"{progress_path}: next_index 越界")

    dna_start, puffin_start, window_start = validate_window(arrays, args.window)
    crop_start = window_start - dna_start
    species_seed = ALL_SPECIES.index(species) * 10_000_000
    stage_seed = STAGE_GROUPS.index(stage_group) * 1_000_000
    iterator = tqdm(range(start, len(arrays)), initial=start, total=len(arrays),
                    desc=f"{species}/{stage_group} {method_label}", unit="site")
    eig_qc = None
    qc_keys = ("predicted_log_count", "baseline_log_count_mean", "expected_count_difference",
               "integrated_attribution_sum", "completeness_delta", "mean_abs_path_delta", "max_abs_path_delta")
    if args.attribution_method == "eig":
        eig_qc = open_or_create_memmap(analysis_dir / "eig_completeness.npy",
                                       (len(arrays), len(qc_keys)), np.float32)
        atomic_json(analysis_dir / "eig_completeness_columns.json", list(qc_keys))
    for output_index in iterator:
        source_index = int(arrays.indices[output_index])
        dna_np = np.ascontiguousarray(
            arrays.dna[source_index, :, dna_start:dna_start + arrays.input_size],
            dtype=np.float32,
        )
        cached_puffin_np = np.ascontiguousarray(
            arrays.puffin[
                source_index, :, puffin_start:puffin_start + arrays.output_size
            ],
            dtype=np.float32,
        )
        rng = np.random.default_rng(
            args.seed + species_seed + stage_seed + source_index
        )
        references_np = np.stack([
            dinucleotide_shuffle(dna_np, rng) for _ in range(args.backgrounds)
        ]).astype(np.float32, copy=False)

        dna = torch.from_numpy(dna_np).unsqueeze(0).to(args.device)
        references = torch.from_numpy(references_np).to(args.device)
        full_context = None
        puffin = None
        if args.attribution_mode == "full-model":
            if puffin_model is None or genome_cache is None:
                raise RuntimeError("full-model 归因缺少 Puffin-D 模型或基因组窗口")
            full_context_np = genome_cache.one_hot_window(
                arrays.chrom[source_index],
                int(arrays.center[source_index]),
                arrays.strand[source_index],
            )
            insert_start = (PUFFIN_INPUT_SIZE - arrays.input_size) // 2
            reference_center = full_context_np[
                :, insert_start:insert_start + arrays.input_size
            ]
            if not np.array_equal(reference_center, dna_np):
                mismatch = float(np.mean(reference_center != dna_np))
                raise ValueError(
                    f"{species} test index {source_index}: 100 kb参考窗口中央序列与"
                    f"模型DNA输入不一致，element mismatch={mismatch:.6g}"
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

            # 先核对新 forward 动态计算的中央隐藏层是否能复现训练时缓存。
            # 只在第一个阶段检查，避免 Oocyte/16-cell 重复计算相同特征。
            if (
                stage_group == next(iter(context["selected"]))
                and output_index < args.verify_puffin_sites
            ):
                with torch.no_grad():
                    dynamic = wrapper.puffin_features(dna).float().cpu().numpy()[0]
                if not np.allclose(
                    dynamic,
                    cached_puffin_np,
                    atol=args.puffin_atol,
                    rtol=args.puffin_rtol,
                ):
                    absolute = np.abs(dynamic - cached_puffin_np)
                    raise ValueError(
                        f"{species} test index {source_index}: 动态 Puffin-D 与缓存不一致；"
                        f"max_abs={absolute.max():.6g}, mean_abs={absolute.mean():.6g}"
                    )
        else:
            puffin = torch.from_numpy(cached_puffin_np).unsqueeze(0).to(args.device)
            puffin = (puffin - mean) / std
            wrapper = FixedPuffinCountTarget(
                model, puffin, stage["model_index"]
            ).eval()
        with torch.no_grad():
            predicted[output_index] = float(wrapper(dna)[0].item())

        # multiply_by_inputs=False 返回各碱基状态的 multiplier；减去参考背景的
        # 期望贡献后得到 TF-MoDISco 所需的 hypothetical contribution scores。
        if args.attribution_method == "eig":
            hypothetical_full, qc = expected_integrated_gradients(
                wrapper, dna, references, args.ig_steps, args.ig_internal_batch_size,
            )
            eig_qc[output_index] = [qc[key] for key in qc_keys]
        else:
            multiplier = DeepLiftShap(
                wrapper, multiply_by_inputs=False
            ).attribute(dna, baselines=references)[0].detach().cpu().numpy()
            reference_mean = references_np.mean(0)
            hypothetical_full = (
                multiplier - (multiplier * reference_mean).sum(0, keepdims=True)
            )
            del multiplier
        hypothetical[output_index] = hypothetical_full[
            :, crop_start:crop_start + args.window
        ]

        if (output_index + 1) % args.save_every == 0:
            hypothetical.flush()
            predicted.flush()
            if eig_qc is not None:
                eig_qc.flush()
            write_attribution_progress(progress_path, expected, output_index + 1)
        del dna, references, puffin, full_context, wrapper, hypothetical_full

    hypothetical.flush()
    predicted.flush()
    if eig_qc is not None:
        eig_qc.flush()
    write_attribution_progress(progress_path, expected, len(arrays))
    atomic_json(analysis_dir / "analysis_config.json", expected)
    print(f"[{species}/{stage_group}] {method_label} 完成：{len(arrays):,} 个位点", flush=True)


def run_logged(command: Sequence[str], log_path: Path, cwd: Path = PROJECT_ROOT,
               env: dict | None = None) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print("运行：" + " ".join(map(str, command)), flush=True)
    with log_path.open("a") as log:
        log.write("\n$ " + " ".join(map(str, command)) + "\n")
        log.flush()
        subprocess.run(list(map(str, command)), cwd=cwd, env=env,
                       stdout=log, stderr=subprocess.STDOUT, check=True)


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
    "de_novo_motif", "effect", "consensus", "motif_width", "n_seqlets",
    "total_abs_contribution",
)


def export_patterns_and_meme(modisco_h5: Path, analysis_dir: Path) -> list[dict]:
    """导出唯一 motif ID 的 MEME 文件，避免正/负 metacluster 同名冲突。"""

    rows = []
    matrices: list[tuple[str, np.ndarray]] = []
    with h5py.File(modisco_h5, "r") as handle:
        for group_name, pattern_name, pattern in pattern_groups(handle):
            motif_id = f"{group_name}.{pattern_name}"
            pwm = normalize_pwm(pattern["sequence"][:])
            contribution = np.asarray(pattern["contrib_scores"])
            rows.append({
                "de_novo_motif": motif_id,
                "effect": "positive_count_contribution"
                if group_name == "pos_patterns" else "negative_count_contribution",
                "consensus": "".join(BASES[pwm.argmax(1)]),
                "motif_width": len(pwm),
                "n_seqlets": pattern_seqlet_count(pattern),
                "total_abs_contribution": float(np.abs(contribution).sum()),
            })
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
            handle.write(
                f"letter-probability matrix: alength= 4 w= {len(pwm)} nsites= 1\n"
            )
            np.savetxt(handle, pwm, fmt="%.8f")
            handle.write("\n")
    return rows


def run_modisco(args: argparse.Namespace, species: str, stage_group: str,
                one_hot_path: Path) -> list[dict]:
    analysis_dir = args.output_dir / species / stage_group
    attribution_path = analysis_dir / "hypothetical_contribs.npy"
    result_path = analysis_dir / "modisco_results.h5"
    if args.attribution_method == "eig":
        progress = json.loads((analysis_dir / "attribution_progress.json").read_text())
        if progress.get("attribution_method") != "eig" or not progress.get("complete"):
            raise ValueError("TF-MoDISco requires completed EIG scores, not partial or DeepLIFT outputs")
    if not attribution_path.is_file() or not one_hot_path.is_file():
        raise FileNotFoundError(
            f"[{species}/{stage_group}] 缺少归因输入："
            f"{one_hot_path} / {attribution_path}"
        )
    sequence = np.load(one_hot_path, mmap_mode="r")
    attribution = np.load(attribution_path, mmap_mode="r")
    if sequence.shape != attribution.shape:
        raise ValueError(f"TF-MoDISco 输入形状不同: {sequence.shape} != {attribution.shape}")
    if not result_path.exists():
        # 仓库内 modisco 入口使用 ``#!/usr/bin/env python``。后台任务未激活
        # conda 环境时，直接执行会错误落到 base Python 并缺少 leidenalg；显式使用
        # 当前解释器，保证与运行 motif_analysis.py 的 xpert 环境完全一致。
        run_logged([
            sys.executable, str(args.modisco_exe), "motifs",
            "-s", str(one_hot_path), "-a", str(attribution_path),
            "-n", str(args.max_seqlets), "-w", str(args.window),
            "-o", str(result_path), "-v",
        ], analysis_dir / "modisco.log")
    else:
        print(f"[{species}/{stage_group}] 复用已有 TF-MoDISco H5", flush=True)
    return export_patterns_and_meme(result_path, analysis_dir)


def jaspar_names(path: Path) -> dict[str, str]:
    names = {}
    with path.open(errors="replace") as handle:
        for line in handle:
            if not line.startswith("MOTIF "):
                continue
            fields = line.strip().split(maxsplit=2)
            names[fields[1]] = fields[2] if len(fields) > 2 else fields[1]
    return names


def run_tomtom(args: argparse.Namespace, species: str, stage_group: str) -> dict:
    analysis_dir = args.output_dir / species / stage_group
    query = analysis_dir / "de_novo_motifs.meme"
    tomtom_dir = analysis_dir / "tomtom"
    result = tomtom_dir / "tomtom.tsv"
    if not query.is_file():
        raise FileNotFoundError(query)
    pattern_rows = read_tsv(analysis_dir / "de_novo_motifs.tsv")
    if not pattern_rows:
        tomtom_dir.mkdir(exist_ok=True)
        write_tsv(result, [], ("Query_ID", "Target_ID", "q-value"))
        return {}
    if not result.exists():
        try:
            run_logged([
                str(args.tomtom_exe), "-oc", str(tomtom_dir),
                "-dist", "pearson", "-min-overlap", str(args.tomtom_min_overlap),
                "-thresh", str(args.tomtom_qvalue), str(query), str(args.jaspar),
            ], analysis_dir / "tomtom.log")
        except subprocess.CalledProcessError:
            # 当前服务器的 MEME Suite 缺少可选的 tomtom_xml_to_html，TOMTOM
            # 会在完整写出 tomtom.tsv/xml 后仅因无法生成 HTML 而返回状态 1。
            # TSV 才是本流程实际读取的结果；只有 TSV 不存在或为空时才算失败。
            if not result.is_file() or result.stat().st_size == 0:
                raise
            print(
                f"[{species}/{stage_group}] TOMTOM 未生成可选 HTML，"
                "但 tomtom.tsv 完整，继续后续分析",
                flush=True,
            )
    names = jaspar_names(args.jaspar)
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in read_tsv(result):
        grouped[row["Query_ID"]].append(row)
    best = {}
    for query_id, matches in grouped.items():
        matches.sort(key=lambda row: float(row["q-value"]))
        row = matches[0]
        target_id = row["Target_ID"]
        best[query_id] = {
            "tomtom_target_id": target_id,
            "tomtom_target_name": names.get(target_id, target_id),
            "tomtom_q_value": float(row["q-value"]),
            "tomtom_p_value": float(row["p-value"]),
            "tomtom_orientation": row.get("Orientation", ""),
            "tomtom_significant_matches": len(matches),
        }
    return best


def run_finemo(args: argparse.Namespace, species: str, stage_group: str,
               one_hot_path: Path) -> Path:
    analysis_dir = args.output_dir / species / stage_group
    attribution_path = analysis_dir / "hypothetical_contribs.npy"
    modisco_h5 = analysis_dir / "modisco_results.h5"
    regions_path = analysis_dir / "finemo_regions.npz"
    finemo_dir = analysis_dir / "finemo"
    hits_path = finemo_dir / "hits.tsv"
    pattern_rows = read_tsv(analysis_dir / "de_novo_motifs.tsv")
    if not pattern_rows:
        finemo_dir.mkdir(exist_ok=True)
        write_tsv(hits_path, [], ("motif_name", "peak_id"))
        return hits_path
    if not regions_path.exists():
        run_logged([
            str(args.finemo_exe), "extract-regions-modisco-fmt",
            "-s", str(one_hot_path), "-a", str(attribution_path),
            "-o", str(regions_path), "-w", str(args.window),
        ], analysis_dir / "finemo_extract.log")
    if not hits_path.exists():
        if finemo_dir.exists() and any(finemo_dir.iterdir()):
            # 不删除不完整结果；移到带唯一标识的备份目录后重新计算，便于审计和恢复。
            backup = finemo_dir.with_name(
                finemo_dir.name + ".incomplete." + uuid4().hex[:12]
            )
            finemo_dir.rename(backup)
        command = [
            str(args.finemo_exe), "call-hits", "-r", str(regions_path),
            "-m", str(modisco_h5), "-o", str(finemo_dir),
            "-M", args.finemo_mode, "-l", str(args.finemo_lambda),
            "-b", str(args.finemo_batch_size), "-d", args.device,
        ]
        run_logged(command, analysis_dir / "finemo_call.log")
    return hits_path


SUMMARY_COLUMNS = (
    "stage_group", "species", "model_stage", "de_novo_motif", "effect",
    "consensus", "motif_width", "n_seqlets", "total_abs_contribution",
    "tomtom_target_id", "tomtom_target_name", "tomtom_q_value",
    "tomtom_p_value", "tomtom_orientation", "tomtom_significant_matches",
    "finemo_instances", "finemo_sites", "analyzed_sites",
    "finemo_site_fraction", "finemo_site_percent",
)


def summarize_analysis(args: argparse.Namespace, context: dict,
                       stage_group: str) -> Path:
    species = context["species"]
    analysis_dir = args.output_dir / species / stage_group
    patterns = read_tsv(analysis_dir / "de_novo_motifs.tsv")
    tomtom = run_tomtom(args, species, stage_group)
    hits_path = analysis_dir / "finemo/hits.tsv"
    if not hits_path.is_file():
        raise FileNotFoundError(hits_path)
    instance_count: dict[str, int] = defaultdict(int)
    sites: dict[str, set[int]] = defaultdict(set)
    for row in read_tsv(hits_path):
        motif = row.get("motif_name", "")
        if not motif:
            continue
        instance_count[motif] += 1
        sites[motif].add(int(row["peak_id"]))
    one_hot = np.load(
        args.output_dir / species / f"one_hot_{args.window}bp.npy", mmap_mode="r"
    )
    n_sites = int(one_hot.shape[0])
    rows = []
    for pattern in patterns:
        motif = pattern["de_novo_motif"]
        match = tomtom.get(motif, {})
        site_count = len(sites[motif])
        row = {
            "stage_group": stage_group,
            "species": species,
            "model_stage": context["selected"][stage_group]["data_stage"],
            **pattern,
            "tomtom_target_id": match.get("tomtom_target_id", ""),
            "tomtom_target_name": match.get("tomtom_target_name", ""),
            "tomtom_q_value": match.get("tomtom_q_value", ""),
            "tomtom_p_value": match.get("tomtom_p_value", ""),
            "tomtom_orientation": match.get("tomtom_orientation", ""),
            "tomtom_significant_matches": match.get("tomtom_significant_matches", 0),
            "finemo_instances": instance_count[motif],
            "finemo_sites": site_count,
            "analyzed_sites": n_sites,
            "finemo_site_fraction": site_count / n_sites if n_sites else math.nan,
            "finemo_site_percent": 100.0 * site_count / n_sites if n_sites else math.nan,
        }
        rows.append(row)
    output = analysis_dir / "motif_analysis.tsv"
    write_tsv(output, rows, SUMMARY_COLUMNS)
    return output


def combine_stage_tables(args: argparse.Namespace, contexts: Sequence[dict]) -> None:
    """汇总同一统一阶段标签；没有该阶段的物种不会产生空占位行。"""

    for stage_group in STAGE_GROUPS:
        members = [c for c in contexts if stage_group in c["selected"]]
        if not members:
            continue
        rows = []
        for context in members:
            path = args.output_dir / context["species"] / stage_group / "motif_analysis.tsv"
            if not path.is_file():
                raise FileNotFoundError(path)
            rows.extend(read_tsv(path))
        output = args.output_dir / f"{stage_group}_motif_summary.tsv"
        write_tsv(output, rows, SUMMARY_COLUMNS)
        print(f"汇总表：{output} ({len(rows):,} motifs)", flush=True)


def write_readme(args: argparse.Namespace, contexts: Sequence[dict]) -> None:
    stage_lines = "\n".join(
        f"- {context['species']}: "
        + ", ".join(
            f"`{group}`→`{item['data_stage']}`"
            for group, item in context["selected"].items()
        )
        for context in contexts
    )
    summary_files = sorted({
        group for context in contexts for group in context["selected"]
    }, key=STAGE_GROUPS.index)
    summary_lines = "\n".join(
        f"- `{stage}_motif_summary.tsv`" for stage in summary_files
    )
    method_description = (
        f"EIG（{args.backgrounds} 个 dinucleotide-shuffle 背景，每条路径 {args.ig_steps} 个 Gauss–Legendre 采样点）"
        if args.attribution_method == "eig" else f"DeepLIFT-SHAP（{args.backgrounds} 个 dinucleotide-shuffle 背景）"
    )
    text = f"""# 全阶段 motif 分析

本目录由 `Smart/downstream_analysis/motif_analysis.py` 生成。正式运行默认使用五个物种测试集的全部位点，
不进行 top-N 或固定条数抽样。使用 `--all-stages` 时，每个物种分别分析其全部 count head。

归因模式：`{args.attribution_mode}`。正式默认模式把待解释的中心 2114 bp DNA
嵌回位点的 100 kb 定向参考背景，在 forward 内运行冻结的 Puffin-D，再将动态
生成的中央隐藏特征送入最终预测模型。因此 attribution 同时覆盖 DNA→BPNet 和
DNA→Puffin-D→融合模型两条路径；两侧 100 kb 背景保持为该位点的参考序列。

方法：{method_description} → TF-MoDISco（中央 {args.window} bp）。
本次启用步骤：{', '.join(args.steps)}。仅启用相应步骤时才会生成 TOMTOM/JASPAR、Fi-NeMo 和汇总表。
EIG 对每条背景单独积分并投影 hypothetical scores 后平均，记录各条路径和平均归因的完整性误差。

## 本次阶段映射

{stage_lines}

## 最终表

{summary_lines}

每行代表一个物种独立发现的 de novo motif。`tomtom_*` 是最佳 JASPAR 匹配；
`finemo_instances` 是 Fi-NeMo instance 总数；`finemo_sites` 是至少含一个 instance 的
不同测试位点数；`finemo_site_fraction = finemo_sites / analyzed_sites`。

由于模型输入序列已经按位点链方向定向，Fi-NeMo 的坐标保存为模型中央 1000 bp
窗口内的相对坐标；原始 `chrom/center/strand` 保存在各物种的 `site_metadata.npz`。

所有步骤均按文件和 `attribution_progress.json` 自动断点续跑。
"""
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "README.md").write_text(text)


def process_species(args: argparse.Namespace, context: dict) -> None:
    species = context["species"]
    species_dir = args.output_dir / species
    one_hot_path = species_dir / f"one_hot_{args.window}bp.npy"
    if "attribution" in args.steps:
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
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        mean, std = load_training_statistics(
            context["data_dir"] / "puffin_train_channel_stats.npz", device
        )
        puffin_model = None
        genome_cache = None
        puffin_checkpoint_sha256 = None
        if args.attribution_mode == "full-model":
            print(f"[{species}] 加载冻结的 Puffin-D 并启用端到端归因", flush=True)
            puffin_model = load_puffin_model(args.puffin_checkpoint, device)
            genome_cache = GenomeWindowCache(context["fasta_dir"])
            puffin_checkpoint_sha256 = args.puffin_checkpoint_sha256
        for stage_group in context["selected"]:
            explain_stage(
                args, context, arrays, model, mean, std,
                puffin_model, genome_cache, puffin_checkpoint_sha256,
                stage_group,
            )
            if args.attribution_method == "eig" and "modisco" in args.steps:
                # Make the first stage's patterns available before seven-stage attribution finishes.
                run_modisco(args, species, stage_group, one_hot_path)
        del model, mean, std, puffin_model, genome_cache, arrays
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if any(step in args.steps for step in ("modisco", "tomtom", "finemo", "summary")):
        if not one_hot_path.is_file():
            raise FileNotFoundError(one_hot_path)
    for stage_group in context["selected"]:
        print(f"\n=== {species}/{stage_group}: motif 后处理 ===", flush=True)
        if "modisco" in args.steps and not (
            args.attribution_method == "eig" and "attribution" in args.steps
        ):
            run_modisco(args, species, stage_group, one_hot_path)
        if "tomtom" in args.steps:
            run_tomtom(args, species, stage_group)
        if "finemo" in args.steps:
            run_finemo(args, species, stage_group, one_hot_path)
        if "summary" in args.steps:
            summarize_analysis(args, context, stage_group)


def main() -> None:
    args = parse_args()
    warnings.filterwarnings(
        "ignore", message="Setting forward, backward hooks and attributes on non-linear"
    )
    contexts = check_environment(args)
    args.puffin_checkpoint_sha256 = (
        sha256(args.puffin_checkpoint)
        if args.attribution_mode == "full-model" else None
    )
    if args.check_only:
        return
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if not args.skip_shared_metadata:
        write_readme(args, contexts)
    run_config = {
        "species": args.species,
        "all_stages": args.all_stages,
        "stage_groups": {
            context["species"]: list(context["selected"])
            for context in contexts
        },
        "stage_mapping": {
            context["species"]: {
                group: item["data_stage"]
                for group, item in context["selected"].items()
            }
            for context in contexts
        },
        "uses_all_test_sites": args.max_sites == 0,
        "max_sites": args.max_sites,
        "backgrounds": args.backgrounds,
        "attribution_method": args.attribution_method,
        "ig_steps": args.ig_steps if args.attribution_method == "eig" else None,
        "ig_integration": "gausslegendre" if args.attribution_method == "eig" else None,
        "shuffle": "dinucleotide",
        "window": args.window,
        "max_seqlets": args.max_seqlets,
        "device": args.device,
        "attribution_mode": args.attribution_mode,
        "puffin_checkpoint": (
            str(args.puffin_checkpoint)
            if args.attribution_mode == "full-model" else None
        ),
        "puffin_checkpoint_sha256": args.puffin_checkpoint_sha256,
        "puffin_input_bp": (
            PUFFIN_INPUT_SIZE if args.attribution_mode == "full-model" else None
        ),
        "puffin_context_policy": (
            "fixed reference flanks; attributed central 2114 bp inserted into 100 kb"
            if args.attribution_mode == "full-model" else "precomputed fixed features"
        ),
        "steps": args.steps,
        "jaspar": str(args.jaspar),
        "finemo_mode": args.finemo_mode,
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    if not args.skip_shared_metadata:
        atomic_json(args.output_dir / "run_config.json", run_config)
    for context in contexts:
        process_species(args, context)
    if "summary" in args.steps and not args.skip_combined_summary:
        combine_stage_tables(args, contexts)
    print("全部分析完成。", flush=True)


if __name__ == "__main__":
    main()
