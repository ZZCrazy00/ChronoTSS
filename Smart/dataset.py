"""Dataset loading, training jitter, and Puffin-D normalization."""

import random

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm


class NPZDataset(Dataset):
    def __init__(self, data_path, feature_path, jitter_bp=0, jitter_fraction=0.0):
        with np.load(data_path) as data:
            self.x = data["X"].astype(np.float32)
            self.y = data["Y"].astype(np.float32, copy=False)
            chrom = data["chrom"].astype(str)
            center = data["center"].astype(np.int64)
            strand = data["strand"].astype(str)
            stages = (
                tuple(data["stages"].astype(str).tolist())
                if "stages" in data else None
            )
            data_margin = int(data["jitter_margin"]) if "jitter_margin" in data else 0
        with np.load(feature_path) as data:
            self.puffin = data["puffin_hidden"].astype(np.float16, copy=False)
            feature_chrom = data["chrom"].astype(str)
            feature_center = data["center"].astype(np.int64)
            feature_strand = data["strand"].astype(str)
            feature_margin = int(data["jitter_margin"]) if "jitter_margin" in data else 0

        if not (len(self.x) == len(self.y) == len(self.puffin)):
            raise ValueError("DNA、标签和Puffin-D特征的样本数不一致")
        if not all((
            np.array_equal(chrom, feature_chrom),
            np.array_equal(center, feature_center),
            np.array_equal(strand, feature_strand),
        )):
            raise ValueError("DNA与Puffin-D的坐标、链方向或样本顺序不一致")
        if self.y.ndim != 3:
            raise ValueError(f"标签应为(N, stages, positions)，实际为{self.y.shape}")
        if stages is None or len(stages) != self.y.shape[1] or len(set(stages)) != len(stages):
            raise ValueError("标签 NPZ 缺少与 Y 通道一一对应的唯一 stages 元数据")
        if data_margin != feature_margin:
            raise ValueError("DNA、CAGE和Puffin-D的jitter margin不一致")
        if jitter_bp > data_margin:
            raise ValueError(f"jitter_bp={jitter_bp}超过缓存margin={data_margin}")

        self.margin = data_margin
        self.stages = stages
        self.jitter_bp = int(jitter_bp)
        self.jitter_fraction = float(jitter_fraction)
        self.input_shape = (self.x.shape[1], self.x.shape[2] - 2 * self.margin)
        self.target_shape = (self.y.shape[1], self.y.shape[2] - 2 * self.margin)
        self.puffin_shape = (self.puffin.shape[1], self.puffin.shape[2] - 2 * self.margin)
        if self.puffin_shape[-1] != self.target_shape[-1]:
            raise ValueError("中心裁剪后Puffin-D与CAGE profile长度不一致")

    def __len__(self):
        return len(self.x)

    def __getitem__(self, index):
        offset = 0
        if self.jitter_bp and random.random() < self.jitter_fraction:
            offset = random.randint(-self.jitter_bp, self.jitter_bp)
        start = self.margin + offset
        input_size = self.input_shape[-1]
        output_size = self.target_shape[-1]
        x = np.ascontiguousarray(self.x[index, :, start:start + input_size])
        puffin = np.ascontiguousarray(self.puffin[index, :, start:start + output_size])
        target = np.ascontiguousarray(self.y[index, :, start:start + output_size])
        return torch.from_numpy(x), torch.from_numpy(puffin), torch.from_numpy(target)


def load_dataset(data_dir, split, jitter_bp=0, jitter_fraction=0.0):
    return NPZDataset(
        data_dir / f"{split}_data_2114bp.npz",
        data_dir / f"{split}_puffin_d_features_2114bp.npz",
        jitter_bp=jitter_bp,
        jitter_fraction=jitter_fraction,
    )


def puffin_statistics(features, cache_path):
    """Compute per-channel Puffin mean and std on the training split."""
    if cache_path.exists():
        with np.load(cache_path) as data:
            source_shape = tuple(data["source_shape"]) if "source_shape" in data else ()
            if source_shape == features.shape:
                return data["mean"].astype(np.float32), data["std"].astype(np.float32)

    total = np.zeros(features.shape[1], dtype=np.float64)
    square = np.zeros_like(total)
    count = 0
    for start in tqdm(range(0, len(features), 256), desc="统计Puffin", unit="batch"):
        batch = features[start:start + 256].astype(np.float32)
        total += batch.sum((0, 2), dtype=np.float64)
        square += np.square(batch).sum((0, 2), dtype=np.float64)
        count += batch.shape[0] * batch.shape[2]
    mean = total / count
    std = np.sqrt(np.maximum(square / count - mean ** 2, 1e-12))
    np.savez(
        cache_path, mean=mean.astype(np.float32), std=std.astype(np.float32),
        source_shape=np.asarray(features.shape, dtype=np.int64),
    )
    return mean.astype(np.float32), std.astype(np.float32)


def prepare_dataloaders(args, device):
    datasets = {
        split: load_dataset(
            args.data_dir, split,
            jitter_bp=args.jitter_bp if split == "train" else 0,
            jitter_fraction=args.jitter_fraction if split == "train" else 0,
        )
        for split in ("train", "val", "test")
    }
    train = datasets["train"]
    expected_shapes = (train.input_shape, train.puffin_shape, train.target_shape)
    for split in ("val", "test"):
        data = datasets[split]
        if (data.input_shape, data.puffin_shape, data.target_shape) != expected_shapes:
            raise ValueError(f"{split}数据维度与train不一致")
        if data.stages != train.stages:
            raise ValueError(
                f"{split}阶段顺序与train不一致: {data.stages} != {train.stages}"
            )

    loaders = {
        split: DataLoader(
            data, batch_size=args.batch_size, shuffle=split == "train",
            num_workers=args.workers, pin_memory=device.type == "cuda",
            # Forking workers repeatedly is expensive because every dataset
            # holds multi-gigabyte in-memory NPZ arrays.  Keep the same worker
            # pool across epochs; this changes no examples or loss settings.
            persistent_workers=args.persistent_workers and args.workers > 0,
        )
        for split, data in datasets.items()
    }
    mean, std = puffin_statistics(
        train.puffin, args.data_dir / "puffin_train_channel_stats.npz"
    )
    mean = torch.as_tensor(mean, device=device).view(1, -1, 1)
    std = torch.as_tensor(std, device=device).view(1, -1, 1)
    return datasets, loaders, mean, std
