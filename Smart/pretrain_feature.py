"""Extract Puffin-D hidden features aligned to TSS/Paraclu sites."""

import argparse
import gzip
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Smart/data"))
from species_config import SPECIES, get_config  # noqa: E402
PUFFIN_INPUT_SIZE = 100_000
COMPLEMENT = str.maketrans("ACGTNacgtn", "TGCANtgcan")
BASE_CHANNEL = np.full(256, -1, dtype=np.int8)
for channel, base in enumerate(b"ACGTacgt"):
    BASE_CHANNEL[base] = channel % 4


class ConvBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(channels, channels * 2, 9, padding=4, bias=False),
            nn.BatchNorm1d(channels * 2), nn.SiLU(),
            nn.Conv1d(channels * 2, channels, 1, bias=False),
            nn.BatchNorm1d(channels),
        )

    def forward(self, x):
        return x + self.conv(x)


def residual_layers(channels):
    return nn.Sequential(ConvBlock(channels), ConvBlock(channels))


def resize_layer(input_channels, output_channels, scale, downsample):
    if downsample:
        return nn.Sequential(
            nn.Conv1d(input_channels, output_channels, 17, stride=scale, padding=8),
            nn.BatchNorm1d(output_channels),
        )
    return nn.Sequential(
        nn.Upsample(scale_factor=scale),
        nn.Conv1d(input_channels, output_channels, 17, padding=8),
        nn.BatchNorm1d(output_channels),
    )


class PuffinD(nn.Module):
    """Two-pass U-Net compatible with official Puffin-D checkpoints."""

    def __init__(self):
        super().__init__()
        encoder_channels = [(4, 64), (64, 96), (96, 128)] + [(128, 128)] * 4
        encoder_scales = [1, 4, 4, 5, 5, 5, 2]
        decoder_channels = [(128, 128)] * 4 + [(128, 96), (96, 64)]
        decoder_scales = [2, 5, 5, 5, 4, 4]
        self.uplblocks = nn.ModuleList([
            resize_layer(i, o, s, True) for (i, o), s in zip(encoder_channels, encoder_scales)
        ])
        self.upblocks = nn.ModuleList([residual_layers(o) for _i, o in encoder_channels])
        self.downlblocks = nn.ModuleList([
            resize_layer(i, o, s, False) for (i, o), s in zip(decoder_channels, decoder_scales)
        ])
        self.downblocks = nn.ModuleList([residual_layers(o) for _i, o in decoder_channels])
        self.uplblocks2 = nn.ModuleList([
            resize_layer(i, o, s, True)
            for (i, o), s in zip(encoder_channels[1:], encoder_scales[1:])
        ])
        self.upblocks2 = nn.ModuleList([residual_layers(o) for _i, o in encoder_channels[1:]])
        self.downlblocks2 = nn.ModuleList([
            resize_layer(i, o, s, False) for (i, o), s in zip(decoder_channels, decoder_scales)
        ])
        self.downblocks2 = nn.ModuleList([residual_layers(o) for _i, o in decoder_channels])
        self.final = nn.Sequential(
            nn.Conv1d(64, 64, 1), nn.BatchNorm1d(64), nn.ReLU(),
            nn.Conv1d(64, 10, 1), nn.Softplus(),
        )

    def forward_features(self, x):
        first = []
        for resize, blocks in zip(self.uplblocks, self.upblocks):
            x = blocks(resize(x))
            first.append(x)
        second = [x]
        for skip, resize, blocks in zip(reversed(first[:-1]), self.downlblocks, self.downblocks):
            x = skip + blocks(resize(x))
            second.append(x)
        third = [x]
        for skip, resize, blocks in zip(reversed(second[:-1]), self.uplblocks2, self.upblocks2):
            x = skip + blocks(resize(x))
            third.append(x)
        for skip, resize, blocks in zip(reversed(third[:-1]), self.downlblocks2, self.downblocks2):
            x = skip + blocks(resize(x))
        return x


def load_model(checkpoint, device):
    model = PuffinD()
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True), strict=True)
    model.to(device).eval().requires_grad_(False)
    return model


def load_chromosome(path):
    with gzip.open(path, "rt") as handle:
        next(handle)
        return "".join(line.strip() for line in handle).upper()


def sequence_window(sequence, center, strand):
    start = int(center) - PUFFIN_INPUT_SIZE // 2
    end = start + PUFFIN_INPUT_SIZE
    window = "N" * max(0, -start) + sequence[max(0, start):min(len(sequence), end)]
    window += "N" * max(0, end - len(sequence))
    return window if strand == "+" else window.translate(COMPLEMENT)[::-1]


def one_hot(sequence):
    channels = BASE_CHANNEL[np.frombuffer(sequence.encode("ascii"), dtype=np.uint8)]
    result = np.zeros((4, len(sequence)), dtype=np.float32)
    valid = channels >= 0
    result[channels[valid], np.flatnonzero(valid)] = 1
    return result


def extract_split(split, args, model, device):
    path = args.data_dir / f"{split}_data_2114bp.npz"
    with np.load(path) as data:
        chroms = data["chrom"].astype(str)
        centers = data["center"].astype(np.int64)
        strands = data["strand"].astype(str)
        margin = int(data["jitter_margin"])
        feature_size = int(data["output_size"]) + 2 * margin
    features = np.empty((len(chroms), 64, feature_size), dtype=np.float16)
    channel_sum = np.zeros(64, dtype=np.float64)
    channel_square = np.zeros(64, dtype=np.float64)
    channel_count = 0

    # Process by chromosome to avoid repeated FASTA decompression, then scatter back.
    order = np.argsort(chroms, kind="stable")
    current_chrom, sequence = None, None
    with torch.inference_mode():
        for start in tqdm(range(0, len(order), args.batch_size), desc=split, unit="batch"):
            rows = order[start:start + args.batch_size]
            windows = []
            for chrom, center, strand in zip(chroms[rows], centers[rows], strands[rows]):
                if chrom != current_chrom:
                    sequence = load_chromosome(args.fasta_dir / f"{chrom}.fa.gz")
                    current_chrom = chrom
                windows.append(one_hot(sequence_window(sequence, center, strand)))
            x = torch.from_numpy(np.stack(windows)).to(device, non_blocking=True)
            hidden = model.forward_features(x)
            crop = (hidden.shape[-1] - feature_size) // 2
            batch_features = hidden[..., crop:crop + feature_size].cpu().numpy().astype(np.float16)
            features[rows] = batch_features
            if split == "train":
                values = batch_features.astype(np.float32)
                channel_sum += values.sum((0, 2), dtype=np.float64)
                channel_square += np.square(values).sum((0, 2), dtype=np.float64)
                channel_count += values.shape[0] * values.shape[2]

    output = args.data_dir / f"{split}_puffin_d_features_2114bp.npz"
    # Save uncompressed for faster writes and training loads.
    np.savez(
        output, puffin_hidden=features, chrom=chroms, center=centers, strand=strands,
        jitter_margin=margin, feature_size=feature_size,
    )
    print(f"{split}: {features.shape} -> {output}")
    if split == "train":
        mean = channel_sum / channel_count
        std = np.sqrt(np.maximum(channel_square / channel_count - mean ** 2, 1e-12))
        np.savez(
            args.data_dir / "puffin_train_channel_stats.npz",
            mean=mean.astype(np.float32), std=std.astype(np.float32),
            source_shape=np.asarray(features.shape, dtype=np.int64),
        )


def main():
    parser = argparse.ArgumentParser(description="提取指定物种位点的Puffin-D预训练隐藏特征")
    parser.add_argument("--species", choices=SPECIES)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--fasta-dir", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "data/external/puffin_D.pth")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.species:
        config = get_config(args.species)
        species_dir = config.species_dir(ROOT / "data/Smart")
        args.data_dir = args.data_dir or species_dir / "input_data"
        args.fasta_dir = args.fasta_dir or config.chromosomes_dir(ROOT / "data/Smart")
    else:
        args.data_dir = args.data_dir or ROOT / "data/Smart/mouse/input_data"
        args.fasta_dir = args.fasta_dir or ROOT / "data/Smart/mouse/mm10_chromosomes"
    device = torch.device(args.device)
    model = load_model(args.checkpoint, device)
    print(f"设备: {device}")
    for split in args.splits:
        extract_split(split, args, model, device)


if __name__ == "__main__":
    main()
