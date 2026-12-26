"""Predict stage-resolved TSS profiles with Puffin-D context or an experimental 2114 bp local-only ablation."""
import argparse
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import urllib.request

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "Smart"))
import numpy as np
import torch
import pretrain_feature as pf
from model.bpnet_puffin_attention import BPNetPuffinAttention

SPECIES = ("mouse", "rabbit", "pig", "cow", "macaque")
PUFFIN_URL = "https://zenodo.org/records/7941729/files/puffin_D.pth?download=1"
PUFFIN_SHA = "56813b937f44ab3036b1e7dd8e70613035f88a35eb2ae3632f39969008066d6c"


def digest(path):
    with path.open("rb") as handle:
        return hashlib.sha256(handle.read()).hexdigest()


def puffin_path(path):
    if path is None:
        path = Path.home() / ".cache" / "chronotss" / "puffin_D.pth"
        if not path.exists():
            path.parent.mkdir(exist_ok=True, parents=True)
            print("Downloading Puffin-D from Zenodo...", file=sys.stderr)
            with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
                temp = Path(tmp) / path.name
                with urllib.request.urlopen(PUFFIN_URL, timeout=120) as r, temp.open("wb") as f:
                    shutil.copyfileobj(r, f)
                if digest(temp) != PUFFIN_SHA:
                    raise ValueError("Download failed checksum verification")
                os.replace(temp, path)
    if digest(path) != PUFFIN_SHA:
        raise ValueError("Unexpected Puffin-D weights")
    return path


def fasta_records(path, strand):
    with (gzip.open if path.suffix == ".gz" else open)(path, "rt") as handle:
        name, seq = None, []
        for line in handle:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if name is not None:
                    yield name, strand, "".join(seq)
                if not line[1:].split():
                    raise ValueError("Missing FASTA identifier")
                name, seq = line[1:].split()[0], []
            elif name is None:
                raise ValueError("Expected a FASTA header")
            else:
                seq.append(line)
        if name is not None:
            yield name, strand, "".join(seq)


def bed_records(path, genome):
    from pyfaidx import Fasta
    with Fasta(str(genome), as_raw=True) as ref, path.open() as handle:
        for i, line in enumerate(handle, 1):
            if line.startswith("#") or not line.strip():
                continue
            fields = line.rstrip().split("\t")
            if len(fields) < 6:
                raise ValueError(f"Expected BED6 at line {i}")
            chrom, start, end, name, _, strand = fields[:6]
            c = int(start)
            n = len(ref[chrom])
            if int(end) != c + 1 or not 0 <= c < n or strand not in ("+", "-"):
                raise ValueError(f"Expected one stranded genomic base at line {i}")
            left, right = c - 50000, c + 50000
            seq = "N" * max(0, -left) + ref[chrom][max(0,left):min(n,right)] + "N" * max(0,right-n)
            yield (name if name != "." else f"{chrom}:{c}:{strand}"), strand, seq


def encode(seq, strand, local_only=False):
    seq = seq.upper()
    length = 2114 if local_only else 100000
    if len(seq) != length or set(seq) - set("ACGTNRYSWKMBDHV"):
        raise ValueError(f"Expected exactly {length} IUPAC DNA bases per record. For 2114 bp use --local-only.")
    if strand == "-":
        seq = seq.translate(pf.COMPLEMENT)[::-1]
    return pf.one_hot(seq)


def load_weights(model, path, device):
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    return model.eval().requires_grad_(False).to(device)


class Predictor:
    def __init__(self, species, device, backbone, model_dir=None):
        if (species is None) == (model_dir is None):
            raise ValueError("Specify exactly one species or model directory")
        weights = Path(model_dir) if model_dir else ROOT / "weights" / species
        config_dir = weights if model_dir else ROOT / "configs" / species
        cfg = json.loads((config_dir / "config.json").read_text())
        self.name = species or weights.resolve().name
        self.device, self.backbone = device, backbone
        labels = cfg.get("archive_model_output_labels") or cfg["model_output_stage_order"]
        self.order = cfg.get("canonical_output_permutation", list(range(len(labels))))
        if not labels or sorted(self.order) != list(range(len(labels))) or len(set(labels)) != len(labels):
            raise ValueError("Invalid model stage mapping")
        self.labels = [labels[i] for i in self.order]
        if not {"checkpoint_sha256", "stats_sha256"} <= cfg.keys():
            raise ValueError("Expected the complete model directory exported by train.py")
        checkpoint = weights / "best_model.pt"
        if digest(checkpoint) != cfg["checkpoint_sha256"]:
            raise ValueError("Model checkpoint checksum mismatch")
        self.checkpoint_sha = cfg["checkpoint_sha256"]
        net = BPNetPuffinAttention(puffin_channels=64, num_stages=len(labels),
                                   channels=cfg.get("channels", 128),
                                   attention_heads=cfg.get("attention_heads", 4),
                                   attention_window=cfg.get("attention_window", 33),
                                   dropout=cfg.get("dropout", 0.1))
        self.net = load_weights(net, checkpoint, device)
        stats = weights / "puffin_train_channel_stats.npz"
        if digest(stats) != cfg["stats_sha256"]:
            raise ValueError("Normalization checksum mismatch")
        with np.load(stats) as z:
            self.mean, self.std = [torch.tensor(z[k], device=device, dtype=torch.float32).view(1,64,1)
                                   for k in ("mean", "std")]

    @torch.inference_mode()
    def predict(self, batch, round_features=False, *, local_only=False):
        x = torch.from_numpy(np.stack(batch)).to(self.device)
        length = 2114 if local_only else 100000
        if x.shape[1:] != (4, length):
            raise ValueError(f"Expected a batch of 4 x {length} DNA arrays")
        if local_only:
            if round_features:
                raise ValueError("No Puffin-D features to round in local-only mode")
            logits, counts, activity = self.net(x, None, use_puffin=False)
        else:
            h = self.backbone.forward_features(x)[:, :, 49500:50500]
            if round_features:
                h = h.half().float()
            logits, counts, activity = self.net(x[:, :, 48943:51057], (h-self.mean)/self.std)
        prob = logits.softmax(-1)
        total = counts.expm1().clamp_min(0)
        outputs = [counts, total, activity.sigmoid(), prob, prob * total.unsqueeze(-1)]
        if not all(t.isfinite().all() for t in outputs):
            raise ValueError("Non-finite prediction")
        return [t[:, self.order].cpu().numpy() for t in outputs]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    models = parser.add_mutually_exclusive_group(required=True)
    models.add_argument("--species", choices=SPECIES, help="bundled model")
    models.add_argument("--model-dir", type=Path, help="model directory exported by train.py")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--fasta", type=Path, help="genomic forward strand, 100000 bp or 2114 bp with --local-only")
    source.add_argument("--bed", type=Path, help="one-base BED6 with strand")
    parser.add_argument("--genome", type=Path, help="reference FASTA for BED6")
    parser.add_argument("--strand", choices=["+", "-"], help="FASTA only, default +")
    parser.add_argument("--local-only", action="store_true",
                        help="experimental 2114 bp FASTA ablation without Puffin-D, no separate training")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--round-features", action="store_true", help="round features to float16 like the training cache")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--puffin", type=Path, help="local Puffin-D checkpoint for offline use")
    parser.add_argument("--out", required=True, type=Path, help="new output directory")
    a = parser.parse_args(argv)
    if bool(a.bed) != bool(a.genome) or (a.bed and a.strand):
        parser.error("Use --bed with --genome, or --fasta with optional --strand")
    if a.local_only and (a.bed or a.puffin or a.round_features):
        parser.error("--local-only requires FASTA and cannot use Puffin-D options")
    mode = "local_only_ablation" if a.local_only else "full"
    if a.local_only:
        print("Warning: experimental ablation. The checkpoint was trained with Puffin-D. "
              "Local-only predictions have not been independently calibrated.", file=sys.stderr)
    if min(a.threads, a.batch_size) < 1 or a.out.exists():
        parser.error("Use positive batch/thread counts and a new output directory")
    torch.set_num_threads(a.threads)
    records = bed_records(a.bed,a.genome) if a.bed else fasta_records(a.fasta,a.strand or "+")
    seen, model = set(), None
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=a.out.parent) as temp:
        dest = Path(temp) / "output"
        dest.mkdir()
        with (dest/"predictions.tsv").open("w",newline="") as f:
            writer = csv.writer(f, delimiter="\t",lineterminator="\n")
            writer.writerow(["id","strand","model","stage","log1p_total","total_rpm","activity_probability","profile_file","stage_index","summit_index","mode"])
            from itertools import islice
            while True:
                chunk = list(islice(records,a.batch_size))
                if not chunk:
                    break
                dna = []
                for name, strand, seq in chunk:
                    if name in seen:
                        raise ValueError(f"Duplicate identifier {name}")
                    seen.add(name)
                    dna.append(encode(seq,strand,a.local_only))
                if model is None:
                    backbone = None if a.local_only else load_weights(pf.PuffinD(),puffin_path(a.puffin),a.device)
                    model = Predictor(a.species,a.device,backbone,a.model_dir)
                c,t,v,p,y = model.predict(dna, a.round_features, local_only=a.local_only)
                for j,(name,strand,_) in enumerate(chunk):
                    file = f"profile_{len(seen)-len(chunk)+j:06d}.npz"
                    idx = 500 if strand == "+" else 499
                    np.savez_compressed(dest/file, id=name, stages=model.labels, rel_bp=np.arange(1000)-idx,
                                        probability=p[j], rpm=y[j], mode=mode)
                    for k,label in enumerate(model.labels):
                        writer.writerow([name,strand,model.name,label,c[j,k],t[j,k],v[j,k],file,k,idx,mode])
        if not seen:
            parser.error("No input records")
        dest.rename(a.out)
    print(f"Wrote {len(seen)} predictions to {a.out}")


if __name__ == "__main__":
    main()
