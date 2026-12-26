"""Explain a stage's predicted log(1 + total) through both DNA paths."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

from predict import (Predictor, SPECIES, bed_records, encode, fasta_records,
                     load_weights, pf, puffin_path)
from Smart.downstream_analysis.motif_analysis import (
    FullSequenceCountTarget, dinucleotide_shuffle, expected_integrated_gradients,
)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    models = p.add_mutually_exclusive_group(required=True)
    models.add_argument("--species", choices=SPECIES)
    models.add_argument("--model-dir", type=Path)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--fasta", type=Path, help="100 kb per record")
    src.add_argument("--bed", type=Path, help="single-base BED6")
    p.add_argument("--genome", type=Path)
    p.add_argument("--strand", choices=["+", "-"], help="FASTA only, default +")
    p.add_argument("--stage", required=True, help="exact output stage label")
    p.add_argument("--backgrounds", type=int, default=25)
    p.add_argument("--steps", type=int, default=26, help="Gauss-Legendre points per reference")
    p.add_argument("--internal-batch", type=int, default=1)
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--puffin", type=Path)
    p.add_argument("--seed", type=int, default=23)
    p.add_argument("--row-seed", action="store_true",
                   help="use seed + row index, for the archived mouse Oocyte cohort")
    p.add_argument("--out", type=Path, required=True, help="new .npz file")
    a = p.parse_args(argv)
    if bool(a.bed) != bool(a.genome) or (a.bed and a.strand):
        p.error("Use --bed with --genome, or --fasta with optional --strand")
    if a.out.suffix != ".npz" or a.out.exists():
        p.error("Choose a new .npz output file")
    if a.seed < 0 or min(a.backgrounds, a.internal_batch, a.threads) < 1 or a.steps < 2:
        p.error("Use positive settings and at least two integration steps")
    torch.set_num_threads(a.threads)
    m = Predictor(a.species, a.device, None, a.model_dir)
    if a.stage not in m.labels:
        p.error(f"Unknown stage. Choose from {m.labels}")
    channel = m.order[m.labels.index(a.stage)]
    backbone = load_weights(pf.PuffinD(), puffin_path(a.puffin), a.device)
    records = (bed_records(a.bed, a.genome) if a.bed
               else fasta_records(a.fasta, a.strand or "+"))
    ids, strands, scores, bases, diagnostics = [], [], [], [], []
    seen = set()
    for name, strand, seq in records:
        if name in seen:
            raise ValueError(f"Duplicate site ID: {name}")
        seen.add(name)
        x = encode(seq, strand)
        local = x[:, 48943:51057]
        seed = hashlib.sha256(f"{a.seed}/{name}/{strand}".encode()).digest()
        rng = np.random.default_rng(a.seed + len(ids) if a.row_seed else int.from_bytes(seed[:8], "little"))
        refs = np.stack([dinucleotide_shuffle(local, rng) for _ in range(a.backgrounds)])
        full = torch.from_numpy(x[None]).to(a.device)
        target = FullSequenceCountTarget(m.net, backbone, full, m.mean, m.std,
                                         channel, 2114, 1000).eval()
        h, qc = expected_integrated_gradients(
            target, full[:, :, 48943:51057], torch.from_numpy(refs).to(a.device),
            a.steps, a.internal_batch)
        bases.append(x[:, 49500:50500].astype(np.uint8))
        scores.append(h[:, 557:1557].copy())
        ids.append(name)
        strands.append(strand)
        diagnostics.append(qc)
        print(f"{name}: completeness delta {qc['completeness_delta']:.5g}", flush=True)
    if not ids:
        p.error("No sequences")
    one_hot, hypothetical = np.stack(bases), np.stack(scores)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("xb") as f:
        np.savez_compressed(f, ids=ids, strands=strands, one_hot=one_hot, hypothetical=hypothetical,
                            actual=(one_hot * hypothetical).sum(axis=1), stage=a.stage, model=m.name,
                            checkpoint_sha256=m.checkpoint_sha, seed=a.seed, row_seed=a.row_seed, steps=a.steps,
                            backgrounds=a.backgrounds, **{k: [q[k] for q in diagnostics] for k in diagnostics[0]})
    print(f"Saved {len(ids)} sites to {a.out}")


if __name__ == "__main__":
    main()
