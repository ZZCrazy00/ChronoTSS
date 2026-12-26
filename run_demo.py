"""Run a small offline-capable ChronoTSS tutorial from the repository root."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch

import predict
import train
import attribution
import run_modisco


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("work/demo"))
    parser.add_argument("--puffin", type=Path, help="optional offline Puffin-D file")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    d = args.out.resolve()
    if d.exists():
        parser.error("Use a fresh output directory")
    demo = predict.ROOT / "examples/workflow"
    common = ["--device", args.device, "--puffin", str(predict.puffin_path(args.puffin))]
    query = ["--fasta", str(demo/"query.fa")]
    custom = ["--model-dir", str(d/"model")]
    print("1/5  Predict with the published mouse model", flush=True)
    predict.main(common + query + ["--species", "mouse", "--out", str(d/"pretrained")])
    print("2/5  Fit a small demonstration model", flush=True)
    train.main(common + ["--fasta", str(demo/"sites.fa.gz"), "--signals", str(demo/"signals.npz"),
                         "--epochs", "1", "--batch-size", "2", "--out", str(d/"model")])
    print("3/5  Load the new model and predict the held-out site", flush=True)
    predict.main(common + query + custom + ["--out", str(d/"custom")])
    print("4/5  Explain the new model with reduced integration settings", flush=True)
    attribution.main(common + query + custom + ["--stage", "Oocyte", "--backgrounds", "1",
                                               "--steps", "2", "--out", str(d/"site.npz")])
    with np.load(d/"site.npz") as z, (d/"custom/predictions.tsv").open() as f:
        row = next(csv.DictReader(f, delimiter="\t"))
        assert row["stage"] == z["stage"].item() and row["id"] == z["ids"][0]
        np.testing.assert_allclose(z["predicted_log_count"], float(row["log1p_total"]), atol=1e-4)
        np.testing.assert_allclose(z["actual"], (z["one_hot"] * z["hypothetical"]).sum(1))
    if args.device.startswith("cuda"):
        torch.cuda.empty_cache()
    print("5/5  Discover motifs in a separate archived cohort (1,024 sites)", flush=True)
    run_modisco.main(["--input", str(demo/"mouse_oocyte_eig.npz"),
                      "--max-seqlets", "500", "--out", str(d/"motifs")])
    print(f"Demo complete. See {d}")


if __name__ == "__main__":
    main()
