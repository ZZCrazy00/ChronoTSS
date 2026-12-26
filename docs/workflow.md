# Train, predict and interpret

From the repository root, install `python -m pip install -r requirements-workflow.txt`. Run `python run_demo.py` for a quick check, or follow the steps below. Use fresh output paths. A GPU is optional. For offline use, supply `--puffin /path/to/puffin_D.pth` in steps 1–3.

## 1. Train a model

```bash
python train.py --fasta examples/workflow/sites.fa.gz \
  --signals examples/workflow/signals.npz --out work/model --epochs 1 --batch-size 2
```

The ten mouse examples teach the file format. One epoch is only a software check. For real training, omit `--epochs 1 --batch-size 2` to use up to 100 epochs and batches of 64. Add `--device cuda:0` for an available GPU. The script extracts frozen Puffin-D features, estimates normalization on the training split, selects by validation loss and evaluates on the test split. This entry point uses fixed windows without jitter. For the paper's jittered training pipeline see [Smart/main.py](../Smart/main.py).

**Your data.** Supply 100,000 bp per genomic-forward FASTA record, or replace `--fasta ...` with `--bed sites.bed --genome genome.fa` for one-base BED6 sites. FASTA takes a single strand (default +, use `--strand -` for minus). BED supports mixed strands. Use unique IDs and keep overlapping genomic regions in the same split.

Create a NumPy archive with one row per record. IDs match the first FASTA header word or BED column 4. Rows are joined by ID. Use string arrays for the metadata and your own stage names in channel order.

```python
import numpy as np
# ids and split have length N. stages has length S.
# signal is a nonnegative array of shape (N, S, 1000).
np.savez_compressed("signals.npz", ids=np.asarray(ids, dtype=str),
    split=np.asarray(split, dtype=str), stages=np.asarray(stages, dtype=str),
    Y=np.asarray(signal, dtype=np.float32))
```

Use all three split labels `train`, `val`, `test`. For zero-based anchor c, take signal from [c − 500, c + 500) on the target strand. Reverse the negative-strand vector so columns follow transcription. The anchor is column 500 on + and 499 on −. Use RPM for the supplied output units. Inspect [the example](../examples/workflow/README.md) before preparing your data.

## 2. Predict a held-out site

```bash
python predict.py --model-dir work/model --fasta examples/workflow/query.fa --out work/pred
```

Keep `best_model.pt`, `config.json` and `puffin_train_channel_stats.npz` together. Read `work/pred/predictions.tsv` and the linked profile arrays. In steps 2 and 3 you can substitute `--species mouse` for the published model.

## 3. Explain one stage

```bash
python attribution.py --model-dir work/model --stage Oocyte \
  --fasta examples/workflow/query.fa --backgrounds 1 --steps 2 --out work/site.npz
```

This fast check uses one shuffled reference and two integration points. For analysis, omit those two options to use 25 dinucleotide shuffles × 26 Gauss–Legendre points per site. Both DNA paths contribute to the gradient of predicted log(1 + total). The flanks outside the central 2,114 bp stay fixed.

```python
import numpy as np
with np.load("work/site.npz") as z:
    print(z["ids"], z["actual"].shape, z["completeness_delta"])
```

`actual` is signed EIG at the 1,000 observed bases. `completeness_delta` checks the entire 2,114 bp input. Check convergence and completeness before interpreting scores.

## 4. Discover motifs

One site cannot establish recurrent motifs. Try the supplied full-precision cohort first.

```bash
python run_modisco.py --input examples/workflow/mouse_oocyte_eig.npz \
  --max-seqlets 500 --out work/motifs
```

For **your own cohort**, use many held-out sites from the same model and stage. The next two commands pass freshly computed EIG directly to TF-MoDISco.

```bash
python attribution.py --model-dir work/model --stage Oocyte \
  --bed heldout.bed --genome genome.fa --out work/cohort.npz
python run_modisco.py --input work/cohort.npz --out work/cohort_motifs
```

Change the stage to match your training labels. TF-MoDISco consumes `one_hot` and `hypothetical` with shape (N, 4, 1000). Inspect `de_novo_motifs.tsv` for sequence patterns and seqlet counts, `de_novo_motifs.meme` for matrices and `modisco_results.h5` for full results.
