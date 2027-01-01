# ChronoTSS

**Stage-resolved transcription initiation prediction from genomic DNA across mammalian embryogenesis.**

ChronoTSS evaluates supplied candidate transcription start sites (TSSs) from DNA sequence and predicts, for each developmental stage, a strand-oriented 1,000 bp initiation profile, an estimated total signal, and an activity score.

[Overview](#overview) · [Installation](#installation) · [Quick Start](#quick-start) · [Pretrained Models](#pretrained-models) · [Usage](#usage-predicting-on-candidate-sites) · [Output Format](#output-format) · [Workflow Tutorial](docs/workflow.md) · [中文教程](docs/workflow_zh.md) · [Zebrafish CAGE](CAGE/README.md) · [Research Code](#research-code)

---

## Overview

ChronoTSS combines **2,114 bp of local DNA** with **100 kb genomic context** from frozen [Puffin-D](https://github.com/jzhoulab/puffin) to predict a 1,000 bp stage-resolved initiation profile. Feature extraction is handled automatically by `predict.py`.

![ChronoTSS overview](docs/overview.png)

1. Orient a 100 kb genomic window to the transcription strand, run frozen Puffin-D, and normalize the central 1,000 positions of its 64 hidden channels using the model's training statistics.
2. Feed the central 2,114 bp one-hot DNA (BPNet branch) and the aligned 64 × 1,000 Puffin-D features into ChronoTSS local cross-attention.
3. Output a 1,000 bp profile, predicted total signal, and activity probability for each developmental stage.

| Available input | CLI options | Mode |
|---|---|---|
| Candidate coordinates + reference genome | `--bed sites.bed --genome genome.fa` | Full model (recommended) |
| 100 kb windows around candidates | `--fasta sites.fa` | Full model (same feature extraction) |
| Only 2,114 bp around candidates | `--fasta local.fa --local-only` | Experimental ablation (local DNA branch only) |

---

## Installation

Use **Python 3.10 or 3.11** in a fresh virtual environment and run commands from the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

- **Bundled assets**: All five mammalian checkpoints and their training-set normalization statistics are included in `weights/` and `configs/`.
- **Puffin-D weights**: The first full-model run automatically downloads `puffin_D.pth` from [Zenodo](https://zenodo.org/records/7941729) to `~/.cache/chronotss/puffin_D.pth`.
- **Offline use**: Download [puffin_D.pth](https://zenodo.org/records/7941729/files/puffin_D.pth?download=1) on a connected machine and pass `--puffin /path/to/puffin_D.pth`.
- **Integrity**: SHA-256 checksums are verified before loading Puffin-D, ChronoTSS checkpoints, and normalization arrays.

---

## Quick Start

### 1. Run prediction only

```bash
python predict.py --species mouse --fasta examples/demo.fa --out predictions
head predictions/predictions.tsv
```

`examples/demo.fa` contains synthetic DNA for a quick software check. Compare the output against [examples/expected.tsv](examples/expected.tsv) (minor floating-point differences across devices and library versions are expected).

### 2. Run the end-to-end tutorial demo

```bash
python run_demo.py
```

The demo runs five software checks in `work/demo/` (pass `--out work/another_run` to repeat, or `--puffin /path/to/puffin_D.pth` offline):

1. Predicts a mouse site with the pretrained model.
2. Trains a tiny demonstration model on 10 sites (6/2/2 split).
3. Reloads the custom model and predicts a held-out site (`custom/predictions.tsv`).
4. Explains the prediction with expected integrated gradients (`site.npz`).
5. Runs TF-MoDISco on a separate archived cohort of **1,024 mouse Oocyte EIG profiles** (`motifs/de_novo_motifs.tsv`).

> [!NOTE]
> The 10-site training split and reduced EIG integration settings in `run_demo.py` are for software verification only.

---

## Pretrained Models

All five species models include `Oocyte` and `Zygote` followed by species-specific post-zygotic stages:

| `--species` | Training assembly | Stages after `Oocyte` and `Zygote` | Total stages |
|---|---|---|---:|
| `mouse` | mm10 | `Early-2-cell`, `Late-2-cell`, `4-cell`, `8-cell`, `16-cell` | 7 |
| `rabbit` | OryCun2.0 | `2-cell`, `4-cell`, `8-cell`, `16-cell`, `Morula` | 7 |
| `pig` | Sscrofa11.1 | `2-cell`, `4-cell`, `5-8cells`, `~16cells`, `Morula` | 7 |
| `cow` | Btau_5.0.1 | `2-cell`, `4-cell`, `5-8cells`, `~16cells`, `Morula` | 7 |
| `macaque` | Mmul_8.0.1 | `2-cell`, `4-cell`, `8-cell`, `16-cell` | 6 |

- To use a model trained with `train.py` or `train_cached.py`, replace `--species <name>` with `--model-dir <path>`.
- Cross-species predictions can be affected by sequence distribution and calibration shifts and cannot by themselves establish cellular mechanisms.

---

## Usage: Predicting on Candidate Sites

### BED6 + reference genome (recommended)

Provide a six-column, tab-separated BED6 file with **one-base, zero-based, half-open intervals** (`end = start + 1`) and unique site names in column 4 (column 5 is ignored). Chromosome names must match the reference FASTA (plain FASTA with `.fai` index, or writable so `pyfaidx` can index it).

```bash
printf 'chr1\t100000\t100001\tsite1\t0\t+\nchr1\t200000\t200001\tsite2\t0\t-\n' > sites.bed
python predict.py --species mouse --bed sites.bed --genome mm10.fa --out mouse_sites
```

For BED start `c`, ChronoTSS extracts `[c - 50,000, c + 50,000)` on the reference strand, pads out-of-bounds edges with `N`, and reverse-complements `-` strand sequences.

### Full model from 100 kb FASTA

Each FASTA record must contain **exactly 100,000 bases** in genomic forward orientation centered on the candidate site (`.fa` or `.fa.gz`), with a unique first header word. Ambiguous IUPAC bases are encoded as zeros. All records share `--strand` (default `+`); use BED6 for mixed strands.

```bash
python predict.py --species pig --fasta sites.fa.gz --strand - --out pig_sites
```

### Local DNA only (2,114 bp, experimental)

When 100 kb flanks are unavailable, pass **exactly 2,114 bases** per record in genomic forward orientation spanning `[c - 1,057, c + 1,057)` with `--local-only` (and `--strand -` if needed):

```bash
python predict.py --species mouse --fasta examples/demo_2114.fa --local-only --out local_predictions
```

> [!WARNING]
> `--local-only` skips Puffin-D, attention, and fusion, applying the output heads directly to the local BPNet branch. The bundled checkpoints were trained with Puffin-D context and have **no separate local-only training or calibration**. Accuracy is unknown and scores may shift substantially. Use the full model for paper comparisons. Supplying 2,114 bp without `--local-only` raises an error.

### Common runtime options

- `--out <dir>`: Must be a **new output directory** for each run.
- `--device cpu` (default) or `--device cuda:0`: Select execution device.
- `--threads 4` / `--batch-size 1` (defaults): Adjust CPU threads and batch size as memory permits.
- `--round-features`: Round Puffin-D features to `float16` before normalization to match the training cache (default keeps `float32`).

---

## Output Format

Each run writes `predictions.tsv` and one compressed NumPy archive (`profile_000000.npz`, ...) per input site. Stage labels are ordered developmentally (the `pig` checkpoint channels are automatically reordered per its config).

| Field | Description |
|---|---|
| `mode` | `full` or `local_only_ablation` (present in both TSV and NPZ). |
| `log1p_total` | Raw count-head prediction, `log(1 + total)`. |
| `total_rpm` | Inverse transform, `max(0, exp(log1p_total) - 1)`, in reads per million. |
| `activity_probability` | Sigmoid of the separate activity logit (does not rescale the profile). |
| `profile_file`, `stage_index` | Path to the site's NPZ archive and 0-based row index in its matrices. |
| `summit_index` | Anchor index within the 1,000 bp window (`500` on `+`, `499` on `-`); may differ from the predicted peak. |
| `rel_bp` (in NPZ) | Offset along transcription direction (`c + rel_bp` on `+`, `c - rel_bp` on `-`). |

```python
import numpy as np

with np.load("predictions/profile_000000.npz") as p:
    print(p["stages"])
    print(p["probability"].sum(axis=1))   # sums to 1 per stage
    print(p["rpm"].sum(axis=1))           # predicted stage totals
    print(p["rpm"][:, p["rel_bp"] == 0])  # signal at the supplied anchor
```

---

## Training, Attribution & Other Assays

- **Custom workflow**: See [docs/workflow.md](docs/workflow.md) ([中文教程](docs/workflow_zh.md)) and [examples/workflow/README.md](examples/workflow/README.md) to train on your own profiles, run EIG attribution (`attribution.py`), and discover motifs with TF-MoDISco (`run_modisco.py`).
- **Mammalian datasets**: Original Smart-seq+5′ data are available at [GEO GSE225056](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE225056). Dataset sizes, chromosome splits, and cached training instructions are documented in [docs/datasets.md](docs/datasets.md).
- **Zebrafish CAGE**: ChronoTSS also supports CAGE and other single-base stranded TSS assays, demonstrated on the 12-stage zebrafish time course from [Nepal et al.](https://doi.org/10.1101/gr.153692.112) ([SRA055273](https://www.ncbi.nlm.nih.gov/sra/?term=SRA055273), [BigWigs](http://zeprome.genereg.net/downloads/danRer7/)). See [CAGE/README.md](CAGE/README.md).

> [!IMPORTANT]
> The zebrafish CAGE dataset has **12 stages** and requires training a new ChronoTSS model. The bundled 6- and 7-stage mammalian checkpoints cannot be used directly on it.

---

## Processed datasets

The processed core datasets for ChronoTSS are publicly available
on [Zenodo](https://doi.org/10.5281/zenodo.25659311).

The archive includes:

- Strand-specific transcription initiation profiles.
- Model-ready training, validation and test splits.
- Training-set Puffin-D feature normalization statistics.

| Species | Assay | Developmental stages | Archive |
|---------|-------|---------------------|---------|
| Mouse | Smart-seq+5′ | 7 | Smart_mouse_core.tar |
| Rabbit | Smart-seq+5′ | 7 | Smart_rabbit_core.tar |
| Pig | Smart-seq+5′ | 7 | Smart_pig_core.tar |
| Cow | Smart-seq+5′ | 7 | Smart_cow_core.tar |
| Rhesus macaque | Smart-seq+5′ | 6 | Smart_macaque_core.tar |
| Zebrafish | CAGE | 12 | CAGE_zebrafish_core.tar |

These datasets enable model training and evaluation without
reprocessing the original sequencing reads.

## Research Code

Prediction is self-contained. Rebuilding the full training, cross-species, and attribution analyses requires the same `requirements.txt` environment plus raw data and external tools. Run any entry point with `--help` for options.

| Task | Source |
|---|---|
| Data preparation, assemblies, and stages | [Smart/data](Smart/data), [species_config.py](Smart/data/species_config.py) |
| Frozen Puffin-D feature extraction | [pretrain_feature.py](Smart/pretrain_feature.py) |
| Training, architecture, and loss | [main.py](Smart/main.py), [bpnet_puffin_attention.py](Smart/model/bpnet_puffin_attention.py), [loss.py](Smart/loss.py), [trainer.py](Smart/trainer.py) |
| Cross-species and joint analyses | [cross_test.py](Smart/cross_test.py), [merge_test.py](Smart/merge_test.py) |
| EIG attribution and motif discovery | [full_attribution.py](Smart/model/full_attribution.py), [motif_analysis.py](Smart/downstream_analysis/motif_analysis.py), [cross_species_eig.py](Smart/downstream_analysis/cross_species_eig.py) |

Run `python setup_research.py` to copy bundled checkpoints, configs, and normalization stats into the original research directory layout (existing files with differing contents are preserved and halt execution; use separate directories for new runs).

Raw mammalian read processing additionally requires reference genomes, run metadata, [Smartseq5](https://github.com/meoomen/Smartseq5/tree/1b791a5095c0858604122cf4748982e4daf41e2f) under `Smart/data/vendor/Smartseq5`, STAR, Trimmomatic, SAMtools, BEDTools, and Paraclu. Raw reads, genomes, intermediate arrays, and manuscript figures are excluded from Git.

---

## Citation & License

- **Citation**: If you use ChronoTSS in your research, please cite the ChronoTSS manuscript (citation details to be added upon publication) and the original data producers ([GSE225056](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE225056), [Nepal et al.](https://doi.org/10.1101/gr.153692.112), and [Puffin](https://github.com/jzhoulab/puffin)).
- **License**: Please refer to the repository license terms (add a `LICENSE` file if distributing under an open-source license).
