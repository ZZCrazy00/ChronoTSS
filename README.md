# ChronoTSS

Predict stage-resolved transcription initiation around a candidate transcription start site (TSS) from genomic DNA. Each species model returns a strand-oriented 1,000-base profile, an estimated total signal and an activity score for each developmental stage. The tool evaluates supplied candidate sites.

## Try the complete workflow

Use Python 3.10 or 3.11 in a fresh environment. Run from the repository root.

```bash
python -m pip install -r requirements.txt
python run_demo.py
```

The demo predicts a mouse site, trains on ten examples split 6/2/2, reloads the new model and explains its prediction with expected integrated gradients (EIG). For motif discovery, TF-MoDISco uses a separate set of **1,024 archived mouse Oocyte EIG profiles**. The small training set and reduced integration settings are for software checks only.

Results appear in `work/demo/`. Start with `custom/predictions.tsv`, `site.npz` and `motifs/de_novo_motifs.tsv`. Use `--out work/another_run` to repeat. CPU is the default. The first run downloads Puffin-D. Offline users can add `--puffin /path/to/puffin_D.pth`.

**[Train on your own data, predict, run EIG and discover motifs](docs/workflow.md)** · [中文教程](docs/workflow_zh.md) · [Example data](examples/workflow/README.md)

## Model inputs and outputs

**ChronoTSS uses 2,114 bp of local DNA to predict a 1,000 bp profile for each stage.** The full model also takes context features from frozen Puffin-D. The prediction script handles feature extraction automatically before calling ChronoTSS.

1. Orient a 100 kb genomic window to the transcription strand and run Puffin-D. Keep the central 1,000 positions of its 64 hidden channels and normalize them using the training statistics for the selected model.
2. Pass the central 2,114 bp of one-hot DNA and the aligned 64 × 1,000 feature array to ChronoTSS. Its BPNet branch processes the DNA and attention integrates the two inputs.
3. Return a 1,000 bp profile, total signal and activity score for each stage.

| Available input | Command options | Interpretation |
|---|---|---|
| Candidate coordinates and a reference genome | `--bed sites.bed --genome genome.fa` | Full model, recommended |
| 100 kb around each candidate | `--fasta sites.fa` | Full model, same feature extraction |
| Only 2,114 bp around each candidate | `--fasta local.fa --local-only` | Experimental ablation, limited to the local DNA branch |

## Prediction only

Use a fresh Python environment (Python 3.10 or 3.11 recommended). From the extracted repository directory, run

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python predict.py --species mouse --fasta examples/demo.fa --out predictions
head predictions/predictions.tsv
```

The five trained models and their training-set normalization statistics are included. The first full-model run downloads the shared [Puffin-D](https://github.com/jzhoulab/puffin) weights from [Zenodo](https://zenodo.org/records/7941729) to `~/.cache/chronotss/puffin_D.pth`. For offline use, download [puffin_D.pth](https://zenodo.org/records/7941729/files/puffin_D.pth?download=1) on a connected machine and pass `--puffin /path/to/puffin_D.pth`. The predictor verifies SHA-256 checksums before loading the weights and normalization arrays.

The example uses synthetic DNA for a software check. Compare the output with [the CPU example](examples/expected.tsv). Floating-point results can vary across devices and library versions. Each run requires a **new output directory**. To use your own trained model, replace `--species mouse` with `--model-dir work/model` from [the training tutorial](docs/workflow.md). The default uses CPU, four threads and one sequence per batch. Set `--device cuda:0` on a CUDA-capable installation. Increase `--batch-size` as memory permits.

## Predict transcription initiation at candidate sites

### BED6 and a genome FASTA

Give each site a unique name. Use six tab-separated fields and a one-base, zero-based, half-open interval. The fifth field is ignored. The chromosome names must match the reference. Use a plain FASTA with an accompanying .fai index or allow pyfaidx to create the index.

```bash
printf 'chr1\t100000\t100001\tsite1\t0\t+\nchr1\t200000\t200001\tsite2\t0\t-\n' > sites.bed
python predict.py --species mouse --bed sites.bed --genome mm10.fa --out mouse_sites
```

The example coordinates illustrate the format. For BED start c, the predictor extracts [c − 50,000, c + 50,000) in reference orientation, pads beyond chromosome ends with N and reverse-complements negative-strand inputs.

### Full model from FASTA

Each record must contain **exactly 100,000 bases** in genomic forward orientation using the same window as above. The first word of each header must be unique. Ambiguous IUPAC bases are encoded as zeros. FASTA files ending in .gz are supported. All records use the same strand (default +). For mixed strands use BED6.

```bash
python predict.py --species pig --fasta sites.fa.gz --strand - --out pig_sites
```

### Local DNA only (2,114 bp, experimental)

Use this option when flanking sequence is unavailable. Supply exactly 2,114 bases per FASTA record in genomic forward orientation, spanning [c − 1,057, c + 1,057) for a zero-based anchor c. Use `--strand -` for negative-strand sites. The output still covers the central 1,000 bases.

```bash
python predict.py --species mouse --fasta examples/demo_2114.fa --local-only --out local_predictions
```

This mode skips the Puffin-D download, feature extraction, attention and fusion. It applies the existing output heads directly to the local representation. The supplied checkpoints were trained with Puffin-D context. **The local-only mode has no separate training or calibration.** Its accuracy is unknown and its scores may shift substantially. Use the full model for comparisons with the paper. A 2,114 bp record without the explicit flag raises an error.

The species flag selects the trained model. Cross-species predictions can be affected by sequence distribution and model calibration. They cannot by themselves identify cellular mechanisms.

| Model | Training reference | Output stages after Oocyte and Zygote |
|---|---|---|
| mouse | mm10 | Early-2-cell, Late-2-cell, 4-cell, 8-cell, 16-cell |
| rabbit | OryCun2.0 | 2-cell, 4-cell, 8-cell, 16-cell, Morula |
| pig | Sscrofa11.1 | 2-cell, 4-cell, 5-8cells, ~16cells, Morula |
| cow | Btau_5.0.1 | 2-cell, 4-cell, 5-8cells, ~16cells, Morula |
| macaque | Mmul_8.0.1 | 2-cell, 4-cell, 8-cell, 16-cell |

## Read the output

The `mode` field in both TSV and NPZ outputs identifies `full` or `local_only_ablation`. Each row of `predictions.tsv` corresponds to one input and stage. The stage labels follow developmental order, with the pig checkpoint channels reordered according to its configuration.

- `log1p_total` is the count-head prediction. `total_rpm` is its inverse transformation, max(0, exp(log1p_total) − 1), in reads per million.
- `activity_probability` is the sigmoid of the separate activity logit. It is not used to rescale the profile.
- `profile_file` points to one NumPy archive per input. `stage_index` is the zero-based row in both profile matrices. `summit_index` locates the supplied anchor (500 on +, 499 on −), which can differ from the predicted peak.
- `rel_bp` increases in the direction of transcription. For genomic coordinate c, use c + rel_bp on + and c − rel_bp on −.

```python
import numpy as np
with np.load("predictions/profile_000000.npz") as p:
    print(p["stages"])
    print(p["probability"].sum(axis=1))  # one per stage
    print(p["rpm"].sum(axis=1))          # predicted stage totals
    print(p["rpm"][:, p["rel_bp"] == 0]) # signal at the supplied site
```

The full model keeps features in FP32. Use `--round-features` to reproduce float16 rounding before normalization in the training cache.

## Data and other assays

This repository includes five trained mammalian models, their normalization statistics and small example datasets. The original mammalian sequencing data are available from [GEO GSE225056](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE225056). See the [dataset sizes, chromosome splits and cached training instructions](docs/datasets.md). For new sites with your own signals, see the [training tutorial](docs/workflow.md).

ChronoTSS also supports CAGE and other assays that provide strand-specific, single-base transcription initiation profiles. We tested it on the zebrafish CAGE time course from [Nepal et al., *Dynamic regulation of the transcription initiation landscape at single nucleotide resolution during vertebrate embryogenesis*](https://doi.org/10.1101/gr.153692.112) ([SRA055273](https://www.ncbi.nlm.nih.gov/sra/?term=SRA055273), [BigWigs](http://zeprome.genereg.net/downloads/danRer7/)).

**The zebrafish dataset has 12 stages. Train a new ChronoTSS model before prediction.** The bundled six- and seven-stage models have different output channels. The [CAGE workflow](CAGE/README.md) covers download, peak calling, signal preparation, Puffin-D extraction, retraining and prediction with the new model.

## Research code

Prediction is independent of the training data. Rebuilding the training and attribution analyses requires additional data and tools. Use the same `requirements.txt` environment and run each entry point with `--help` for options.

| Task | Source |
|---|---|
| Data preparation, assemblies and stages | [Smart/data](Smart/data), [species configuration](Smart/data/species_config.py) |
| Frozen feature extraction | [pretrain_feature.py](Smart/pretrain_feature.py) |
| Training, architecture and objective | [main.py](Smart/main.py), [model](Smart/model/bpnet_puffin_attention.py), [loss.py](Smart/loss.py), [trainer.py](Smart/trainer.py) |
| Cross-species and joint analyses | [cross_test.py](Smart/cross_test.py), [merge_test.py](Smart/merge_test.py) |
| Expected integrated gradients and motif discovery | [full_attribution.py](Smart/model/full_attribution.py), [motif_analysis.py](Smart/downstream_analysis/motif_analysis.py), [cross_species_eig.py](Smart/downstream_analysis/cross_species_eig.py) |

The research scripts use the original data layout. Run `python setup_research.py` to copy the bundled checkpoints, configurations and normalization arrays to their expected locations. Existing files with different contents are preserved and cause the command to stop. Use separate directories for new training runs.

Mammalian raw-read processing requires species references, run metadata, [Smartseq5](https://github.com/meoomen/Smartseq5/tree/1b791a5095c0858604122cf4748982e4daf41e2f) under `Smart/data/vendor/Smartseq5`, STAR, Trimmomatic, SAMtools, BEDTools and Paraclu. Motif discovery additionally requires TF-MoDISco. Raw reads, genomes, intermediate arrays and manuscript figures are excluded.
