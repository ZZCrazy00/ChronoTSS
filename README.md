# ChronoTSS

Predict stage-resolved transcription initiation around a candidate transcription start site (TSS) from genomic DNA. Each species model returns a strand-oriented 1,000-base profile, an estimated total signal and an activity score for each developmental stage. Supply a candidate coordinate or a 100 kb sequence. The tool does not search an entire genome for new promoters.

## Run the example

Use a fresh Python environment (Python 3.10 or 3.11 recommended). From the extracted repository directory, run

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python predict.py --species mouse --fasta examples/demo.fa --out predictions
head predictions/predictions.tsv
```

The five trained models and their training-set normalization statistics are included. The first run downloads the shared [Puffin-D](https://github.com/jzhoulab/puffin) weights from [Zenodo](https://zenodo.org/records/7941729) to `~/.cache/chronotss/puffin_D.pth`. For offline use, download [puffin_D.pth](https://zenodo.org/records/7941729/files/puffin_D.pth?download=1) on a connected machine and pass `--puffin /path/to/puffin_D.pth`. The predictor verifies SHA-256 checksums before loading the weights and normalization arrays.

The example uses synthetic DNA for a software check. Compare the output with [the CPU example](examples/expected.tsv). Floating-point results can vary across devices and library versions. Each run requires a **new output directory**. The default uses CPU, four threads and one sequence per batch. Set `--device cuda:0` on a CUDA-capable installation. Increase `--batch-size` as memory permits.

## Predict your own sites

### BED6 and a genome FASTA

Give each site a unique name. Use six tab-separated fields and a one-base, zero-based, half-open interval. The fifth field is ignored. The chromosome names must match the reference. Use a plain FASTA with an accompanying .fai index or allow pyfaidx to create the index.

```bash
printf 'chr1\t100000\t100001\tsite1\t0\t+\nchr1\t200000\t200001\tsite2\t0\t-\n' > sites.bed
python predict.py --species mouse --bed sites.bed --genome mm10.fa --out mouse_sites
```

The example coordinates illustrate the format. For BED start c, the predictor extracts [c − 50,000, c + 50,000) in reference orientation, pads beyond chromosome ends with N and reverse-complements negative-strand inputs.

### FASTA

Each record must contain **exactly 100,000 bases** in genomic forward orientation using the same window as above. The first word of each header must be unique. Ambiguous IUPAC bases are encoded as zeros. FASTA files ending in .gz are supported. All records use the same strand (default +). For mixed strands use BED6.

```bash
python predict.py --species pig --fasta sites.fa.gz --strand - --out pig_sites
```

The species flag selects the trained model. Cross-species predictions can be affected by sequence distribution and model calibration. They cannot by themselves identify cellular mechanisms.

| Model | Training reference | Output stages after Oocyte and Zygote |
|---|---|---|
| mouse | mm10 | Early-2-cell, Late-2-cell, 4-cell, 8-cell, 16-cell |
| rabbit | OryCun2.0 | 2-cell, 4-cell, 8-cell, 16-cell, Morula |
| pig | Sscrofa11.1 | 2-cell, 4-cell, 5-8cells, ~16cells, Morula |
| cow | Btau_5.0.1 | 2-cell, 4-cell, 5-8cells, ~16cells, Morula |
| macaque | Mmul_8.0.1 | 2-cell, 4-cell, 8-cell, 16-cell |

## Read the output

Each row of `predictions.tsv` corresponds to one input and stage. The stage labels follow developmental order, with the pig checkpoint channels reordered according to its configuration.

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

The model combines the central 2,114 bases with 64 channels of Puffin-D features cropped to the central 1,000 bases. The default keeps features in FP32. Use `--round-features` to reproduce float16 rounding before normalization in the training cache.

## Research code

Prediction is independent of the training data. Rebuilding the training and attribution analyses requires additional data and tools. Install `requirements-research.txt` and run each entry point with `--help` for options.

| Task | Source |
|---|---|
| Data preparation, assemblies and stages | [Smart/data](Smart/data), [species configuration](Smart/data/species_config.py) |
| Frozen feature extraction | [pretrain_feature.py](Smart/pretrain_feature.py) |
| Training, architecture and objective | [main.py](Smart/main.py), [model](Smart/model/bpnet_puffin_attention.py), [loss.py](Smart/loss.py), [trainer.py](Smart/trainer.py) |
| Cross-species and joint analyses | [cross_test.py](Smart/cross_test.py), [merge_test.py](Smart/merge_test.py) |
| Expected integrated gradients and motif discovery | [full_attribution.py](Smart/model/full_attribution.py), [motif_analysis.py](Smart/downstream_analysis/motif_analysis.py), [cross_species_eig.py](Smart/downstream_analysis/cross_species_eig.py) |

The research scripts use the original data layout. Run `python setup_research.py` to copy the bundled checkpoints, configurations and normalization arrays to their expected locations. Existing files with different contents are preserved and cause the command to stop. Use separate directories for new training runs.

The study data are available through [GEO GSE225056](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE225056). Raw-read processing requires species references, run metadata, [Smartseq5](https://github.com/meoomen/Smartseq5/tree/1b791a5095c0858604122cf4748982e4daf41e2f) under `Smart/data/vendor/Smartseq5`, STAR, Trimmomatic, SAMtools, BEDTools and Paraclu. Motif discovery additionally requires TF-MoDISco. Raw reads, genomes, intermediate arrays and manuscript figures are excluded.

## Validation

```bash
python -m unittest discover -s tests -v
# With research dependencies installed
python -m unittest discover -s Smart/downstream_analysis/tests -v
```

CPU inference was exercised with all five models. On two pig chromosome 8 sites (one per strand), the largest absolute discrepancy from archived log-count predictions across stages was 0.00228 or less. The source of this small discrepancy remains unresolved. This limited check does not establish exact numerical reproduction across the genome.
