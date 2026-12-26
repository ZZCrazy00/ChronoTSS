# Zebrafish CAGE Workflow

12-stage zebrafish embryogenesis CAGE time course from [Nepal et al., *Genome Research*](https://doi.org/10.1101/gr.153692.112) ([SRA055273](https://www.ncbi.nlm.nih.gov/sra/?term=SRA055273), [BigWigs](http://zeprome.genereg.net/downloads/danRer7/)). Please cite the original study.

> [!IMPORTANT]
> **Train a new model before predicting.** The bundled 6- and 7-stage mammalian checkpoints do not match these 12 zebrafish stages. Reuse frozen Puffin-D and train ChronoTSS on the CAGE targets using the fixed chromosome split below (not a reproduction of a historical cross-validation run).

## 1. Prepare Data

Run from the repository root on **Linux** with [Paraclu](https://gitlab.com/mcfrith/paraclu) (`paraclu` and `paraclu-cut`) on `PATH`:

```bash
python -m pip install -r requirements.txt
python CAGE/download.py
python CAGE/call_peak.py
python CAGE/prepare_data.py
```

- **Checksums**: `download.py` verifies all 24 stranded BigWigs against [tracks.sha256](tracks.sha256) (using combined `prim6` tracks) and `danRer7.2bit` against UCSC's MD5.
- **Precomputed NPZs**: If you already have `{train,val,test}_data_2114bp.npz`, place them in `data/CAGE/input_data/` and skip `call_peak.py` and `prepare_data.py` (`data/CAGE/raw/danRer7.2bit` is still needed for feature extraction).
- **Stages** (defined in [call_peak.py](call_peak.py)):
  `unfertilized.egg`, `fertilized.egg`, `64cells`, `512cells`, `high`, `oblong`, `sphere.dome`, `30p.dome`, `shield`, `somites`, `prim6`, `prim20`.
- **Peaks & splits**: Paraclu runs per stage/strand (`min_value=1`, `max_length=200`, `density_rise=2`); summits are chosen by max summed same-strand signal and deduplicated within 50 bp. Splits: `chr10` (val), `chr8`/`chr9` (test), remaining chromosomes (train).
- **Conventions**: CAGE NPZ `center` is **1-based** (BED: `start = center - 1, end = center`; mammalian Smart NPZs are 0-based). Arrays include 16 bp jitter margins on each side; minus-strand DNA is reverse-complemented and profiles reversed. Output `rpm` follows the units of the input BigWigs.

## 2. Quick Software Check (10 Real Sites)

Uses 6 train / 2 val / 2 test sites (both strands per split) for pipeline verification only. Add `--puffin /path/to/puffin_D.pth` for offline runs.

```bash
python CAGE/example.py
python CAGE/features.py --data-dir work/cage_example
python train_cached.py --data-dir work/cage_example --epochs 1 --batch-size 2 --out work/cage_check
python predict.py --model-dir work/cage_check --fasta work/cage_example/query.fa --out work/cage_predictions
```

Verify `work/cage_predictions/predictions.tsv` (12 stage rows) and `profile_000000.npz` (12 × 1,000 profiles).

## 3. Full Training and Prediction

Run on a machine with enough RAM to load all splits (use `--device cpu` if no GPU is available; use `--splits val test` to extract only missing splits):

```bash
python CAGE/features.py --device cuda:0 --batch-size 4
python train_cached.py --data-dir data/CAGE/input_data --device cuda:0 --out work/cage_model
python predict.py --model-dir work/cage_model --fasta sites.fa --out work/cage_full_predictions
```

Supply 100 kb forward-strand FASTA windows (add `--strand -` for minus strand), or `--bed sites.bed --genome danRer7.fa` for mixed strands. For other assays or custom stage orders, see [docs/workflow.md](../docs/workflow.md).
