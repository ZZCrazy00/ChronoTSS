# Zebrafish CAGE workflow

We used the 12-stage zebrafish CAGE time course from [Nepal et al., Genome Research](https://doi.org/10.1101/gr.153692.112). The [raw reads](https://www.ncbi.nlm.nih.gov/sra/?term=SRA055273) and [processed tracks](http://zeprome.genereg.net/downloads/danRer7/) are available from the original study. Please cite the data producers.

**Train a new model before predicting.** ChronoTSS learns separate outputs for each stage. The bundled mammalian checkpoints have six or seven stages. They cannot predict these 12 zebrafish stages by relabeling channels. Reuse frozen Puffin-D and train the ChronoTSS network on the CAGE targets. The commands below use the current ChronoTSS trainer and a fixed chromosome split. They do not reproduce a historical cross-validation run.

## Prepare the data

Run from the repository root on Linux. Install [Paraclu](https://gitlab.com/mcfrith/paraclu) and make both `paraclu` and `paraclu-cut` available on PATH.

```bash
python -m pip install -r requirements.txt
python CAGE/download.py
python CAGE/call_peak.py
python CAGE/prepare_data.py
```

The downloader checks 24 strand-specific CAGE BigWigs against [SHA-256 checksums](tracks.sha256) and verifies the [UCSC danRer7 reference](https://hgdownload.soe.ucsc.edu/goldenPath/danRer7/bigZips/) against its published MD5. The prim6 tracks are the combined tracks. Do not add the replicates a second time. If you already have the three processed NPZ files, put them under `data/CAGE/input_data/` and skip peak calling and window preparation. Feature extraction still requires `data/CAGE/raw/danRer7.2bit`.

The stage order is defined in [call_peak.py](call_peak.py) and saved in each NPZ.

```text
unfertilized.egg  fertilized.egg  64cells  512cells  high  oblong
sphere.dome       30p.dome        shield   somites   prim6 prim20
```

Paraclu runs per stage and strand with minimum value 1, maximum length 200 and density rise 2. For each distinct interval we select the maximum same-strand signal summed over stages. We group consecutive same-strand summits less than 50 bp apart and keep the strongest in each group. The candidate set uses observed tracks across stages, so evaluation measures prediction at supplied sites. Chromosome 10 is for validation, chromosomes 8 and 9 for testing and all remaining chromosomes for training.

The CAGE NPZ field `center` is **one-based**. Convert to BED with `start = center - 1` and `end = center`. The mammalian Smart archives use zero-based centers. Both store oriented sequence and signal with 16 extra bases on each side for training jitter. The model uses 2,114 bp of DNA, 1,000 aligned Puffin-D feature positions and 1,000 output positions. Minus-strand windows are reverse-complemented and their profiles reversed. Signal is taken from the supplied BigWigs. Model output fields named `rpm` follow the units of the training signal.

## Quick check on ten real sites

This check uses six training, two validation and two test sites, with both strands in each split. Use it only to verify software. It requires the processed NPZ files and reference. The first feature run downloads Puffin-D. For offline use add `--puffin /path/to/puffin_D.pth` to feature extraction and prediction.

```bash
python CAGE/example.py
python CAGE/features.py --data-dir work/cage_example
python train_cached.py --data-dir work/cage_example --epochs 1 --batch-size 2 --out work/cage_check
python predict.py --model-dir work/cage_check --fasta work/cage_example/query.fa --out work/cage_predictions
```

Check `work/cage_predictions/predictions.tsv` for 12 stage rows and `profile_000000.npz` for the 12 × 1,000 profiles.

## Train on all sites and predict new sites

Use a fresh output directory and a machine with enough RAM to load the split arrays. The example assumes an allocated CUDA device. Use `--device cpu` for CPU execution. Run feature extraction once. Use `--splits val test` to compute only missing splits.

```bash
python CAGE/features.py --device cuda:0 --batch-size 4
python train_cached.py --data-dir data/CAGE/input_data --device cuda:0 --out work/cage_model
python predict.py --model-dir work/cage_model --fasta sites.fa --out work/cage_full_predictions
```

Provide 100 kb forward genomic FASTA windows centered on your sites. Use `--strand -` for minus-strand input or `--bed sites.bed --genome danRer7.fa` in place of `--fasta sites.fa` for mixed strands. Use a matching FASTA assembly for BED input. Training computes normalization on the training split, selects the checkpoint on validation loss and exports the stage labels, normalization and weights together. For another assay or stage order, follow the [custom training tutorial](../docs/workflow.md) with your own matched profiles.
