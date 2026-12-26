# Training datasets

The counts below refer to strand-specific candidate sites after peak processing. Each species uses chromosome 10 for validation, chromosomes 8 and 9 for testing, and the remaining included chromosomes for training. The files themselves are outside Git.

| Species | Assembly | Stages | Train | Validation | Test |
|---|---|---:|---:|---:|---:|
| Mouse | mm10 | 7 | 124,084 | 7,666 | 16,747 |
| Rabbit | OryCun2.0 | 7 | 82,937 | 1,816 | 9,207 |
| Pig | Sscrofa11.1 | 7 | 116,649 | 4,187 | 14,623 |
| Cow | Btau_5.0.1 | 7 | 83,943 | 4,809 | 5,757 |
| Macaque | Mmul_8.0.1 | 6 | 181,489 | 10,577 | 18,349 |
| Zebrafish | danRer7 | 12 | 80,877 | 3,133 | 7,515 |

## Source data

- Mammals, Smart-seq+5′ from [GSE225056](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE225056). See [processing code](../Smart/data) and [assemblies and stages](../Smart/data/species_config.py).
- Zebrafish, CAGE from [Nepal et al.](https://doi.org/10.1101/gr.153692.112). These counts come from a reconstruction using the original study tracks. See [CAGE preparation and training](../CAGE/README.md).

## Train from cached files

Use one directory per species. Each split (`train`, `val`, `test`) needs both `<split>_data_2114bp.npz` and `<split>_puffin_d_features_2114bp.npz`. The former stores X, Y and ordered stage names, the latter the aligned hidden features. Both carry site coordinates, strand and the 16 bp jitter margin. Read stage labels from the data file. CAGE centers are one-based and mammalian centers are zero-based. Do not mix the two coordinate conventions.

Run from the repository root on Linux. Replace the example input directory and supply 100 kb FASTA windows for prediction. The trainer loads all three splits into RAM, recomputes training-set normalization and exports the best validation checkpoint with its stage metadata.

```bash
python train_cached.py --data-dir data/Smart/mouse/input_data --out work/retrained_mouse
python predict.py --model-dir work/retrained_mouse --fasta sites.fa --out work/new_predictions
```

For the small bundled example or new experimental profiles without caches, follow the [custom workflow](workflow.md).
