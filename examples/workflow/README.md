# Mouse example files

Run `python run_demo.py` from the repository root. See the [tutorial](../../docs/workflow.md) or [中文教程](../../docs/workflow_zh.md).

| File | Contents |
|---|---|
| sites.fa.gz | 10 forward-strand, 100 kb mouse mm10 windows |
| signals.npz | Matching stage profiles from [GSE225056](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE225056), centered on candidate TSSs |
| query.fa | The second held-out site, chr8 at zero-based coordinate 3,140,463 |
| mouse_oocyte.bed | BED6 coordinates for the 1,024-site motif example in archive order |
| mouse_oocyte_eig.npz | Central 1,000 bp one-hot DNA and hypothetical EIG scores from the published mouse model, Oocyte stage |

The small training example takes the first six training sites (chr1), two validation sites (chr10) and two test sites (chr8) in the study arrays. It uses the central 1,000 positions without jitter. Inspect the training format with

```python
import numpy as np
with np.load("examples/workflow/signals.npz") as z:
    for key in z.files:
        print(key, z[key].dtype, z[key].shape)
    print(z["ids"], z["split"], z["stages"])
```

The motif example takes the first 1,024 test rows, including the query site, from the archived mouse Oocyte analysis. Each row used 25 dinucleotide shuffles and 26 Gauss–Legendre points. The demo limits TF-MoDISco to 500 seqlets per sign. Neither the tiny training run nor the subset motif counts estimate study-wide performance.

To recompute the motif input from the published checkpoint, provide the matching mm10 genome with chr-prefixed names. This is computationally intensive. The row seed option reproduces the archive's mouse Oocyte seed convention with the original BED order. Numerical results can vary across systems.

```bash
python attribution.py --species mouse --stage Oocyte --row-seed \
  --bed examples/workflow/mouse_oocyte.bed --genome mm10.fa --out work/recomputed.npz
python run_modisco.py --input work/recomputed.npz --max-seqlets 500 --out work/recomputed_motifs
```
