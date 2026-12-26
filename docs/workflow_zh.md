# 从训练到 motif 发现

在仓库根目录运行。建议新建 Python 3.10 或 3.11 环境。

```bash
python -m pip install -r requirements-workflow.txt
python run_demo.py
```

首次运行自动下载 Puffin-D。离线时加 `--puffin /path/to/puffin_D.pth`。默认使用 CPU。输出在 `work/demo/`，再次运行请用 `--out` 指定新目录。

## 分步操作

```bash
# 1. 用 10 个小鼠位点演示训练，训练、验证、测试分别为 6、2、2 个
python train.py --fasta examples/workflow/sites.fa.gz \
  --signals examples/workflow/signals.npz --epochs 1 --batch-size 2 --out work/model

# 2. 用新模型预测测试位点。使用已发布的模型时，把 --model-dir work/model 换成 --species mouse
python predict.py --model-dir work/model --fasta examples/workflow/query.fa --out work/pred

# 3. 用少量积分点检查归因程序
python attribution.py --model-dir work/model --stage Oocyte \
  --fasta examples/workflow/query.fa --backgrounds 1 --steps 2 --out work/site.npz

# 4. 用另附的 1,024 条小鼠卵母细胞完整归因记录演示 motif 发现
python run_modisco.py --input examples/workflow/mouse_oocyte_eig.npz \
  --max-seqlets 500 --out work/motifs
```

查看 `work/pred/predictions.tsv`、`work/site.npz` 的 `actual` 以及 `work/motifs/de_novo_motifs.tsv`。单轮训练和低采样归因仅用于验证流程。单个位点不足以发现重复出现的 motif。

## 换成自己的数据

- 输入每条 100 kb 的基因组正向 FASTA。负链加 `--strand -`。混合链可用 `--bed sites.bed --genome genome.fa`，BED6 每行一个碱基，第 4 列为唯一 ID。
- [标签示例](../examples/workflow/README.md)中 `ids` 对应 FASTA 标题第一个词或 BED 第 4 列。`split` 必须含 train、val、test。按染色体划分，避免重叠区域进入不同集合。`stages` 可自定义。
- `Y` 为非负数组，维度为位点数 × 阶段数 × 1000。以零基坐标 c 为中心，提取目标链 [c − 500, c + 500) 的 RPM 信号。负链信号要反转到转录方向。
- 正式训练去掉 `--epochs 1 --batch-size 2`。默认最多训练 100 轮，按验证损失选模。此入口使用固定窗口，论文中的平移增强流程保留在 Smart/main.py。保留模型目录中的权重、配置和训练集标准化文件。
- 在同一个模型、同一阶段的多个测试位点上计算 EIG，默认使用 25 个背景和 26 个积分点。用实际阶段名替换 Oocyte。完整归因耗时较长，可加 `--device cuda:0` 使用可用的 GPU。

```bash
python attribution.py --model-dir work/model --stage Oocyte \
  --bed heldout.bed --genome genome.fa --out work/cohort.npz
python run_modisco.py --input work/cohort.npz --out work/cohort_motifs
```

检查 `completeness_delta` 和归因稳定性后再解读结果。TF-MoDISco 读取四通道的 `hypothetical` 和 `one_hot`，输出 TSV、MEME 和 HDF5。
