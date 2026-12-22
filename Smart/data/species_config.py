#!/usr/bin/env python3
"""五个 Smart-seq+5′ 物种共享的集中配置。

物种之间真正不同的内容（assembly、阶段名称、染色体数、下载地址等）全部放在
这里。其余处理脚本只读取 :class:`SpeciesConfig`，从而共用同一套算法。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_ROOT = PROJECT_ROOT / "data/Smart"


@dataclass(frozen=True)
class SpeciesConfig:
    """单个物种从原始数据到模型输入所需的全部静态配置。"""

    key: str
    scientific_name: str
    title_prefix: str
    assembly: str
    # GEO 轨道使用这里指定的精确 GenBank（GCA）assembly，并采用历史 toplevel
    # 序列字典：组装染色体命名为 1/X/Y，MT 由单独的 accession 补入；未定位
    # contig 保留 GenBank accession（OryCun2.0 的历史名称需要去掉版本后缀）。
    ncbi_accession: str | None
    autosome_count: int
    stages: tuple[str, ...]
    chromosomes_dirname: str
    # GEO 样本标题有时使用培养日，而论文使用对应的细胞数阶段。显式记录映射后，
    # 原始文件仍可追溯，输出目录和模型通道则统一采用论文中的名称。
    stage_aliases: tuple[tuple[str, str], ...] = ()
    reference_subdir: str = "reference"
    annotation_name: str | None = None
    rrna_name: str | None = None
    runs_name: str = "runs.tsv"
    reference_url: str | None = None
    repeatmasker_url: str | None = None
    repeatmasker_format: str = "ncbi_out"
    mitochondrial_accession: str | None = None
    mitochondrial_length: int | None = None
    # 官方 OryCun2.0 toplevel FASTA 早于 NCBI 给 WGS scaffold 添加 ``.1``。
    # 序列内容虽相同，但 STAR 与 BigWig 字典必须严格使用不带版本号的历史名称。
    strip_unplaced_versions: bool = False
    star_generate_ram: int = 31_000_000_000
    val_chroms: tuple[str, ...] = ("chr10",)
    test_chroms: tuple[str, ...] = ("chr8", "chr9")

    @property
    def autosomes(self) -> tuple[str, ...]:
        """返回模型调峰使用的 canonical 常染色体名称。"""
        return tuple(f"chr{i}" for i in range(1, self.autosome_count + 1))

    def species_dir(self, data_root: Path = DEFAULT_DATA_ROOT) -> Path:
        """返回物种数据根目录。"""
        return Path(data_root) / self.key

    def reference_dir(self, data_root: Path = DEFAULT_DATA_ROOT) -> Path:
        """返回该物种参考基因组目录。"""
        return self.species_dir(data_root) / self.reference_subdir

    def fasta_path(self, data_root: Path = DEFAULT_DATA_ROOT) -> Path:
        """返回比对所用完整参考 FASTA。"""
        return self.reference_dir(data_root) / f"{self.assembly}.fa"

    def gff_path(self, data_root: Path = DEFAULT_DATA_ROOT) -> Path:
        """返回注释文件的约定路径（当前 BW 主流程不直接使用）。"""
        if self.annotation_name:
            return self.reference_dir(data_root) / self.annotation_name
        return self.reference_dir(data_root) / f"{self.assembly}.gff"

    def chrom_sizes_path(self, data_root: Path = DEFAULT_DATA_ROOT) -> Path:
        """返回完整参考序列字典及长度表。"""
        return self.reference_dir(data_root) / f"{self.assembly}.chrom.sizes"

    def primary_sizes_path(self, data_root: Path = DEFAULT_DATA_ROOT) -> Path:
        """返回转换为 ``chr*`` 名称的主染色体长度表。"""
        return self.reference_dir(data_root) / f"{self.assembly}.primary.chrom.sizes"

    def rrna_path(self, data_root: Path = DEFAULT_DATA_ROOT) -> Path:
        """返回由 RepeatMasker 记录生成的 rRNA 区域 BED。"""
        name = self.rrna_name or f"{self.assembly}.repeatmasker_rRNA.bed"
        return self.reference_dir(data_root) / name

    def star_index(self, data_root: Path = DEFAULT_DATA_ROOT) -> Path:
        """返回完整 genome + ERCC92 的 STAR 索引目录。"""
        return self.reference_dir(data_root) / "star_index"

    def chromosomes_dir(self, data_root: Path = DEFAULT_DATA_ROOT) -> Path:
        """返回模型读取的逐条 canonical chromosome FASTA 目录。"""
        return self.species_dir(data_root) / self.chromosomes_dirname

    def runs_path(self, data_root: Path = DEFAULT_DATA_ROOT) -> Path:
        """返回 GEO/ENA 样本与 FASTQ 清单。"""
        return self.species_dir(data_root) / "raw_fastq" / self.runs_name


SPECIES = {
    "mouse": SpeciesConfig(
        key="mouse", scientific_name="Mus musculus", title_prefix="Mouse",
        assembly="mm10", ncbi_accession=None, autosome_count=19,
        stages=("Oocyte", "Zygote", "Early-2-cell", "Late-2-cell",
                "4-cell", "8-cell", "16-cell"),
        chromosomes_dirname="mm10_chromosomes",
        reference_subdir="raw_fastq/reference",
        annotation_name="gencode.vM25.annotation.gtf",
        rrna_name="mm10.repeatmasker_rRNA.bed",
        runs_name="mouse_embryo_7stages_runinfo.tsv",
        reference_url=(
            "https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_mouse/"
            "release_M25/GRCm38.primary_assembly.genome.fa.gz"
        ),
        repeatmasker_url=(
            "https://hgdownload.soe.ucsc.edu/goldenPath/mm10/database/rmsk.txt.gz"
        ),
        repeatmasker_format="ucsc_table",
    ),
    "pig": SpeciesConfig(
        key="pig", scientific_name="Sus scrofa", title_prefix="Pig",
        assembly="Sscrofa11.1",
        ncbi_accession="GCA_000003025.6_Sscrofa11.1",
        autosome_count=18,
        stages=(
            "Oocyte", "Zygote", "2-cell", "4-cell",
            "5-8cells", "~16cells", "Morula",
        ),
        chromosomes_dirname="Sscrofa11.1_chromosomes",
        # Day2/Day3 只允许作为 GEO 原始标题的解析入口；从这里开始的
        # BigWig、NPZ、模型输出和结果一律使用论文阶段名。
        stage_aliases=(("Day2", "5-8cells"), ("Day3", "~16cells")),
        repeatmasker_url=(
            "https://ftp.ncbi.nlm.nih.gov/genomes/all/GCF/000/003/025/"
            "GCF_000003025.6_Sscrofa11.1/"
            "GCF_000003025.6_Sscrofa11.1_rm.out.gz"
        ),
        mitochondrial_accession="NC_000845.1", mitochondrial_length=16613,
    ),
    "cow": SpeciesConfig(
        key="cow", scientific_name="Bos taurus", title_prefix="Cow",
        assembly="Btau_5.0.1",
        ncbi_accession="GCA_000003205.6_Btau_5.0.1",
        autosome_count=29,
        stages=(
            "Oocyte", "Zygote", "2-cell", "4-cell",
            "5-8cells", "~16cells", "Morula",
        ),
        chromosomes_dirname="Btau_5.0.1_chromosomes",
        # GEO 标题/文件名使用 8-cell、16-cell；论文将同一通道写作
        # 5-8cells、~16cells。该映射不改变通道中的数值。
        stage_aliases=(("8-cell", "5-8cells"), ("16-cell", "~16cells")),
        repeatmasker_url=(
            "https://ftp.ncbi.nlm.nih.gov/genomes/all/GCF/000/003/205/"
            "GCF_000003205.7_Btau_5.0.1/"
            "GCF_000003205.7_Btau_5.0.1_rm.out.gz"
        ),
        mitochondrial_accession="NC_006853.1", mitochondrial_length=16338,
    ),
    "rabbit": SpeciesConfig(
        key="rabbit", scientific_name="Oryctolagus cuniculus", title_prefix="Rabbit",
        assembly="OryCun2.0",
        ncbi_accession="GCA_000003625.1_OryCun2.0",
        autosome_count=21,
        stages=("Oocyte", "Zygote", "2-cell", "4-cell", "8-cell", "16-cell", "Morula"),
        chromosomes_dirname="OryCun2.0_chromosomes",
        repeatmasker_url=(
            "https://ftp.ncbi.nlm.nih.gov/genomes/all/GCF/000/003/625/"
            "GCF_000003625.3_OryCun2.0/"
            "GCF_000003625.3_OryCun2.0_rm.out.gz"
        ),
        mitochondrial_accession="NC_001913.1", mitochondrial_length=17245,
        strip_unplaced_versions=True,
    ),
    "macaque": SpeciesConfig(
        key="macaque", scientific_name="Macaca mulatta", title_prefix="Rhesus",
        assembly="Mmul_8.0.1",
        ncbi_accession="GCA_000772875.3_Mmul_8.0.1",
        autosome_count=20,
        stages=("Oocyte", "Zygote", "2-cell", "4-cell", "8-cell", "16-cell"),
        chromosomes_dirname="Mmul_8.0.1_chromosomes",
        repeatmasker_url=(
            "https://ftp.ncbi.nlm.nih.gov/genomes/all/GCF/000/772/875/"
            "GCF_000772875.2_Mmul_8.0.1/"
            "GCF_000772875.2_Mmul_8.0.1_rm.out.gz"
        ),
        mitochondrial_accession="NC_005943.1", mitochondrial_length=16564,
        # 该完整 assembly 约含 28.4 万条 contig，生成 SA 索引约需 207 GB 内存。
        star_generate_ram=240_000_000_000,
    ),
}


def get_config(species: str) -> SpeciesConfig:
    """按短名称取得物种配置，并为未知名称给出明确错误。"""
    try:
        return SPECIES[species]
    except KeyError as exc:
        raise ValueError(
            f"unknown species {species!r}; choose from {', '.join(SPECIES)}"
        ) from exc


def chromosome_sort_key(name: str):
    """为 chr1…chrN、chrX、chrY、chrM 提供符合生物学习惯的排序键。"""
    value = name.removeprefix("chr")
    if value.isdigit():
        return 0, int(value)
    return 1, {"X": 0, "Y": 1, "M": 2, "MT": 2}.get(value, 99), value


def parse_stage(config: SpeciesConfig, sample_title: str) -> str | None:
    """从 GEO 样本标题解析阶段，并返回与论文统一的阶段名称。"""
    prefix = f"{config.title_prefix}_"
    if not sample_title.startswith(prefix):
        return None
    suffix = sample_title[len(prefix):]
    title_to_stage = {
        **{stage: stage for stage in config.stages},
        **dict(config.stage_aliases),
    }
    for title_stage in sorted(title_to_stage, key=len, reverse=True):
        if suffix == title_stage or suffix.startswith(title_stage + "_"):
            return title_to_stage[title_stage]
    return None


def geo_stage(config: SpeciesConfig, stage: str) -> str:
    """将论文阶段名反向转换为官方 GEO 文件名中的写法。"""
    for geo_name, paper_name in config.stage_aliases:
        if paper_name == stage:
            return geo_name
    return stage


def ncbi_base_url(config: SpeciesConfig) -> str:
    """由 GCA accession 构造 NCBI assembly FTP 目录。"""
    if not config.ncbi_accession:
        raise ValueError(f"{config.key} does not use an NCBI assembly download")
    prefix, remainder = config.ncbi_accession.split("_", 1)
    digits = remainder.split(".", 1)[0]
    groups = "/".join(digits[index:index + 3] for index in range(0, 9, 3))
    return (
        f"https://ftp.ncbi.nlm.nih.gov/genomes/all/{prefix}/{groups}/"
        f"{config.ncbi_accession}"
    )
