#!/usr/bin/env python3
"""Shared static configuration for the five Smart-seq+5' mammalian species."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_ROOT = PROJECT_ROOT / "data/Smart"


@dataclass(frozen=True)
class SpeciesConfig:
    """Static per-species configuration from raw data to model inputs."""

    key: str
    scientific_name: str
    title_prefix: str
    assembly: str
    # Exact GenBank (GCA) assembly and historical toplevel sequence names used by GEO tracks.
    ncbi_accession: str | None
    autosome_count: int
    stages: tuple[str, ...]
    chromosomes_dirname: str
    # Map GEO sample title labels (e.g. culture days) to canonical paper stage names.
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
    # Official OryCun2.0 toplevel FASTA predates NCBI's '.1' WGS scaffold suffixes.
    strip_unplaced_versions: bool = False
    star_generate_ram: int = 31_000_000_000
    val_chroms: tuple[str, ...] = ("chr10",)
    test_chroms: tuple[str, ...] = ("chr8", "chr9")

    @property
    def autosomes(self) -> tuple[str, ...]:
        """Return canonical autosome names used for peak calling."""
        return tuple(f"chr{i}" for i in range(1, self.autosome_count + 1))

    def species_dir(self, data_root: Path = DEFAULT_DATA_ROOT) -> Path:
        """Return species data root directory."""
        return Path(data_root) / self.key

    def reference_dir(self, data_root: Path = DEFAULT_DATA_ROOT) -> Path:
        """Return species reference genome directory."""
        return self.species_dir(data_root) / self.reference_subdir

    def fasta_path(self, data_root: Path = DEFAULT_DATA_ROOT) -> Path:
        """Return full reference FASTA used for alignment."""
        return self.reference_dir(data_root) / f"{self.assembly}.fa"

    def gff_path(self, data_root: Path = DEFAULT_DATA_ROOT) -> Path:
        """Return conventional annotation path (unused by the main BigWig pipeline)."""
        if self.annotation_name:
            return self.reference_dir(data_root) / self.annotation_name
        return self.reference_dir(data_root) / f"{self.assembly}.gff"

    def chrom_sizes_path(self, data_root: Path = DEFAULT_DATA_ROOT) -> Path:
        """Return full reference chromosome sizes table."""
        return self.reference_dir(data_root) / f"{self.assembly}.chrom.sizes"

    def primary_sizes_path(self, data_root: Path = DEFAULT_DATA_ROOT) -> Path:
        """Return primary chromosome sizes table with 'chr*' names."""
        return self.reference_dir(data_root) / f"{self.assembly}.primary.chrom.sizes"

    def rrna_path(self, data_root: Path = DEFAULT_DATA_ROOT) -> Path:
        """Return rRNA BED derived from RepeatMasker."""
        name = self.rrna_name or f"{self.assembly}.repeatmasker_rRNA.bed"
        return self.reference_dir(data_root) / name

    def star_index(self, data_root: Path = DEFAULT_DATA_ROOT) -> Path:
        """Return STAR index directory (genome + ERCC92)."""
        return self.reference_dir(data_root) / "star_index"

    def chromosomes_dir(self, data_root: Path = DEFAULT_DATA_ROOT) -> Path:
        """Return directory of per-chromosome canonical FASTA files."""
        return self.species_dir(data_root) / self.chromosomes_dirname

    def runs_path(self, data_root: Path = DEFAULT_DATA_ROOT) -> Path:
        """Return GEO/ENA sample and FASTQ manifest path."""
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
        # Parse Day2/Day3 only from raw GEO titles; use paper stage names downstream.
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
        # Map GEO 8-cell/16-cell labels to paper names 5-8cells/~16cells.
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
        # ~284k contigs; STAR SA index generation requires ~207 GB RAM.
        star_generate_ram=240_000_000_000,
    ),
}


def get_config(species: str) -> SpeciesConfig:
    """Look up SpeciesConfig by short name."""
    try:
        return SPECIES[species]
    except KeyError as exc:
        raise ValueError(
            f"unknown species {species!r}; choose from {', '.join(SPECIES)}"
        ) from exc


def chromosome_sort_key(name: str):
    """Sort key ordering chr1..chrN, chrX, chrY, chrM."""
    value = name.removeprefix("chr")
    if value.isdigit():
        return 0, int(value)
    return 1, {"X": 0, "Y": 1, "M": 2, "MT": 2}.get(value, 99), value


def parse_stage(config: SpeciesConfig, sample_title: str) -> str | None:
    """Parse a GEO sample title into its canonical paper stage name."""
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
    """Convert a paper stage name back to the official GEO filename label."""
    for geo_name, paper_name in config.stage_aliases:
        if paper_name == stage:
            return geo_name
    return stage


def ncbi_base_url(config: SpeciesConfig) -> str:
    """Build the NCBI assembly FTP URL from a GCA accession."""
    if not config.ncbi_accession:
        raise ValueError(f"{config.key} does not use an NCBI assembly download")
    prefix, remainder = config.ncbi_accession.split("_", 1)
    digits = remainder.split(".", 1)[0]
    groups = "/".join(digits[index:index + 3] for index in range(0, 9, 3))
    return (
        f"https://ftp.ncbi.nlm.nih.gov/genomes/all/{prefix}/{groups}/"
        f"{config.ncbi_accession}"
    )
