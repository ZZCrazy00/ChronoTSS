#!/usr/bin/env python3
"""Prepare reference genomes matching the official Smart-seq+5' assemblies, ERCC92, and rRNA BEDs."""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import gzip
import io
import os
import re
import shutil
import subprocess
from pathlib import Path

from species_config import (
    DEFAULT_DATA_ROOT, SPECIES, chromosome_sort_key, get_config, ncbi_base_url,
)


DEFAULT_TOOL_BIN = Path("/usr/local/bin")
# Standard Thermo Fisher ERCC92 FASTA mirror (NIST URL returns an HTML page non-interactively).
ERCC_URL = "https://raw.githubusercontent.com/mschertzer/ercc_analysis/master/ERCC92.fa"


def direct_environment():
    """Copy environment with proxy variables removed for direct downloads."""
    env = os.environ.copy()
    for name in (
        "all_proxy", "http_proxy", "https_proxy",
        "ALL_PROXY", "HTTP_PROXY", "HTTPS_PROXY",
    ):
        env.pop(name, None)
    return env


def run(command, *, env=None, stdout=None):
    """Run an external command with check=True."""
    subprocess.run([str(value) for value in command], check=True, env=env, stdout=stdout)


def download_direct(url: str, destination: Path):
    """Download with curl resume support over a direct connection."""
    if destination.exists() and destination.stat().st_size:
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = Path(str(destination) + ".partial")
    run([
        "curl", "--noproxy", "*", "-L", "--fail", "--retry", "8",
        "--retry-all-errors", "--continue-at", "-", "--output", partial, url,
    ], env=direct_environment())
    partial.replace(destination)


def decompress(compressed: Path, destination: Path, *, force: bool = False):
    """Atomically decompress a gzip file, reusing existing output unless forced."""
    if not force and destination.exists() and destination.stat().st_size:
        return
    temporary = Path(str(destination) + ".partial")
    with gzip.open(compressed, "rb") as source, temporary.open("wb") as output:
        shutil.copyfileobj(source, output, length=16 * 1024 * 1024)
    temporary.replace(destination)


def write_full_sizes(fai: Path, output: Path):
    """Export a two-column chrom.sizes table from a samtools FAI index."""
    temporary = Path(str(output) + ".partial")
    with fai.open() as source, temporary.open("w") as destination:
        for line in source:
            name, length = line.split("\t", 2)[:2]
            destination.write(f"{name}\t{length}\n")
    temporary.replace(output)


def read_fai(fai: Path):
    """Load a FAI index as a {sequence_name: length} dict."""
    result = {}
    with fai.open() as handle:
        for line in handle:
            name, length = line.split("\t", 2)[:2]
            result[name] = int(length)
    return result


def canonical_name(molecule: str):
    """Convert an assembly report molecule name to chr-prefixed format."""
    molecule = molecule.strip()
    if molecule in {"MT", "M", "mitochondrion"}:
        return "chrM"
    if molecule.isdigit() or molecule in {"X", "Y"}:
        return "chr" + molecule
    return None


def aliases_from_report(report: Path, available: dict[str, int]):
    """Map reference sequence names to model chr names using the assembly report."""
    aliases = {}
    with report.open(errors="replace") as handle:
        for line in handle:
            if line.startswith("#") or not line.strip():
                continue
            fields = line.rstrip("\r\n").split("\t")
            if len(fields) < 9 or fields[1] != "assembled-molecule":
                continue
            canonical = canonical_name(fields[2])
            if canonical is None:
                continue
            # Try equivalent report identifiers since official toplevel uses 1/X/Y while GCA uses accessions.
            candidates = [fields[2]]
            if len(fields) > 6 and fields[6] != "na":
                candidates.append(fields[6])
            if len(fields) > 4 and fields[4] != "na":
                candidates.append(fields[4])
            candidates.append(fields[0])
            source = next((name for name in candidates if name in available), None)
            if source is not None:
                aliases[source] = canonical
    return aliases


def assembly_report_name_map(config, report: Path):
    """Map GCA/RefSeq IDs to sequence names used by official GEO tracks."""
    mapping = {}
    with report.open(errors="replace") as handle:
        for line in handle:
            if line.startswith("#") or not line.strip():
                continue
            fields = line.rstrip("\r\n").split("\t")
            if len(fields) < 9:
                continue
            names = [name for name in (fields[0], fields[4], fields[6]) if name != "na"]
            if fields[1] == "assembled-molecule":
                official = fields[2]
            else:
                source = fields[4] if fields[4] != "na" else fields[0]
                official = (
                    re.sub(r"\.\d+$", "", source)
                    if config.strip_unplaced_versions else source
                )
            for name in names:
                mapping[name] = official
                if config.strip_unplaced_versions:
                    mapping[re.sub(r"\.\d+$", "", name)] = official
    return mapping


def fasta_sequence_length(path: Path):
    """Validate a single-record FASTA and return (name, length)."""
    names, length = [], 0
    with path.open() as handle:
        for line in handle:
            if line.startswith(">"):
                names.append(line[1:].split()[0])
            else:
                length += len(line.strip())
    if len(names) != 1:
        raise RuntimeError(f"expected one FASTA record in {path}, found {len(names)}")
    return names[0], length


def write_official_toplevel(config, source_gzip: Path, destination: Path,
                            report: Path, mitochondrial: Path, *, force=False):
    """Rebuild the historical toplevel sequence dictionary matching official GEO BigWigs."""
    if not force and destination.exists() and destination.stat().st_size:
        return
    name_map = assembly_report_name_map(config, report)
    temporary = Path(str(destination) + ".partial")
    seen = set()
    with gzip.open(source_gzip, "rt") as source, temporary.open("w") as output:
        for line in source:
            if line.startswith(">"):
                original = line[1:].split()[0]
                fallback = (
                    re.sub(r"\.\d+$", "", original)
                    if config.strip_unplaced_versions else original
                )
                official = name_map.get(original, fallback)
                if official in seen:
                    raise RuntimeError(f"duplicate official sequence name: {official}")
                seen.add(official)
                output.write(f">{official}\n")
            else:
                output.write(line)
        mt_name, mt_length = fasta_sequence_length(mitochondrial)
        if mt_length != config.mitochondrial_length:
            raise RuntimeError(
                f"{config.key} MT length {mt_length} != {config.mitochondrial_length}"
            )
        if "MT" in seen:
            raise RuntimeError("nuclear FASTA unexpectedly already contains MT")
        output.write(">MT\n")
        with mitochondrial.open() as mt_handle:
            for line in mt_handle:
                if not line.startswith(">"):
                    output.write(line)
    temporary.replace(destination)


def build_aliases(config, data_root: Path, report: Path | None):
    """Map full reference names to canonical model chromosome names."""
    fai = Path(str(config.fasta_path(data_root)) + ".fai")
    available = read_fai(fai)
    if config.key == "mouse":
        aliases = {
            name: name for name in available
            if name in set(config.autosomes) | {"chrX", "chrY", "chrM"}
        }
    else:
        if report is None or not report.exists():
            raise FileNotFoundError(f"missing assembly report: {report}")
        aliases = aliases_from_report(report, available)
    missing = [name for name in config.autosomes if name not in aliases.values()]
    if missing:
        raise RuntimeError("assembly report is missing autosomes: " + ", ".join(missing))
    return dict(sorted(aliases.items(), key=lambda item: chromosome_sort_key(item[1])))


def write_aliases(species_dir: Path, aliases: dict[str, str]):
    """Atomically write chrom_aliases.tsv for track renaming and comparison."""
    output = species_dir / "chrom_aliases.tsv"
    temporary = Path(str(output) + ".partial")
    with temporary.open("w") as handle:
        handle.write("source\tchromosome\n")
        for source, chromosome in aliases.items():
            handle.write(f"{source}\t{chromosome}\n")
    temporary.replace(output)


def write_primary_sizes(config, data_root: Path, aliases: dict[str, str]):
    """Write chr-prefixed primary chromosome sizes."""
    lengths = read_fai(Path(str(config.fasta_path(data_root)) + ".fai"))
    output = config.primary_sizes_path(data_root)
    temporary = Path(str(output) + ".partial")
    with temporary.open("w") as handle:
        for source, chromosome in aliases.items():
            handle.write(f"{chromosome}\t{lengths[source]}\n")
    temporary.replace(output)
    return output


def write_chromosome(fasta: Path, output_dir: Path, source: str, chromosome: str,
                     samtools: Path, force: bool):
    """Extract a single chromosome with samtools, rename header, and gzip."""
    destination = output_dir / f"{chromosome}.fa.gz"
    if not force and destination.exists() and destination.stat().st_size:
        return destination
    temporary = Path(str(destination) + ".partial")
    process = subprocess.Popen(
        [str(samtools), "faidx", str(fasta), source], stdout=subprocess.PIPE,
    )
    assert process.stdout is not None
    with gzip.open(temporary, "wb", compresslevel=6) as output:
        header = process.stdout.readline()
        if not header.startswith(b">"):
            process.kill()
            raise RuntimeError(f"samtools faidx returned no sequence for {source}")
        output.write(f">{chromosome}\n".encode())
        shutil.copyfileobj(process.stdout, output, length=8 * 1024 * 1024)
    if process.wait() != 0:
        raise subprocess.CalledProcessError(process.returncode, process.args)
    temporary.replace(destination)
    return destination


@contextlib.contextmanager
def direct_gzip_text(url: str):
    """Stream a remote gzip text file directly without local proxies."""
    process = subprocess.Popen(
        ["curl", "--noproxy", "*", "-L", "--fail", "--retry", "8", url],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=direct_environment(),
    )
    assert process.stdout is not None and process.stderr is not None
    handle = io.TextIOWrapper(gzip.GzipFile(fileobj=process.stdout), errors="replace")
    try:
        yield handle
    finally:
        handle.close()
        error = process.stderr.read().decode(errors="replace")
        status = process.wait()
        if status:
            raise RuntimeError(f"curl failed for {url}: {error.strip()}")


def assembly_sequence_map(config, report: Path | None, available: set[str]):
    """Map assembly report / RefSeq names to current GenBank FASTA sequence names."""
    mapping = {name: name for name in available}
    if report is None:
        return mapping
    report_map = assembly_report_name_map(config, report)
    for source, target in report_map.items():
        if target in available:
            mapping[source] = target
    return mapping


def write_repeatmasker_rrna(config, output: Path, available: set[str],
                            report: Path | None):
    """Generate an rRNA BED from RepeatMasker records (converting 1-based NCBI rm.out to 0-based)."""
    url = config.repeatmasker_url
    if url is None:
        url = f"{ncbi_base_url(config)}/{config.ncbi_accession}_rm.out.gz"
    sequence_map = assembly_sequence_map(config, report, available)
    intervals = []
    with direct_gzip_text(url) as source:
        for line in source:
            if not line.strip() or line.lstrip().startswith(("SW", "score")):
                continue
            if config.repeatmasker_format == "ucsc_table":
                fields = line.rstrip().split("\t")
                if len(fields) < 13 or fields[11] != "rRNA":
                    continue
                sequence, start, end = fields[5], int(fields[6]), int(fields[7])
            else:
                fields = line.split()
                if len(fields) < 11 or fields[10] != "rRNA":
                    continue
                sequence, start, end = fields[4], int(fields[5]) - 1, int(fields[6])
            sequence = sequence_map.get(sequence, sequence)
            if sequence in available:
                intervals.append((sequence, start, end))
    if not intervals:
        raise RuntimeError(f"RepeatMasker returned no rRNA intervals for {config.key}")
    intervals.sort(key=lambda row: (row[0], row[1], row[2]))
    temporary = Path(str(output) + ".partial")
    with temporary.open("w") as destination:
        for sequence, start, end in intervals:
            destination.write(f"{sequence}\t{start}\t{end}\n")
    temporary.replace(output)


def ensure_link(source: Path, destination: Path):
    """Create a relative symlink if not already pointing to target."""
    target = os.path.relpath(source, destination.parent)
    if destination.is_symlink():
        if os.readlink(destination) == target:
            return
        destination.unlink()
    elif destination.exists():
        return
    destination.symlink_to(target)


def validate(config, data_root: Path):
    """Run lightweight integrity checks on prepared reference files."""
    species_dir = config.species_dir(data_root)
    fasta = config.fasta_path(data_root)
    ercc = config.reference_dir(data_root) / "ERCC92.fa"
    required = (
        fasta, Path(str(fasta) + ".fai"), ercc,
        config.chrom_sizes_path(data_root),
        config.primary_sizes_path(data_root), species_dir / "chrom_aliases.tsv",
        config.chromosomes_dir(data_root),
    )
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("reference is incomplete: " + ", ".join(missing))
    fastas = list(config.chromosomes_dir(data_root).glob("chr*.fa.gz"))
    with config.primary_sizes_path(data_root).open() as handle:
        expected = {line.split()[0] for line in handle if line.strip()}
    present = {path.name[:-6] for path in fastas}
    if present != expected:
        raise RuntimeError(
            "model chromosome FASTAs do not exactly match primary.chrom.sizes: "
            f"missing={sorted(expected - present)}, extra={sorted(present - expected)}"
        )
    print(
        f"{config.key}: reference OK; {len(fastas)} chromosome FASTAs; "
        f"{config.primary_sizes_path(data_root)}"
    )


def arguments():
    """Parse CLI arguments for reference preparation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("species", choices=SPECIES)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--tool-bin", type=Path, default=DEFAULT_TOOL_BIN)
    parser.add_argument("--threads", type=int, default=24)
    parser.add_argument(
        "--chromosome-jobs", type=int, default=4,
        help="number of canonical chromosome FASTAs to compress concurrently",
    )
    parser.add_argument("--download-missing", action="store_true")
    parser.add_argument("--build-star", action="store_true")
    parser.add_argument(
        "--star-temp-root", type=Path,
        help="optional local root for STAR genomeGenerate temporary files",
    )
    parser.add_argument("--force-chromosomes", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    return parser.parse_args()


def main():
    """Prepare reference genomes, per-chromosome FASTAs, and optional STAR index."""
    args = arguments()
    config = get_config(args.species)
    if args.validate_only:
        validate(config, args.data_root)
        return
    species_dir = config.species_dir(args.data_root)
    reference = config.reference_dir(args.data_root)
    reference.mkdir(parents=True, exist_ok=True)
    fasta = config.fasta_path(args.data_root)
    report = None

    if config.ncbi_accession:
        base = ncbi_base_url(config)
        fasta_gz = reference / f"{config.ncbi_accession}.genomic.fna.gz"
        report = reference / f"{config.ncbi_accession}_assembly_report.txt"
        mitochondrial = reference / f"{config.mitochondrial_accession}.fa"
        stamp = reference / "assembly_accession.txt"
        current_accession = stamp.read_text().strip() if stamp.exists() else ""
        expected_stamp = (
            f"{config.ncbi_accession}|official-toplevel-v1|"
            f"{config.mitochondrial_accession}"
        )
        refresh = current_accession != expected_stamp
        downloads = (
            (f"{base}/{config.ncbi_accession}_genomic.fna.gz", fasta_gz),
            (f"{base}/{config.ncbi_accession}_assembly_report.txt", report),
            (
                "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?"
                f"db=nuccore&id={config.mitochondrial_accession}&"
                "rettype=fasta&retmode=text",
                mitochondrial,
            ),
        )
        for url, destination in downloads:
            if not destination.exists():
                if not args.download_missing:
                    raise FileNotFoundError(
                        f"missing {destination}; rerun with --download-missing"
                    )
                download_direct(url, destination)
        if refresh and not args.download_missing:
            raise RuntimeError(
                f"{reference} is not stamped as {config.ncbi_accession}; "
                "rerun with --download-missing to replace the old reference"
            )
        write_official_toplevel(
            config, fasta_gz, fasta, report, mitochondrial, force=refresh,
        )
        stamp.write_text(expected_stamp + "\n")
        ensure_link(fasta_gz, species_dir / f"{config.assembly}.fa.gz")
    else:
        # Do not confuse 22-seq UCSC mm10 with the 66-seq GENCODE M25 primary assembly used by GEO.
        fasta_gz = reference / "GRCm38.primary_assembly.genome.fa.gz"
        stamp = reference / "reference_source.txt"
        expected_source = str(config.reference_url)
        refresh = not stamp.exists() or stamp.read_text().strip() != expected_source
        if not fasta_gz.exists():
            if not args.download_missing:
                raise FileNotFoundError(
                    f"missing {fasta_gz}; rerun with --download-missing"
                )
            download_direct(config.reference_url, fasta_gz)
        if refresh and not args.download_missing:
            raise RuntimeError(
                "mouse reference is not stamped as GENCODE M25; rerun with "
                "--download-missing to replace the old 22-sequence reference"
            )
        decompress(fasta_gz, fasta, force=refresh)
        stamp.write_text(expected_source + "\n")

    env = os.environ.copy()
    env["PATH"] = f"{args.tool_bin}:{env.get('PATH', '')}"
    samtools = args.tool_bin / "samtools"
    fai = Path(str(fasta) + ".fai")
    if refresh:
        fai.unlink(missing_ok=True)
    if refresh or not fai.exists():
        run([samtools, "faidx", fasta], env=env)
    if refresh or not config.chrom_sizes_path(args.data_root).exists():
        write_full_sizes(fai, config.chrom_sizes_path(args.data_root))
    if refresh or not config.rrna_path(args.data_root).exists():
        write_repeatmasker_rrna(
            config, config.rrna_path(args.data_root), set(read_fai(fai)), report,
        )

    aliases = build_aliases(config, args.data_root, report)
    write_aliases(species_dir, aliases)
    write_primary_sizes(config, args.data_root, aliases)
    chromosome_dir = config.chromosomes_dir(args.data_root)
    chromosome_dir.mkdir(parents=True, exist_ok=True)

    def prepare_chromosome(item):
        """Thread-pool worker to extract one chromosome FASTA."""
        source, chromosome = item
        path = write_chromosome(
            fasta, chromosome_dir, source, chromosome, samtools,
            args.force_chromosomes,
        )
        return chromosome, source, path.stat().st_size

    workers = min(max(1, args.chromosome_jobs), len(aliases))
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        for chromosome, source, size in pool.map(
            prepare_chromosome, aliases.items(),
        ):
            print(f"{chromosome}\t{source}\t{size}", flush=True)
    # Remove stale chromosome FASTAs from previous builds to avoid mixing assemblies.
    expected_chromosomes = {f"{chromosome}.fa.gz" for chromosome in aliases.values()}
    for path in chromosome_dir.glob("chr*.fa.gz"):
        if path.name not in expected_chromosomes:
            path.unlink()
            print(f"removed stale chromosome FASTA: {path}", flush=True)

    # Keep ERCC92 unconditionally so standalone STAR index rebuilds include spike-ins.
    ercc = reference / "ERCC92.fa"
    if not ercc.exists():
        if not args.download_missing:
            raise FileNotFoundError(
                f"missing {ercc}; rerun with --download-missing"
            )
        download_direct(ERCC_URL, ercc)

    if args.build_star and not (config.star_index(args.data_root) / "Genome").exists():
        index = config.star_index(args.data_root)
        index.mkdir(parents=True, exist_ok=True)
        log = reference / "star_index.log"
        command = [
            args.tool_bin / "STAR", "--runMode", "genomeGenerate",
            "--runThreadN", args.threads, "--genomeDir", index,
            "--limitGenomeGenerateRAM", config.star_generate_ram,
            # Index the full assembly; indexing only canonical chromosomes alters unique-mapping calls.
            "--genomeFastaFiles", fasta, ercc,
        ]
        if args.star_temp_root:
            args.star_temp_root.mkdir(parents=True, exist_ok=True)
            star_temp = args.star_temp_root / config.key
            if star_temp.exists():
                raise FileExistsError(
                    f"STAR temporary path already exists: {star_temp}; "
                    "remove the failed temporary directory before retrying"
                )
            command.extend(["--outTmpDir", star_temp])
        with log.open("w") as output:
            run(command, env=env, stdout=output)
    validate(config, args.data_root)


if __name__ == "__main__":
    main()
