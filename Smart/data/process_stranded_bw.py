#!/usr/bin/env python3
"""Generate stranded Smart-seq+5' RPM BigWigs without subsampling, sharing per-library Read2 denominators."""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

from species_config import DEFAULT_DATA_ROOT, SPECIES, get_config, parse_stage


DEFAULT_TOOL_BIN = Path("/usr/local/bin")
DEFAULT_JAVA_HOME = Path(os.environ.get("JAVA_HOME", "/usr/lib/jvm/default-java"))
ADAPTOR_ROOT = "AAGCAGTGGTATCAACGCAGAGTAC"
ADAPTOR_FIVE = "AAGCAGTGGTATCAACGCAGAGTACATGGG"
ADAPTOR_THREE = "AAGCAGTGGTATCAACGCAGAGTACTTTTT"


def run(command, *, log=None, stdout=None, cwd=None, env=None):
    """Run an external command, optionally appending output to a sample log."""
    command = [str(value) for value in command]
    if log is None:
        subprocess.run(command, check=True, stdout=stdout, cwd=cwd, env=env)
        return
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a") as handle:
        subprocess.run(
            command, check=True, stdout=stdout or handle, stderr=handle,
            cwd=cwd, env=env,
        )


def valid_bam(path: Path, env):
    """Verify a BAM exists and is intact via samtools quickcheck."""
    if not path.exists() or path.stat().st_size == 0:
        return False
    return subprocess.run(
        ["samtools", "quickcheck", str(path)], env=env,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    ).returncode == 0


def bam_record_count(path: Path, env):
    """Read alignment count quickly from the BAM index."""
    output = subprocess.check_output(
        ["samtools", "idxstats", str(path)], env=env, text=True,
    )
    return sum(
        int(fields[2]) + int(fields[3])
        for line in output.splitlines()
        if len(fields := line.split("\t")) >= 4
    )


def load_aliases(path: Path):
    """Read reference-to-canonical chromosome alias mapping."""
    if not path.exists():
        raise FileNotFoundError(
            f"missing {path}; run Smart/data/prepare_genome.py first"
        )
    aliases = {}
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            source = row.get("source") or row.get("refseq")
            chromosome = row.get("chromosome")
            if source and chromosome:
                aliases[source] = chromosome
    if not aliases:
        raise RuntimeError(f"no chromosome aliases in {path}")
    return aliases


def load_samples(config, runs_path: Path):
    """Load sample manifest, resolve paper stages, and verify all stages are covered."""
    with runs_path.open(newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    selected, skipped = [], []
    for row in rows:
        stage = parse_stage(config, row["sample_title"])
        if stage is None:
            skipped.append(row["sample_title"])
            continue
        row["stage"] = stage
        selected.append(row)
    counts = Counter(row["stage"] for row in selected)
    missing = [stage for stage in config.stages if counts[stage] == 0]
    if missing:
        raise RuntimeError("no samples for stages: " + ", ".join(missing))
    return selected, skipped, counts


def decompress_fastq(source: Path, output: Path):
    """Decompress and validate 4-line FASTQ structure while preserving all records."""
    decoder = subprocess.Popen(
        ["gzip", "-dc", str(source)], stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert decoder.stdout is not None and decoder.stderr is not None
    program = (
        '{print} '
        'END {if (NR % 4 != 0) {'
        'print "invalid FASTQ line count" > "/dev/stderr"; exit 2} '
        'print int(NR / 4) > "/dev/stderr"}'
    )
    with output.open("wb") as handle:
        selector = subprocess.run(
            ["mawk", program],
            stdin=decoder.stdout, stdout=handle, stderr=subprocess.PIPE,
        )
    decoder.stdout.close()
    decoder_error = decoder.stderr.read().decode(errors="replace")
    decoder_status = decoder.wait()
    selector_error = selector.stderr.decode(errors="replace").strip()
    if decoder_status:
        raise RuntimeError(f"gzip failed for {source}: {decoder_error.strip()}")
    if selector.returncode:
        raise RuntimeError(f"mawk failed for {source}: {selector_error}")
    try:
        return int(selector_error.splitlines()[-1])
    except (IndexError, ValueError) as exc:
        raise RuntimeError(f"mawk returned no FASTQ count for {source}") from exc


def decompress_compatible_pairs(read1: Path, read2: Path, output1: Path,
                                output2: Path):
    """Decompress paired FASTQs in parallel and verify equal record counts."""
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(decompress_fastq, read1, output1)
        second = pool.submit(decompress_fastq, read2, output2)
        total1, total2 = first.result(), second.result()
    if total1 != total2:
        raise RuntimeError(
            f"paired FASTQ files have different record counts: {total1} != {total2}"
        )
    if total1 == 0:
        raise RuntimeError(f"no reads selected from {read1}")
    return total1


def latest_trimmomatic_input_pairs(log: Path):
    """Parse the latest successful Trimmomatic input read-pair count from the log."""
    matches = re.findall(
        r"Input Read Pairs:\s*(\d+)", log.read_text(errors="replace")
    )
    if not matches:
        raise RuntimeError(f"cannot determine input read-pair count from {log}")
    return int(matches[-1])


def classify_five_prime(read1: Path, read2: Path, temporary: Path, args, env, log: Path):
    """Split paired FASTQs on record boundaries and run the official tag classifier in parallel."""
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        counts = list(pool.map(
            lambda path: int(subprocess.check_output(
                ["wc", "-l", str(path)], text=True,
            ).split()[0]),
            (read1, read2),
        ))
    if counts[0] != counts[1] or counts[0] % 4:
        raise RuntimeError(
            f"classifier input is not a complete paired FASTQ: {counts}"
        )
    records = counts[0] // 4
    if records == 0:
        raise RuntimeError("classifier input contains no read pairs")
    workers = min(max(1, args.threads - 1), records)
    lines_per_chunk = ((records + workers - 1) // workers) * 4
    mate_chunks = []
    for mate, source in ((1, read1), (2, read2)):
        prefix = temporary / f"classifier.mate{mate}."
        run([
            "split", "-l", lines_per_chunk, "-d", "-a", "4",
            "--additional-suffix=.fastq", source, prefix,
        ], env=env)
        mate_chunks.append(sorted(temporary.glob(f"classifier.mate{mate}.*.fastq")))
    if len(mate_chunks[0]) != len(mate_chunks[1]):
        raise RuntimeError("paired FASTQ split produced different chunk counts")

    classifier = args.smartseq5 / "processTailedRNAseq.py"

    def classify_chunk(index):
        """Run the official tag classifier on one numbered paired FASTQ chunk."""
        root = temporary / f"classified.{index:04d}"
        command = [
            sys.executable, classifier, mate_chunks[0][index], mate_chunks[1][index],
            ADAPTOR_ROOT, ADAPTOR_FIVE, ADAPTOR_THREE,
            Path(str(root) + ".five"), Path(str(root) + ".three"),
            Path(str(root) + ".else"),
        ]
        with log.open("a") as handle:
            subprocess.run(
                [str(value) for value in command], check=True,
                stdout=handle, stderr=handle, env=env,
            )
        return root

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        roots = list(pool.map(classify_chunk, range(len(mate_chunks[0]))))

    outputs = (temporary / "five_1.fastq", temporary / "five_2.fastq")
    for mate, output in enumerate(outputs, start=1):
        with output.open("wb") as destination:
            for root in roots:
                source = Path(f"{root}.five_{mate}.fastq")
                with source.open("rb") as handle:
                    shutil.copyfileobj(handle, destination, 16 * 1024 * 1024)
    for path in temporary.glob("classifier.*.fastq"):
        path.unlink()
    for path in temporary.glob("classified.*.fastq"):
        path.unlink()
    return outputs


def unique_no_rrna_read2(star_bam: Path, output: Path, rrna_bed: Path,
                         temporary: Path, threads: int, env):
    """Apply flag, unique Read2, and Read2-only rRNA filtering in official order."""
    unique_read2 = temporary / "primary.unique.read2.bam"
    view = subprocess.Popen([
        "samtools", "view", "-@", str(max(1, threads - 1)), "-bh",
        "-F", "268", "-q", "255", "-f", "128", str(star_bam),
    ], stdout=subprocess.PIPE, env=env)
    assert view.stdout is not None
    try:
        subprocess.run([
            "samtools", "sort", "-@", str(max(1, threads - 1)),
            "-o", str(unique_read2), "-",
        ], check=True, stdin=view.stdout, env=env)
    finally:
        view.stdout.close()
    if view.wait() != 0:
        raise subprocess.CalledProcessError(view.returncode, view.args)
    run(["samtools", "index", "-@", threads, unique_read2], env=env)

    no_rrna = temporary / "both.primary.unique.no_rrna.bam"
    if rrna_bed.exists() and rrna_bed.stat().st_size:
        names = temporary / "rrna_read_names.txt"
        with names.open("w") as handle:
            overlap = subprocess.Popen(
                ["samtools", "view", "-L", str(rrna_bed), str(unique_read2)],
                stdout=subprocess.PIPE, text=True, env=env,
            )
            assert overlap.stdout is not None
            for line in overlap.stdout:
                handle.write(line.split("\t", 1)[0] + "\n")
            if overlap.wait() != 0:
                raise subprocess.CalledProcessError(overlap.returncode, overlap.args)
        if names.stat().st_size:
            run([
                "samtools", "view", "-@", max(1, threads - 1), "-bh",
                "-N", names, "-U", no_rrna, "-o", os.devnull, unique_read2,
            ], env=env)
        else:
            shutil.copyfile(unique_read2, no_rrna)
    else:
        shutil.copyfile(unique_read2, no_rrna)
    no_rrna.replace(output)


def process_sample(sample, args, env):
    """Run two-round trimming, tag classification, STAR alignment, and BAM filtering for one sample."""
    run_id, stage = sample["run_accession"], sample["stage"]
    bam_dir, logs = args.output_dir / "bam", args.output_dir / "logs"
    final_bam = bam_dir / f"{run_id}.FivePrime.Primary.Unique.Read2.bam"
    if not args.force_samples and valid_bam(final_bam, env):
        count = bam_record_count(final_bam, env)
        trim_log = logs / f"{run_id}.trim.log"
        input_pairs = latest_trimmomatic_input_pairs(trim_log)
        print(f"SKIP {run_id} ({stage}): {count} reads", flush=True)
        return stage, run_id, final_bam, input_pairs, count

    read1 = args.fastq_dir / f"{run_id}_1.fastq.gz"
    read2 = args.fastq_dir / f"{run_id}_2.fastq.gz"
    if not read1.exists() or not read2.exists():
        raise FileNotFoundError(f"missing FASTQ pair: {run_id}")
    print(f"START {run_id} ({stage})", flush=True)
    temporary_parent = args.temp_root or args.output_dir
    temporary_parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f"tmp.{run_id}.", dir=temporary_parent) as name:
        temporary = Path(name)
        classify_log = logs / f"{run_id}.classify.log"
        # Read full gzip directly in Trimmomatic without subsampling.
        trim_input1, trim_input2 = read1, read2
        total = None
        with classify_log.open("a") as handle:
            handle.write("read subsampling disabled; retaining all input pairs\n")
        trim_log = logs / f"{run_id}.trim.log"
        trim_command = [
            "trimmomatic", f"-Xmx{args.heap}", "PE", trim_input1, trim_input2,
            "-baseout", temporary / "clean.fastq", "-threads", args.threads,
            f"ILLUMINACLIP:{args.smartseq5 / 'adaptors/NexteraPE-PE.fa'}:2:30:10:1:true",
            f"ILLUMINACLIP:{args.smartseq5 / 'adaptors/SS2_adaptors_RCs.fa'}:2:30:10:1:true",
            "MINLEN:30",
        ]
        try:
            run(trim_command, log=trim_log, env=env)
        except subprocess.CalledProcessError:
            # Fallback: Trimmomatic occasionally loses gzip record boundaries in parallel; retry on uncompressed FASTQ.
            with trim_log.open("a") as handle:
                handle.write(
                    "gzip parser failed; validating and retrying all read pairs "
                    "from uncompressed FASTQ\n"
                )
            for path in temporary.glob("clean_*.fastq"):
                path.unlink(missing_ok=True)
            fallback1 = temporary / "full_depth_1.fastq"
            fallback2 = temporary / "full_depth_2.fastq"
            decompress_compatible_pairs(
                read1, read2, fallback1, fallback2,
            )
            trim_command[3:5] = [fallback1, fallback2]
            run(trim_command, log=trim_log, env=env)
            fallback1.unlink(missing_ok=True)
            fallback2.unlink(missing_ok=True)
        if total is None:
            total = latest_trimmomatic_input_pairs(trim_log)
            with classify_log.open("a") as handle:
                handle.write(f"input read pairs: {total}\n")
        five1, five2 = classify_five_prime(
            temporary / "clean_1P.fastq", temporary / "clean_2P.fastq",
            temporary, args, env, classify_log,
        )
        # Remove first-round Trimmomatic outputs after tag classification to reduce peak disk usage.
        for path in temporary.glob("clean_*.fastq"):
            path.unlink(missing_ok=True)
        run([
            "trimmomatic", f"-Xmx{args.heap}", "PE", five1, five2,
            "-baseout", temporary / "five_clean.fastq.gz", "-threads", args.threads,
            "TRAILING:10", "MINLEN:30",
        ], log=logs / f"{run_id}.five_trim.log", env=env)
        five1.unlink(missing_ok=True)
        five2.unlink(missing_ok=True)
        for path in temporary.glob("five_clean_[12]U.fastq.gz"):
            path.unlink(missing_ok=True)
        run([
            "STAR", "--runMode", "alignReads", "--runThreadN", args.threads,
            "--genomeDir", args.star_index,
            "--readFilesIn", temporary / "five_clean_1P.fastq.gz",
            temporary / "five_clean_2P.fastq.gz", "--readFilesCommand", "zcat",
            "--outFilterType", "BySJout", "--outFilterMultimapNmax", "100",
            "--alignSJoverhangMin", "8", "--alignSJDBoverhangMin", "1",
            "--outFilterMismatchNmax", "999", "--alignIntronMin", "20",
            "--alignIntronMax", "1000000", "--alignMatesGapMax", "1000000",
            "--outMultimapperOrder", "Random", "--outSAMprimaryFlag", "AllBestScore",
            "--outSAMstrandField", "intronMotif", "--runRNGseed", "23",
            "--genomeLoad", args.genome_load,
            "--twopassMode", "Basic", "--outSAMtype", "BAM", "Unsorted",
            "--outFileNamePrefix", temporary / "star.",
        ], log=logs / f"{run_id}.star.log", env=env)
        filtered = temporary / "read2.primary.unique.no_rrna.bam"
        unique_no_rrna_read2(
            temporary / "star.Aligned.out.bam", filtered, args.rrna_bed,
            temporary, args.threads, env,
        )
        if not valid_bam(filtered, env):
            raise RuntimeError(f"invalid final BAM for {run_id}")
        destination_partial = Path(str(final_bam) + ".partial")
        shutil.copyfile(filtered, destination_partial)
        if not valid_bam(destination_partial, env):
            destination_partial.unlink(missing_ok=True)
            raise RuntimeError(f"invalid copied BAM for {run_id}")
        os.replace(destination_partial, final_bam)
        run(["samtools", "index", "-@", args.threads, final_bam], env=env)

    count = bam_record_count(final_bam, env)
    print(f"DONE {run_id} ({stage}): {count} reads", flush=True)
    return stage, run_id, final_bam, total, count


def rewrite_bedgraph(source: Path, destination: Path, aliases: dict[str, str]):
    """Filter to primary chromosomes and rename to canonical chr names."""
    with source.open() as input_handle, destination.open("w") as output:
        for line in input_handle:
            name, rest = line.split("\t", 1)
            chromosome = aliases.get(name)
            if chromosome is not None:
                output.write(chromosome + "\t" + rest)


def sum_bedgraphs(inputs, output: Path, chrom_sizes: Path, env):
    """Sum sorted per-sample bedGraphs for one stage."""
    # Some bedtools versions exit 1 for single-input unionbedg -empty; single sample needs no union.
    if len(inputs) == 1:
        shutil.copyfile(inputs[0], output)
        return
    process = subprocess.Popen(
        [
            "bedtools", "unionbedg", "-empty", "-filler", "0",
            "-g", str(chrom_sizes), "-i", *(str(path) for path in inputs),
        ],
        stdout=subprocess.PIPE, text=True, env=env,
    )
    assert process.stdout is not None
    with output.open("w") as handle:
        for line in process.stdout:
            fields = line.rstrip().split("\t")
            value = sum(float(item) for item in fields[3:])
            handle.write("\t".join(fields[:3]) + f"\t{value:.12g}\n")
    if process.wait() != 0:
        raise subprocess.CalledProcessError(process.returncode, process.args)


def build_stage(stage, bams, args, env):
    """Average per-sample RPM equally and write final stranded BigWigs for a stage."""
    stage_dir = args.output_dir / stage
    stage_dir.mkdir(parents=True, exist_ok=True)
    temporary_parent = args.temp_root or args.output_dir
    temporary_parent.mkdir(parents=True, exist_ok=True)
    library_sizes = []
    with tempfile.TemporaryDirectory(
        prefix=f"tmp.stage.{stage}.", dir=temporary_parent,
    ) as name:
        temporary = Path(name)
        bedgraphs = {"Plus": [], "Minus": []}
        for index, bam in enumerate(bams):
            total = bam_record_count(bam, env)
            if total == 0:
                raise RuntimeError(f"empty sample BAM in {stage}: {bam}")
            # Equal-weight (1/n) mean of sample RPM profiles; plus/minus share the same denominator.
            scale = 1_000_000 / (len(bams) * total)
            library_sizes.append((bam.stem.split(".", 1)[0], total, scale))
            for strand, option, flag in (
                ("Plus", "-F", "16"), ("Minus", "-f", "16"),
            ):
                strand_bam = temporary / f"{index}.{strand}.bam"
                run([
                    "samtools", "view", "-@", args.merge_threads, "-bh",
                    option, flag, "-o", strand_bam, bam, *args.aliases,
                ], env=env)
                raw = temporary / f"{index}.{strand}.source.bedGraph"
                canonical = temporary / f"{index}.{strand}.bedGraph"
                sorted_path = temporary / f"{index}.{strand}.sorted.bedGraph"
                with raw.open("w") as output:
                    run([
                        "bedtools", "genomecov", "-bg", "-5", "-scale",
                        f"{scale:.12g}", "-ibam", strand_bam,
                    ], stdout=output, env=env)
                rewrite_bedgraph(raw, canonical, args.aliases)
                run(["bedSort", canonical, sorted_path], env=env)
                bedgraphs[strand].append(sorted_path)

        for strand in ("Plus", "Minus"):
            summed = temporary / f"{stage}.{strand}.rpm.bedGraph"
            sum_bedgraphs(
                bedgraphs[strand], summed, args.primary_chrom_sizes, env,
            )
            destination = stage_dir / f"{stage}.{strand}Strand.rpm.bw"
            partial = Path(str(destination) + ".partial")
            run([
                "bedGraphToBigWig", summed, args.primary_chrom_sizes, partial,
            ], env=env)
            partial.replace(destination)
            if args.keep_intermediates:
                shutil.copyfile(
                    summed,
                    stage_dir / f"{stage}.{strand}Strand.rpm.bedGraph",
                )
    return library_sizes


def arguments():
    """Parse paths, concurrency, and resume options for stranded track generation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("species", choices=SPECIES)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--tool-bin", type=Path, default=DEFAULT_TOOL_BIN)
    parser.add_argument("--java-home", type=Path, default=DEFAULT_JAVA_HOME)
    parser.add_argument("--smartseq5", type=Path)
    parser.add_argument("--fastq-dir", type=Path)
    parser.add_argument("--runs", type=Path)
    parser.add_argument("--star-index", type=Path)
    parser.add_argument("--primary-chrom-sizes", type=Path)
    parser.add_argument("--rrna-bed", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--temp-root", type=Path)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--merge-threads", type=int, default=24)
    parser.add_argument(
        "--stage-jobs", type=int, default=1,
        help="number of stages to build concurrently after sample processing",
    )
    parser.add_argument("--heap", default="12g")
    parser.add_argument(
        "--genome-load", choices=("LoadAndKeep", "NoSharedMemory"),
        default="NoSharedMemory",
        help="STAR genome loading mode; two-pass alignment requires NoSharedMemory",
    )
    parser.add_argument("--force-samples", action="store_true")
    parser.add_argument(
        "--keep-intermediates", action="store_true",
        help="keep BAM, log and stage bedGraph files after successful completion",
    )
    parser.add_argument(
        "--run-id", nargs="+",
        help="process only these accessions; requires --samples-only",
    )
    parser.add_argument("--stages-only", action="store_true")
    parser.add_argument("--samples-only", action="store_true")
    parser.add_argument("--check-config", action="store_true")
    return parser.parse_args()


def main():
    """Orchestrate per-sample processing, per-stage merging, and post-success cleanup."""
    args = arguments()
    if (
        args.jobs < 1 or args.threads < 2 or args.merge_threads < 1
        or args.stage_jobs < 1
    ):
        raise ValueError(
            "jobs >= 1, threads >= 2, merge-threads >= 1 and stage-jobs >= 1 "
            "are required"
        )
    if args.stages_only and args.samples_only:
        raise ValueError("--stages-only and --samples-only are mutually exclusive")
    if args.run_id and not args.samples_only:
        raise ValueError("--run-id requires --samples-only")
    if args.genome_load == "LoadAndKeep":
        raise ValueError(
            "LoadAndKeep is incompatible with the fixed two-pass alignment; "
            "use NoSharedMemory and place --star-index on local storage"
        )
    config = get_config(args.species)
    species_dir = config.species_dir(args.data_root)
    args.fastq_dir = args.fastq_dir or species_dir / "raw_fastq/fastq"
    args.runs = args.runs or config.runs_path(args.data_root)
    args.smartseq5 = args.smartseq5 or Path(__file__).resolve().parent / "vendor/Smartseq5"
    args.star_index = args.star_index or config.star_index(args.data_root)
    args.primary_chrom_sizes = (
        args.primary_chrom_sizes or config.primary_sizes_path(args.data_root)
    )
    args.rrna_bed = args.rrna_bed or config.rrna_path(args.data_root)
    args.output_dir = args.output_dir or species_dir / "stranded_bw"
    samples, skipped, counts = load_samples(config, args.runs)
    print(
        f"{config.key}: {len(samples)} configured samples; "
        + ", ".join(f"{stage}={counts[stage]}" for stage in config.stages),
        flush=True,
    )
    if skipped:
        print(f"skip {len(skipped)} out-of-scope samples: {', '.join(skipped)}", flush=True)
    if args.run_id:
        requested = set(args.run_id)
        samples = [sample for sample in samples if sample["run_accession"] in requested]
        found = {sample["run_accession"] for sample in samples}
        missing = sorted(requested - found)
        if missing:
            raise ValueError("unknown or out-of-scope run IDs: " + ", ".join(missing))
    if args.check_config:
        print(
            f"reference={args.star_index}\noutput={args.output_dir}\n"
            "read_subsampling=disabled"
        )
        return

    env = os.environ.copy()
    env["PATH"] = f"{args.tool_bin}:{env.get('PATH', '')}"
    env["JAVA_HOME"] = str(args.java_home)
    required = (
        "gzip", "mawk", "split", "wc", "trimmomatic", "STAR", "samtools", "bedtools",
        "bedSort", "bedGraphToBigWig",
    )
    missing = [program for program in required if shutil.which(program, path=env["PATH"]) is None]
    if missing:
        raise RuntimeError("missing tools: " + ", ".join(missing))
    if not args.stages_only and not (args.smartseq5 / "processTailedRNAseq.py").exists():
        raise FileNotFoundError(args.smartseq5 / "processTailedRNAseq.py")
    args.aliases = load_aliases(species_dir / "chrom_aliases.tsv")
    for path in (args.star_index / "Genome", args.primary_chrom_sizes):
        if not path.exists():
            raise FileNotFoundError(path)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "bam").mkdir(exist_ok=True)
    (args.output_dir / "logs").mkdir(exist_ok=True)
    results = []
    if args.stages_only:
        for sample in samples:
            bam = args.output_dir / "bam" / f"{sample['run_accession']}.FivePrime.Primary.Unique.Read2.bam"
            if not valid_bam(bam, env):
                raise FileNotFoundError(f"missing or invalid BAM: {bam}")
            count = bam_record_count(bam, env)
            results.append((sample["stage"], sample["run_accession"], bam, None, count))
    else:
        shared_genome = args.genome_load == "LoadAndKeep"
        genome_log = args.output_dir / "logs/genome_load.log"
        if shared_genome:
            print(f"LOAD SHARED STAR GENOME {args.star_index}", flush=True)
            run([
                "STAR", "--genomeDir", args.star_index,
                "--genomeLoad", "LoadAndExit",
            ], log=genome_log, env=env)
        try:
            pool = concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs)
            futures = [pool.submit(process_sample, sample, args, env) for sample in samples]
            try:
                for future in concurrent.futures.as_completed(futures):
                    results.append(future.result())
            except BaseException:
                for future in futures:
                    future.cancel()
                pool.shutdown(wait=True, cancel_futures=True)
                raise
            else:
                pool.shutdown(wait=True)
        finally:
            if shared_genome:
                print(f"REMOVE SHARED STAR GENOME {args.star_index}", flush=True)
                subprocess.run([
                    "STAR", "--genomeDir", str(args.star_index),
                    "--genomeLoad", "Remove",
                ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)
    if args.samples_only:
        if results:
            by_run = {result[1]: result for result in results}
            # Save --run-id sub-batch audits separately to avoid overwriting the main manifest.
            if args.run_id:
                first, last = samples[0]["run_accession"], samples[-1]["run_accession"]
                manifest = args.output_dir / "logs" / f"processing_manifest.{first}.{last}.tsv"
            else:
                manifest = args.output_dir / "processing_manifest.tsv"
            with manifest.open("w") as output:
                output.write(
                    "run_accession\tstage\tinput_read_pairs\tfinal_reads\t"
                    "final_per_input\n"
                )
                for sample in samples:
                    stage, run_id, _bam, input_pairs, final = by_run[sample["run_accession"]]
                    retention = final / input_pairs if input_pairs else float("nan")
                    output.write(
                        f"{run_id}\t{stage}\t{input_pairs or ''}\t{final}\t"
                        f"{retention:.8g}\n"
                    )
        print(f"sample BAMs complete: {args.output_dir / 'bam'}")
        return

    stage_bams = defaultdict(list)
    for stage, _run_id, bam, *_metadata in results:
        stage_bams[stage].append(bam)
    if not args.stages_only:
        by_run = {result[1]: result for result in results}
        with (args.output_dir / "processing_manifest.tsv").open("w") as output:
            output.write(
                "run_accession\tstage\tinput_read_pairs\tfinal_reads\t"
                "final_per_input\n"
            )
            for sample in samples:
                stage, run_id, _bam, input_pairs, final = by_run[sample["run_accession"]]
                retention = final / input_pairs if input_pairs else float("nan")
                output.write(
                    f"{run_id}\t{stage}\t{input_pairs or ''}\t{final}\t"
                    f"{retention:.8g}\n"
                )
        with (args.output_dir / "stage_runs.tsv").open("w") as output:
            for sample in samples:
                output.write(f"{sample['stage']}\t{sample['run_accession']}\n")

    def build_one(stage):
        """Thread-pool worker: collect stage BAMs and build stranded BigWigs."""
        print(f"BUILD STAGE {stage}", flush=True)
        return build_stage(stage, sorted(stage_bams[stage]), args, env)

    if args.stage_jobs == 1:
        stage_results = {stage: build_one(stage) for stage in config.stages}
    else:
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=min(args.stage_jobs, len(config.stages)),
        ) as pool:
            future_by_stage = {
                stage: pool.submit(build_one, stage) for stage in config.stages
            }
            stage_results = {
                stage: future_by_stage[stage].result() for stage in config.stages
            }
    with (args.output_dir / "library_sizes.tsv").open("w") as output:
        for stage in config.stages:
            for run_id, total, scale in stage_results[stage]:
                output.write(f"{stage}\t{run_id}\t{total}\t{scale:.12g}\n")
    if not args.keep_intermediates:
        # Delete large BAMs/logs only after all stages succeed; always keep manifests and BigWigs.
        shutil.rmtree(args.output_dir / "bam", ignore_errors=True)
        shutil.rmtree(args.output_dir / "logs", ignore_errors=True)
    print(f"COMPLETE {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
