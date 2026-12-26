"""Fetch the Nepal et al. CAGE tracks and the matching UCSC assembly."""
import argparse
import hashlib
from pathlib import Path
import shutil
from urllib.request import urlopen

from call_peak import STAGES

TRACKS = "http://zeprome.genereg.net/downloads/danRer7/"
ASSEMBLY = "https://hgdownload.soe.ucsc.edu/goldenPath/danRer7/bigZips/"


def fetch(folder, url, expected, algorithm="sha256"):
    path = folder / url.rsplit("/", 1)[-1]
    temp = path.with_suffix(path.suffix + ".part")
    if not path.exists():
        print("Downloading", url, flush=True)
        with urlopen(url, timeout=120) as response, temp.open("wb") as out:
            shutil.copyfileobj(response, out)
    checksum = hashlib.new(algorithm)
    with (path if path.exists() else temp).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            checksum.update(chunk)
    if checksum.hexdigest() != expected:
        raise ValueError(f"Checksum mismatch for {path}. Check source and local file.")
    if not path.exists():
        temp.rename(path)
    print("Verified", path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/CAGE/raw"))
    args = parser.parse_args()
    args.raw_dir.mkdir(parents=True, exist_ok=True)
    hashes = Path(__file__).with_name("tracks.sha256").read_text().splitlines()
    files = {name: value for value, name in (line.split() for line in hashes)}
    for stage in STAGES:
        for strand in ("plus", "minus"):
            name = f"{stage}.{strand}.bw"
            fetch(args.raw_dir, TRACKS + name, files[name])
    # UCSC publishes the assembly checksum in bigZips/md5sum.txt.
    fetch(args.raw_dir, ASSEMBLY + "danRer7.2bit", "594146754ced7d10f39cab6a89569196", "md5")


if __name__ == "__main__":
    main()
