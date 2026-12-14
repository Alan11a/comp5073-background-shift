"""Download and verify the official ImageNet-9 Backgrounds Challenge test archive."""

import argparse
import hashlib
from pathlib import Path
import subprocess
import tarfile


URL = "https://github.com/MadryLab/backgrounds_challenge/releases/download/data/backgrounds_challenge_data.tar.gz"
SHA256 = "2d66f571b0492986b347e37d2ee498ed34b58012af425d772dacda4422896fe7"
SIZE = 279581133


def verified(path):
    if not path.is_file() or path.stat().st_size != SIZE:
        return False
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest() == SHA256


def main(cache):
    cache.mkdir(parents=True, exist_ok=True)
    archive = cache / "in9.tar.gz"
    if not verified(archive):
        partial = cache / "in9.tar.gz.part"
        subprocess.run(["curl", "--proto", "=https", "-fsSL", "-C", "-", "--connect-timeout", "20",
                        "--retry", "5", "-o", str(partial), URL], check=True)
        if not verified(partial):
            raise ValueError("download size or SHA-256 mismatch")
        partial.replace(archive)
    destination = cache / "data"
    with tarfile.open(archive, "r:gz") as source:
        for member in source:
            parts = Path(member.name)
            if parts.is_absolute() or ".." in parts.parts or member.issym() or member.islnk():
                raise ValueError(f"unsafe archive member: {member.name}")
        source.extractall(destination)
    print(destination / "bg_challenge")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    main(parser.parse_args().cache)
