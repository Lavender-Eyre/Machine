"""Check experiment archives and restore them without replacing local runs."""

import argparse
import hashlib
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
PACKS = ROOT / "artifacts"


def restore(name, expected):
    archive = PACKS / name
    if hashlib.sha256(archive.read_bytes()).hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch: {name}")
    dest = ROOT / ("runs" if name == "training.zip" else "records")
    dest.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=dest) as tmp, ZipFile(archive) as z:
        for member in z.namelist():
            if not (Path(tmp) / member).resolve().is_relative_to(Path(tmp).resolve()):
                raise ValueError(member)
        z.extractall(tmp)
        folders = list(Path(tmp).iterdir())
        conflicts = [dest / f.name for f in folders if (dest / f.name).exists()]
        if conflicts:
            raise FileExistsError(f"Refusing to replace {conflicts}")
        for folder in folders:
            shutil.move(str(folder), dest / folder.name)
            print((dest / folder.name).relative_to(ROOT))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "pack", choices=["training", "generalization", "ablation", "all"]
    )
    args = parser.parse_args()
    for line in (PACKS / "SHA256SUMS").read_text().splitlines():
        sha, name = line.split()
        if args.pack == "all" or name == args.pack + ".zip":
            restore(name, sha)
