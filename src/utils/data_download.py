import os
import shutil
import zipfile
from pathlib import Path
from argparse import ArgumentParser

parser = ArgumentParser(description="Extract downloaded dataset zip files")
parser.add_argument(
    "--snapshot-dir",
    type=Path,
    default=Path("./datasets/download"),
    help="Path to downloaded dataset snapshots directory containing .zip files",
)
parser.add_argument(
    "--target-dir",
    type=Path,
    default=Path("./data"),
    help="Target directory to extract dataset folders into",
)
args = parser.parse_args()

SNAPSHOT_DIR = args.snapshot_dir
TARGET_DIR = args.target_dir

if not SNAPSHOT_DIR.exists():
    print(f"Snapshot directory not found: {SNAPSHOT_DIR}")
else:
    for zip_path in SNAPSHOT_DIR.glob("**/*.zip"):
        name = zip_path.stem
        out_dir = TARGET_DIR / name

        # Remove existing directory before extraction
        if out_dir.exists():
            shutil.rmtree(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(out_dir)
        print(f"Extracted {zip_path.name} to {out_dir}")
