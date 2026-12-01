"""Validate and zip the personal test set before upload.

    python -m recipe_region.personal validate personal_test/
    python -m recipe_region.personal zip personal_test/ personal_test.zip
"""
import argparse
import sys
import zipfile
from pathlib import Path

import pandas as pd

from .config import PERSONAL_REQUIRED, REGIONS

MAX_SAMPLES, MIN_SAMPLES = 20, 10


def validate(folder):
    """Return a list of problems (empty list = good to upload)."""
    folder = Path(folder)
    problems = []
    if not (folder / "meta.csv").exists():
        return ["meta.csv not found"]
    if not (folder / "README.md").exists():
        problems.append("README.md missing (collection + consent notes are required)")
    meta = pd.read_csv(folder / "meta.csv")
    missing = [c for c in PERSONAL_REQUIRED if c not in meta.columns]
    if missing:
        return problems + [f"meta.csv missing columns: {missing}"]
    n = len(meta)
    if not MIN_SAMPLES <= n <= MAX_SAMPLES:
        problems.append(f"{n} samples; the assignment wants {MIN_SAMPLES} to {MAX_SAMPLES}")
    if meta["id"].duplicated().any():
        problems.append("duplicate ids in meta.csv")
    for f in meta["image_file"]:
        if not (folder / "images" / str(f)).exists():
            problems.append(f"image not found: images/{f}")
    bad = sorted(set(meta["region_label"].astype(str).str.strip().str.title()) - set(REGIONS))
    if bad:
        problems.append(f"region_label must be one of {REGIONS}; got {bad}")
    for c in ["dish_name", "ingredients", "course", "diet", "total_time_min"]:
        if meta[c].isna().any():
            problems.append(f"empty values in column '{c}'")
    return problems


def make_zip(folder, out):
    folder = Path(folder)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(folder.rglob("*")):
            if p.is_file() and p.name != ".gitkeep":
                z.write(p, Path(folder.name) / p.relative_to(folder))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("validate"); v.add_argument("folder")
    z = sub.add_parser("zip"); z.add_argument("folder"); z.add_argument("out")
    a = ap.parse_args()
    probs = validate(a.folder)
    if probs:
        print("PROBLEMS:\n - " + "\n - ".join(probs))
        sys.exit(1)
    print("personal test set looks good")
    if a.cmd == "zip":
        print("wrote", make_zip(a.folder, a.out))


if __name__ == "__main__":
    main()
