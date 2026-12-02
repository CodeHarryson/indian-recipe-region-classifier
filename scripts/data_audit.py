"""Reconcile the 4,466 -> usable recipe count: which filter removes how many rows.

    python scripts/data_audit.py [--data-dir PATH]     # default: kagglehub download (cached)
Writes outputs/data_audit.json and prints the cuisine -> region table.
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from recipe_region.config import REPO_ROOT  # noqa: E402
from recipe_region.data import download, match_images, to_region  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=None)
    a = ap.parse_args()
    data_dir = Path(a.data_dir) if a.data_dir else download()
    raw = pd.read_csv(sorted(data_dir.rglob("*.csv"))[0])
    df, n_imgs, offset = match_images(raw, data_dir)
    df["region"] = df["cuisine"].map(to_region)
    has_r, has_i = df["region"].notna(), df["has_image"]
    both = df[has_r & has_i]
    dups = int(len(both) - both["image_path"].nunique())
    cuisine = df["cuisine"].fillna("(missing)")
    unplaced = cuisine[~has_r].value_counts()
    audit = dict(
        csv_rows=int(len(df)), image_files=int(n_imgs), filename_offset=int(offset),
        no_region=int((~has_r).sum()), no_region_plain_indian=int((cuisine[~has_r].str.strip().str.lower() == "indian").sum()),
        region_known=int(has_r.sum()), image_matched=int(has_i.sum()),
        region_known_no_image=int((has_r & ~has_i).sum()),
        region_and_image=int(len(both)), duplicate_photo_rows_dropped=dups, usable=int(len(both) - dups),
        missing_values_in_usable={c: int(both[c].isna().sum()) for c in ["name", "ingredients", "course", "diet", "prep_time"]
                                  if c in both.columns},
        unplaced_cuisines=unplaced.to_dict(),
        cuisine_to_region=(df[has_r].groupby(["region", "cuisine"]).size().rename("rows").reset_index()
                           .sort_values(["region", "rows"], ascending=[True, False]).to_dict("records")),
    )
    out = REPO_ROOT / "outputs" / "data_audit.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(audit, indent=2))
    for k, v in audit.items():
        if k not in ("cuisine_to_region", "unplaced_cuisines"):
            print(f"{k:32s} {v}")
    print("\nunplaced cuisine values:", audit["unplaced_cuisines"])
    print("\ncuisine -> region (all rows with a region):")
    print(pd.DataFrame(audit["cuisine_to_region"]).to_string(index=False))


if __name__ == "__main__":
    main()
