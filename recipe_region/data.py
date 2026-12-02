"""Load the CampusX Indian cuisines dataset, match rows to photos, map cuisine -> region."""
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .config import KAGGLE_SLUG, REGION_KEYWORDS
from .features import count_ingredients, make_text, parse_minutes

IMG_EXT = {".jpg", ".jpeg", ".png", ".webp"}
IGNORE = {"recipe", "recipes"}


def download(slug=KAGGLE_SLUG):
    import kagglehub
    return Path(kagglehub.dataset_download(slug))


def to_region(cuisine):
    c = str(cuisine).lower()
    for region in ["Other", "East", "West", "South", "North"]:   # specific lists before generic ones
        if any(k in c for k in REGION_KEYWORDS[region]):
            return region
    return None   # plain "Indian" or anything we could not place


def _words(s):
    return {w for w in re.findall(r"[a-z0-9]+", str(s).lower()) if w not in IGNORE and not w.isdigit()}


def _contain(a, b):
    return len(a & b) / max(1, min(len(a), len(b)))


def _jacc(a, b):
    return len(a & b) / max(1, len(a | b))


def match_images(df, data_dir):
    """Add image_path / has_image. Files look like '181.Dish_Name.jpg'; numbers drift, so match on name words."""
    data_dir = Path(data_dir)
    img_files = [p for p in data_dir.rglob("*") if p.suffix.lower() in IMG_EXT]
    fw = {p: _words(re.sub(r"^\d+\.", "", p.stem).replace("_", " ")) for p in img_files}
    by_num, inv = {}, {}
    for p in img_files:
        m = re.match(r"^(\d+)\.", p.name)
        if m:
            by_num[int(m.group(1))] = p
        for w in fw[p]:
            inv.setdefault(w, []).append(p)

    sample = list(df.head(300).iterrows())

    def pos_score(off):
        sc = [_contain(_words(r.get("name", "")), fw[by_num[i + off]]) for i, r in sample if (i + off) in by_num]
        return float(np.mean(sc)) if sc else 0.0

    best = max([0, 1, 2], key=pos_score)

    def match(i, row):
        a = _words(row.get("name", ""))
        if not a:
            return None
        p = by_num.get(i + best)
        if p is not None and _contain(a, fw[p]) >= 0.6:
            return p
        cands = set()
        for w in a:
            if len(inv.get(w, [])) <= 60:
                cands.update(inv.get(w, []))
        if not cands:
            return None
        q = max(sorted(cands, key=str), key=lambda c: _jacc(a, fw[c]))   # sorted: ties resolve the same way every run
        return q if _jacc(a, fw[q]) >= 0.6 else None

    out = df.copy()
    out["image_path"] = [match(i, r) for i, r in out.iterrows()]
    out["has_image"] = out["image_path"].notna()
    return out, len(img_files), best


def add_features(d):
    """Add text, total_min, n_ingredients; fill course/diet."""
    d = d.copy()
    d["total_min"] = d["prep_time"].map(parse_minutes)
    d["n_ingredients"] = d["ingredients"].map(count_ingredients)
    d["text"] = [make_text(n, i) for n, i in zip(d["name"].fillna(""), d["ingredients"].fillna(""))]
    d["course"] = d["course"].fillna("unknown").astype(str)
    d["diet"] = d["diet"].fillna("unknown").astype(str)
    return d


def load_dataset(data_dir=None, verbose=True):
    """Return the usable frame: region known, image found, duplicate photos dropped."""
    data_dir = Path(data_dir) if data_dir else download()
    csvs = sorted(data_dir.rglob("*.csv"))
    if not csvs:
        raise FileNotFoundError(f"no CSV under {data_dir}")
    raw = pd.read_csv(csvs[0])
    df, n_imgs, offset = match_images(raw, data_dir)
    df["region"] = df["cuisine"].map(to_region)
    d = df[df["region"].notna() & df["has_image"]]
    n_before = len(d)
    d = d.drop_duplicates(subset="image_path").reset_index(drop=True)   # same photo twice would leak across splits
    d = add_features(d)
    if verbose:
        print(f"csv rows {len(raw)} | image files {n_imgs} | offset {offset} | "
              f"matched {int(df['has_image'].sum())} | dup photos dropped {n_before - len(d)} | usable {len(d)}")
    return d
