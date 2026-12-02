"""Verification-set lookup: find the matching reference photo, then read its recipe details from meta.csv.

    python predict_multimodal.py --image some_photo.jpg --lookup demo_verification

Flow: CLIP embeds the query photo -> cosine similarity against every photo in <folder>/images -> if the best one is
close enough, its row in <folder>/meta.csv supplies the name, ingredients, course, diet and time -> predict_multimodal().

Scope: this recognises the *same* photo (even re-sized, cropped or recompressed; measured similarity >= 0.91 for such
copies, <= 0.88 between different dishes). A different photo of the same dish usually falls below the default
threshold and gets no match; pass the recipe details yourself in that case.

The reference row's `region_label` is returned as `reference_label` for the demo to compare against. It is never fed
to the model.
"""
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from .config import REPO_ROOT
from .features import get_encoders, make_text
from .predict import predict_multimodal

DEFAULT_FOLDER = REPO_ROOT / "demo_verification"
DEFAULT_MIN_SIMILARITY = 0.90


@lru_cache(maxsize=4)
def _load_reference(folder):
    folder = Path(folder)
    meta = pd.read_csv(folder / "meta.csv")
    paths = [folder / "images" / f for f in meta["image_file"]]
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError(f"images listed in meta.csv are missing: {missing[:3]}")
    return meta, get_encoders().images(paths)


def find_match(image, folder=DEFAULT_FOLDER, min_similarity=DEFAULT_MIN_SIMILARITY, top_k=3):
    """Return {"match": row dict or None, "similarity": float, "ranked": [(dish, similarity), ...]}."""
    meta, ref = _load_reference(str(folder))
    q = get_encoders().images([image])[0]
    sims = ref @ q
    order = np.argsort(-sims)
    ranked = [(str(meta.iloc[i]["dish_name"]), round(float(sims[i]), 3)) for i in order[:top_k]]
    best = int(order[0])
    ok = float(sims[best]) >= min_similarity
    return {"match": meta.iloc[best].to_dict() if ok else None, "similarity": round(float(sims[best]), 3),
            "ranked": ranked}


def predict_with_lookup(image, folder=DEFAULT_FOLDER, min_similarity=DEFAULT_MIN_SIMILARITY, **predict_kwargs):
    """Match the photo, then run predict_multimodal() with the matched row's recipe details.

    Returns {"matched": bool, "dish", "similarity", "ranked", "reference_label", "details", "prediction"}.
    If nothing matches, "prediction" is None and the caller should supply details manually.
    """
    found = find_match(image, folder, min_similarity)
    row = found["match"]
    out = {"matched": row is not None, "similarity": found["similarity"], "ranked": found["ranked"],
           "dish": None, "reference_label": None, "details": None, "prediction": None}
    if row is None:
        return out
    n_ing = row.get("n_ingredients")
    tabular = dict(course=row["course"], diet=row["diet"], total_min=row["total_time_min"],
                   n_ingredients=None if pd.isna(n_ing) else n_ing)
    text = make_text(row["dish_name"], row["ingredients"])
    out.update(dish=row["dish_name"], reference_label=row["region_label"],
               details=dict(text=text, **tabular))
    out["prediction"] = predict_multimodal(image, text, tabular, **predict_kwargs)
    return out
