"""The course-required entry point: predict_multimodal()."""
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .config import DEFAULT_MODEL_NAME, DEFAULT_MODEL_PATH
from .features import count_ingredients, get_encoders


@lru_cache(maxsize=2)
def load_bundle(model_path=None):
    path = Path(model_path or DEFAULT_MODEL_PATH)
    if not path.exists():
        raise FileNotFoundError(
            f"No trained model at {path}. Train one first:  python -m recipe_region.train --kaggle")
    return joblib.load(path)


def _pick_model(bundle, model_name, modalities):
    if modalities is not None:
        want = set(modalities)
        for name, (clf, mods) in bundle["models"].items():
            if set(mods) == want:
                return name, clf, mods
        raise ValueError(f"No trained model uses exactly {sorted(want)}. "
                         f"Available: {[m for _, m in bundle['models'].values()]}")
    clf, mods = bundle["models"][model_name]
    return model_name, clf, mods


def predict_multimodal(image, text, tabular, model_name=DEFAULT_MODEL_NAME, modalities=None, model_path=None):
    """Predict the Indian region of one dish.

    image:      path (str/Path) or PIL.Image of the dish photo
    text:       "dish name. ingredient list"
    tabular:    dict with keys course, diet, total_min, n_ingredients (missing keys are tolerated)
    model_name: which trained model to use (default: all three modalities)
    modalities: optional subset, e.g. ["text", "tabular"], to pick the matching ablation model

    returns {"region": str, "confidence": float, "probabilities": {region: p}}
    """
    bundle = load_bundle(str(model_path) if model_path else None)
    _, clf, mods = _pick_model(bundle, model_name, modalities)
    enc = get_encoders()
    tabular = tabular or {}
    n_ing = tabular.get("n_ingredients")
    if n_ing is None:
        n_ing = count_ingredients(str(text).split(".", 1)[1]) if "." in str(text) else np.nan
    row = pd.DataFrame([{"course": tabular.get("course", "unknown"), "diet": tabular.get("diet", "unknown"),
                         "total_min": tabular.get("total_min", np.nan), "n_ingredients": n_ing}])
    feats = {}
    if "image" in mods:
        feats["image"] = enc.images([image])
    if "text" in mods:
        feats["text"] = enc.texts([text])
    if "tabular" in mods:
        feats["tabular"] = bundle["tab"].transform(row)
    p = clf.predict_proba(np.hstack([feats[m] for m in mods]).astype("float32"))[0]
    labels = bundle["labels"]
    return {"region": labels[int(clf.classes_[int(p.argmax())])], "confidence": float(p.max()),
            "probabilities": {labels[int(c)]: float(v) for c, v in zip(clf.classes_, p)}}
