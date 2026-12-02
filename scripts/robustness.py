"""Robustness checks for the report (uses the encoder cache written by recipe_region.train).

1. Seed check: rerun Baseline B and every MLP ablation on 5 different stratified 70/15/15 splits.
2. Per-region F1 of Baseline B on the main split (seed 42).
3. Leakage check: how many usable recipes carry a region word in the dish name, or a region in `course`;
   and Baseline B / text-only MLP scores with region words removed from the text.

    python scripts/robustness.py [--data-dir PATH]
Writes outputs/seed_check.csv, outputs/seed_summary.csv, outputs/robustness.json.
"""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from recipe_region.config import ABLATION, REGION_KEYWORDS, REGIONS, REPO_ROOT  # noqa: E402
from recipe_region.data import load_dataset  # noqa: E402
from recipe_region.features import TabularFeaturizer, get_encoders  # noqa: E402
from recipe_region.train import oversample  # noqa: E402

# region / place words that can appear in a dish name (keyword map + common city/state names)
PLACE = sorted({k for ks in REGION_KEYWORDS.values() for k in ks} | {
    "mumbai", "bombay", "kolkata", "calcutta", "chennai", "madras", "bangalore", "mysore", "mysuri", "konkani",
    "coorg", "amritsari", "lahori", "kerala", "tamil", "bihar", "assam", "bengal", "gujarat", "maharashtra", "goa",
    "rajasthan", "punjab", "kashmir", "hyderabad", "andhra", "chettinad", "south", "north", "east", "west",
    "bengali", "gujarati", "maharashtrian", "kannada", "karnataka", "odia", "orissa", "manglorean"}, key=len, reverse=True)
PLACE_RE = re.compile(r"\b(" + "|".join(re.escape(w) for w in PLACE) + r")\w*\b")


def split(y, seed):
    idx = np.arange(len(y))
    tr, tmp = train_test_split(idx, test_size=0.30, stratify=y, random_state=seed)
    va, te = train_test_split(tmp, test_size=0.50, stratify=y[tmp], random_state=seed)
    return tr, va, te


def tfidf_b(texts, y, tr, te):
    v = TfidfVectorizer(stop_words="english", min_df=2, ngram_range=(1, 2), max_features=30000)
    lr = LogisticRegression(max_iter=2000, class_weight="balanced").fit(v.fit_transform(texts[tr]), y[tr])
    return lr.predict(v.transform(texts[te]))


def mlp(X, y, tr, seed):
    fit = oversample(tr, y, seed)
    return MLPClassifier(hidden_layer_sizes=(256, 64), alpha=1e-3, early_stopping=True, validation_fraction=0.1,
                         n_iter_no_change=8, max_iter=200, random_state=seed).fit(X[fit], y[fit])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--seeds", nargs="*", type=int, default=[42, 0, 1, 2, 3])
    a = ap.parse_args()
    d = load_dataset(a.data_dir, verbose=False).reset_index(drop=True)
    labels = [r for r in REGIONS if r in set(d["region"])]
    y = d["region"].map({r: i for i, r in enumerate(labels)}).values
    enc = get_encoders()
    key = hashlib.md5(("|".join(map(str, d["image_path"])) + "|".join(d["text"])).encode()).hexdigest()[:10]
    cache = REPO_ROOT / "cache"
    I = np.load(cache / f"img_{key}.npy") if (cache / f"img_{key}.npy").exists() else enc.images(d["image_path"].tolist())
    Xt = np.load(cache / f"txt_{key}.npy") if (cache / f"txt_{key}.npy").exists() else enc.texts(d["text"].tolist())
    texts = d["text"].values

    rows = []
    for seed in a.seeds:
        tr, va, te = split(y, seed)
        T = TabularFeaturizer().fit(d.iloc[tr]).transform(d)
        blocks = {"image": I, "text": Xt, "tabular": T}
        p = tfidf_b(texts, y, tr, te)
        rows.append(dict(seed=seed, model="B: TF-IDF + LogReg (text only)", macro_f1=f1_score(y[te], p, average="macro"),
                         accuracy=accuracy_score(y[te], p)))
        for name, mods in ABLATION.items():
            X = np.hstack([blocks[m] for m in mods]).astype("float32")
            p = mlp(X, y, tr, seed).predict(X[te])
            rows.append(dict(seed=seed, model="MLP: " + name, macro_f1=f1_score(y[te], p, average="macro"),
                             accuracy=accuracy_score(y[te], p)))
        print("seed", seed, "done")
    res = pd.DataFrame(rows)
    out = REPO_ROOT / "outputs"
    res.round(3).to_csv(out / "seed_check.csv", index=False)
    summ = res.groupby("model", sort=False)[["macro_f1", "accuracy"]].agg(["mean", "std"]).round(3)
    summ.columns = ["macro_f1_mean", "macro_f1_std", "accuracy_mean", "accuracy_std"]
    summ.to_csv(out / "seed_summary.csv")
    print(summ.to_string())

    # per-region F1 of Baseline B on the main split
    tr, va, te = split(y, 42)
    pb = tfidf_b(texts, y, tr, te)
    b_per_region = dict(zip(labels, np.round(f1_score(y[te], pb, average=None, labels=range(len(labels))), 3).tolist()))

    # leakage: region words in names, region in course
    names = d["name"].str.lower()
    has_place = names.str.contains(PLACE_RE.pattern.replace("(", "(?:", 1), regex=True)
    course_region = d["course"].str.contains(r"South Indian|North Indian", case=False)
    stripped = np.array([PLACE_RE.sub(" ", t) for t in texts])
    leak = dict(n=int(len(d)), names_with_place_word=int(has_place.sum()), share=round(float(has_place.mean()), 3),
                by_region=has_place.groupby(d["region"]).mean().round(3).to_dict(),
                course_with_region=int(course_region.sum()))
    abl = []
    for seed in a.seeds:
        tr, va, te = split(y, seed)
        p = tfidf_b(stripped, y, tr, te)
        abl.append(dict(seed=seed, macro_f1=f1_score(y[te], p, average="macro"), accuracy=accuracy_score(y[te], p)))
    abl = pd.DataFrame(abl)
    leak["B_without_place_words"] = dict(macro_f1_mean=round(abl["macro_f1"].mean(), 3),
                                         macro_f1_std=round(abl["macro_f1"].std(), 3),
                                         accuracy_mean=round(abl["accuracy"].mean(), 3))
    js = dict(baseline_b_per_region_f1_seed42=b_per_region, leakage=leak, seeds=a.seeds)
    (out / "robustness.json").write_text(json.dumps(js, indent=2))
    print(json.dumps(js, indent=2))


if __name__ == "__main__":
    main()
