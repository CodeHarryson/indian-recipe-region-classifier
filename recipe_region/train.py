"""Train baselines + late-fusion MLPs (with modality ablation) and save one model bundle.

Usage:
    python -m recipe_region.train --kaggle                 # download from Kaggle, then train
    python -m recipe_region.train --data-dir /path/to/data # use a local copy
    python -m recipe_region.train --kaggle --merge East=Other
"""
import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

from .config import ABLATION, DEFAULT_MODEL_PATH, REGIONS, REPO_ROOT, SEED
from .features import TabularFeaturizer, get_encoders


def oversample(ix, labels, seed=SEED):
    """Oversample minority classes to the size of the biggest one (training split only)."""
    rng = np.random.default_rng(seed)
    counts = pd.Series(labels[ix]).value_counts()
    parts = [rng.choice(ix[labels[ix] == cls], size=counts.max(), replace=True) for cls in counts.index]
    out = np.concatenate(parts)
    rng.shuffle(out)
    return out


def _cached(path, n, fn):
    if path.exists():
        arr = np.load(path)
        if len(arr) == n:
            return arr
    arr = fn()
    np.save(path, arr)
    return arr


def run_training(d, model_path=DEFAULT_MODEL_PATH, out_dir=REPO_ROOT / "outputs", cache_dir=REPO_ROOT / "cache",
                 merge=None, seed=SEED, verbose=True):
    """Train everything on the usable frame `d` (needs: image_path, text, course, diet, total_min,
    n_ingredients, region). Returns the results DataFrame."""
    out_dir, cache_dir = Path(out_dir), Path(cache_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    Path(model_path).parent.mkdir(parents=True, exist_ok=True)

    d = d.copy().reset_index(drop=True)
    merge = merge or {}
    d["region"] = d["region"].replace(merge)
    labels = [r for r in REGIONS if r in set(d["region"])]
    label2id = {r: i for i, r in enumerate(labels)}
    y = d["region"].map(label2id).values
    if verbose:
        print("classes:", labels, dict(d["region"].value_counts()))

    # one stratified 70/15/15 split reused by every model
    idx = np.arange(len(d))
    tr, tmp = train_test_split(idx, test_size=0.30, stratify=y, random_state=seed)
    va, te = train_test_split(tmp, test_size=0.50, stratify=y[tmp], random_state=seed)

    results = []

    def score(name, split, yt, yp):
        r = dict(model=name, split=split, macro_f1=f1_score(yt, yp, average="macro"),
                 accuracy=accuracy_score(yt, yp))
        results.append(r)
        if verbose:
            print(f"{name:34s} {split:5s} macro-F1 {r['macro_f1']:.3f}  acc {r['accuracy']:.3f}")

    # --- baselines
    dummy = DummyClassifier(strategy="most_frequent").fit(np.zeros((len(tr), 1)), y[tr])
    tfidf = TfidfVectorizer(stop_words="english", min_df=2, ngram_range=(1, 2), max_features=30000)
    lr_b = LogisticRegression(max_iter=2000, class_weight="balanced").fit(tfidf.fit_transform(d["text"].values[tr]), y[tr])
    tab = TabularFeaturizer().fit(d.iloc[tr])
    T = tab.transform(d)
    lr_t = LogisticRegression(max_iter=2000, class_weight="balanced").fit(T[tr], y[tr])
    for nm, ix in [("val", va), ("test", te)]:
        score("A: majority class", nm, y[ix], dummy.predict(np.zeros((len(ix), 1))))
        score("B: TF-IDF + LogReg (text only)", nm, y[ix], lr_b.predict(tfidf.transform(d["text"].values[ix])))
        score("Tabular only (LogReg)", nm, y[ix], lr_t.predict(T[ix]))

    # --- frozen encoders (cached)
    enc = get_encoders()
    key = hashlib.md5(("|".join(map(str, d["image_path"])) + "|".join(d["text"])).encode()).hexdigest()[:10]
    I = _cached(cache_dir / f"img_{key}.npy", len(d), lambda: enc.images(d["image_path"].tolist()))
    X_txt = _cached(cache_dir / f"txt_{key}.npy", len(d), lambda: enc.texts(d["text"].tolist()))
    blocks = {"image": I, "text": X_txt, "tabular": T}

    # --- late-fusion MLPs + ablation
    models = {}
    for name, mods in ABLATION.items():
        X = np.hstack([blocks[m] for m in mods]).astype("float32")
        fit_ix = oversample(tr, y, seed)
        clf = MLPClassifier(hidden_layer_sizes=(256, 64), alpha=1e-3, early_stopping=True, validation_fraction=0.1,
                            n_iter_no_change=8, max_iter=200, random_state=seed).fit(X[fit_ix], y[fit_ix])
        models[name] = (clf, mods)
        for nm, ix in [("val", va), ("test", te)]:
            score("MLP: " + name, nm, y[ix], clf.predict(X[ix]))

    res = pd.DataFrame(results)
    res.to_csv(out_dir / "results_all.csv", index=False)
    test = res[res["split"] == "test"].set_index("model")[["macro_f1", "accuracy"]].round(3)
    test.to_csv(out_dir / "results_test.csv")

    # full-model diagnostics on the public test split
    full_clf, full_mods = models["All three (image+text+tabular)"]
    Xf = np.hstack([blocks[m] for m in full_mods])[te]
    pred = full_clf.predict(Xf)
    cm = confusion_matrix(y[te], pred, normalize="true")
    pd.DataFrame(cm, index=labels, columns=labels).round(3).to_csv(out_dir / "confusion_matrix.csv")
    pd.DataFrame(confusion_matrix(y[te], pred, labels=range(len(labels))), index=labels, columns=labels).to_csv(
        out_dir / "confusion_matrix_counts.csv")   # rows = true region, columns = predicted region
    (out_dir / "classification_report.txt").write_text(
        classification_report(y[te], pred, target_names=labels, digits=3, zero_division=0))
    proba = full_clf.predict_proba(Xf)
    conf, pr = proba.max(1), proba.argmax(1)
    wrong = np.where(pr != y[te])[0]
    worst = wrong[np.argsort(-conf[wrong])][:10]
    pd.DataFrame([dict(name=d.iloc[te[k]]["name"], true=labels[y[te[k]]], pred=labels[pr[k]],
                       confidence=round(float(conf[k]), 3), image=Path(str(d.iloc[te[k]]["image_path"])).name)
                  for k in worst]).to_csv(out_dir / "confident_errors.csv", index=False)

    vocab = dict(course=d["course"].value_counts().head(15).index.tolist(),
                 diet=d["diet"].value_counts().head(10).index.tolist())
    (out_dir / "summary.json").write_text(json.dumps(dict(
        n_usable=int(len(d)), classes=labels, merge=merge,
        class_counts={k: int(v) for k, v in d["region"].value_counts().items()},
        split=dict(train=len(tr), val=len(va), test=len(te)), vocab=vocab), indent=2))

    joblib.dump(dict(labels=labels, merge=merge, models=models, tab=tab, baseline_b=(tfidf, lr_b),
                     public_test=test.to_dict("index"), vocab=vocab), model_path)
    if verbose:
        print("saved", model_path)
    return res


def main():
    from .data import load_dataset
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--kaggle", action="store_true", help="download the dataset with kagglehub")
    src.add_argument("--data-dir", help="folder that holds the CSV and the image files")
    ap.add_argument("--merge", nargs="*", default=[], help="e.g. East=Other (merge a tiny region)")
    ap.add_argument("--model-path", default=str(DEFAULT_MODEL_PATH))
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "outputs"))
    a = ap.parse_args()
    d = load_dataset(None if a.kaggle else a.data_dir)
    run_training(d, a.model_path, a.out_dir, merge=dict(m.split("=") for m in a.merge))


if __name__ == "__main__":
    main()
