"""Upload / run harness: run the trained model on a personal test set and compare with the public split.

Usage:
    python -m recipe_region.harness personal_test.zip
    python -m recipe_region.harness personal_test/            # an unzipped folder works too
Writes outputs/personal/{personal_predictions.csv, public_vs_personal.csv, personal_summary.json}.
"""
import argparse
import json
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from .config import DEFAULT_MODEL_NAME, PERSONAL_REQUIRED, REPO_ROOT
from .features import count_ingredients, get_encoders, make_text
from .predict import load_bundle, predict_multimodal


def open_personal(path):
    """Return (folder containing meta.csv, TemporaryDirectory-or-None). Accepts a zip or a folder."""
    path = Path(path)
    tmp = None
    if path.suffix.lower() == ".zip":
        tmp = tempfile.TemporaryDirectory()
        root = Path(tmp.name).resolve()
        with zipfile.ZipFile(path) as z:
            for n in z.namelist():   # refuse path traversal
                if not (root / n).resolve().is_relative_to(root):
                    raise ValueError(f"unsafe path in zip: {n}")
            z.extractall(root)
        path = root
    hits = sorted(path.rglob("meta.csv"))
    if not hits:
        raise FileNotFoundError("meta.csv not found (expected personal_test/meta.csv inside the zip)")
    return hits[0].parent, tmp


def load_meta(folder):
    meta = pd.read_csv(folder / "meta.csv")
    missing = [c for c in PERSONAL_REQUIRED if c not in meta.columns]
    if missing:
        raise ValueError(f"meta.csv is missing columns: {missing}")
    if "n_ingredients" not in meta.columns or meta["n_ingredients"].isna().any():
        calc = meta["ingredients"].map(count_ingredients)
        meta["n_ingredients"] = calc if "n_ingredients" not in meta.columns else meta["n_ingredients"].fillna(calc)
    meta["region_label"] = meta["region_label"].astype(str).str.strip().str.title()
    return meta


def run_personal(path, model_path=None, out_dir=REPO_ROOT / "outputs" / "personal", verbose=True):
    bundle = load_bundle(str(model_path) if model_path else None)
    labels, merge = bundle["labels"], bundle["merge"]
    folder, tmp = open_personal(path)
    try:
        meta = load_meta(folder)
        meta["region_label"] = meta["region_label"].replace(merge)
        bad = sorted(set(meta["region_label"]) - set(labels))
        if bad:
            raise ValueError(f"region_label values not in the model's classes {labels}: {bad}")
        paths = [folder / "images" / f for f in meta["image_file"]]
        absent = [str(p) for p in paths if not p.exists()]
        if absent:
            raise FileNotFoundError(f"missing image files: {absent[:5]}")
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        # headline model through the public entry point
        rows = []
        for (_, m), p in zip(meta.iterrows(), paths):
            r = predict_multimodal(p, make_text(m["dish_name"], m["ingredients"]),
                                   dict(course=m["course"], diet=m["diet"], total_min=m["total_time_min"],
                                        n_ingredients=m["n_ingredients"]),
                                   model_path=model_path)
            rows.append(dict(id=m["id"], dish=m["dish_name"], true=m["region_label"], pred=r["region"],
                             confidence=round(r["confidence"], 3)))
        pres = pd.DataFrame(rows)
        pres["correct"] = pres["true"] == pres["pred"]
        pres.to_csv(out_dir / "personal_predictions.csv", index=False)

        # every ablation model on the same personal features
        enc = get_encoders()
        frame = meta.rename(columns={"total_time_min": "total_min"})
        feats = {"image": enc.images(paths),
                 "text": enc.texts([make_text(a, b) for a, b in zip(meta["dish_name"], meta["ingredients"])]),
                 "tabular": bundle["tab"].transform(frame)}
        l2i = {r: i for i, r in enumerate(labels)}
        yp = meta["region_label"].map(l2i).values
        table = []
        per_model = pd.DataFrame({"id": meta["id"], "dish": meta["dish_name"], "true": meta["region_label"]})
        for name, (clf, mods) in bundle["models"].items():
            pp = clf.predict(np.hstack([feats[m] for m in mods]).astype("float32"))
            per_model[name] = [labels[int(i)] for i in pp]
            pub = bundle["public_test"].get("MLP: " + name, {})
            table.append(dict(model=name, public_test_macroF1=pub.get("macro_f1"), public_test_acc=pub.get("accuracy"),
                              personal_macroF1=round(f1_score(yp, pp, average="macro", labels=sorted(set(yp)),
                                                              zero_division=0), 3),
                              personal_acc=round(accuracy_score(yp, pp), 3)))
        if "baseline_b" in bundle:   # TF-IDF + LogReg text baseline on the same personal rows
            tfidf, lr_b = bundle["baseline_b"]
            pp = lr_b.predict(tfidf.transform([make_text(a, b) for a, b in zip(meta["dish_name"], meta["ingredients"])]))
            per_model["B: TF-IDF + LogReg (text only)"] = [labels[int(i)] for i in pp]
            pub = bundle["public_test"].get("B: TF-IDF + LogReg (text only)", {})
            table.append(dict(model="B: TF-IDF + LogReg (text only)", public_test_macroF1=pub.get("macro_f1"),
                              public_test_acc=pub.get("accuracy"),
                              personal_macroF1=round(f1_score(yp, pp, average="macro", labels=sorted(set(yp)),
                                                              zero_division=0), 3),
                              personal_acc=round(accuracy_score(yp, pp), 3)))
        per_model.to_csv(out_dir / "per_model_predictions.csv", index=False)   # one column per model
        gap = pd.DataFrame(table)
        gap["acc_gap"] = (gap["public_test_acc"] - gap["personal_acc"]).round(3)
        gap.to_csv(out_dir / "public_vs_personal.csv", index=False)
        summary = dict(n_samples=int(len(meta)), headline_model=DEFAULT_MODEL_NAME,
                       personal_accuracy=float(pres["correct"].mean()),
                       per_region_counts=meta["region_label"].value_counts().to_dict())
        (out_dir / "personal_summary.json").write_text(json.dumps(summary, indent=2))
        if verbose:
            print(pres.to_string(index=False))
            print(f"\npersonal accuracy ({DEFAULT_MODEL_NAME}): {summary['personal_accuracy']:.3f} on {len(meta)} dishes")
            print("\npublic vs personal:\n" + gap.to_string(index=False))
        return pres, gap
    finally:
        if tmp is not None:
            tmp.cleanup()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path", help="personal_test.zip or an unzipped personal_test/ folder")
    ap.add_argument("--model-path", default=None)
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "outputs" / "personal"))
    a = ap.parse_args()
    run_personal(a.path, a.model_path, a.out_dir)


if __name__ == "__main__":
    main()
