"""Offline end-to-end smoke test on synthetic data (fake encoders, no downloads).

Verifies the plumbing: train -> save bundle -> predict_multimodal -> personal harness -> zip validator.
It does NOT measure real accuracy; real numbers come from `python -m recipe_region.train --kaggle`.
"""
import os
os.environ["RECIPE_FAKE_ENCODERS"] = "1"

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from recipe_region import predict_multimodal
from recipe_region.harness import run_personal
from recipe_region.personal import make_zip, validate
from recipe_region.predict import load_bundle
from recipe_region.train import run_training

REGION_COLOR = {"North": (200, 80, 40), "South": (40, 160, 60), "East": (60, 60, 200),
                "West": (220, 200, 40), "Other": (150, 150, 150)}
REGION_WORDS = {"North": "paneer cream butter", "South": "coconut curry leaves tamarind",
                "East": "mustard fish panch phoron", "West": "besan jaggery peanuts", "Other": "pasta cheese basil"}


def _make(n_per, root, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    (root / "img").mkdir(exist_ok=True, parents=True)
    for region, col in REGION_COLOR.items():
        for i in range(n_per):
            p = root / "img" / f"{region}_{i}.jpg"
            arr = np.clip(np.array(col) + rng.integers(-20, 20, 3), 0, 255).astype("uint8")
            Image.new("RGB", (32, 32), tuple(int(x) for x in arr)).save(p)
            ings = f"{REGION_WORDS[region]}, salt, oil"
            rows.append(dict(name=f"{region} dish {i}", ingredients=ings, image_path=p, region=region,
                             course=rng.choice(["Lunch", "Dinner"]), diet=rng.choice(["Vegetarian", "Non Vegetarian"]),
                             total_min=float(rng.integers(10, 90)), n_ingredients=len(ings.split(",")),
                             text=f"{region} dish {i}. {ings}".lower()))
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    root = tmp_path_factory.mktemp("synth")
    d = _make(40, root)
    model = root / "model.joblib"
    res = run_training(d, model_path=model, out_dir=root / "out", cache_dir=root / "cache", verbose=False)
    return root, model, res, d


def test_training_outputs(trained):
    root, model, res, _ = trained
    assert model.exists()
    assert (root / "out" / "results_test.csv").exists()
    test = res[res.split == "test"].set_index("model")
    assert test.loc["MLP: All three (image+text+tabular)", "accuracy"] > test.loc["A: majority class", "accuracy"]
    assert len(load_bundle(str(model))["models"]) == 6


def test_predict_multimodal(trained):
    _, model, _, d = trained
    r = d.iloc[0]
    out = predict_multimodal(r["image_path"], r["text"], dict(course="Lunch", diet="Vegetarian", total_min=30,
                             n_ingredients=3), model_path=model)
    assert set(out) == {"region", "confidence", "probabilities"}
    assert abs(sum(out["probabilities"].values()) - 1) < 1e-5
    # PIL input, missing tabular keys, and a modality subset all work
    out2 = predict_multimodal(Image.open(r["image_path"]), r["text"], {}, modalities=["text", "tabular"], model_path=model)
    assert out2["region"] in out["probabilities"]
    with pytest.raises(ValueError):
        predict_multimodal(r["image_path"], r["text"], {}, modalities=["image", "text", "tabular", "x"], model_path=model)


def test_harness_and_zip(trained, tmp_path):
    root, model, _, d = trained
    pt = tmp_path / "personal_test"
    (pt / "images").mkdir(parents=True)
    rows = []
    for k, (_, r) in enumerate(d.groupby("region").head(3).iterrows()):
        f = f"dish_{k:02d}.jpg"
        Image.open(r["image_path"]).save(pt / "images" / f)
        rows.append(dict(id=k, image_file=f, dish_name=r["name"], ingredients=r["ingredients"], course="Lunch",
                         diet="Vegetarian", total_time_min=30, region_label=r["region"]))
    pd.DataFrame(rows).to_csv(pt / "meta.csv", index=False)
    (pt / "README.md").write_text("collection and consent notes")
    assert validate(pt) == []
    z = make_zip(pt, tmp_path / "personal_test.zip")
    pres, gap = run_personal(z, model_path=model, out_dir=tmp_path / "res", verbose=False)
    assert len(pres) == 15 and len(gap) == 7
    assert (tmp_path / "res" / "public_vs_personal.csv").exists()


def test_validator_catches_problems(tmp_path):
    (tmp_path / "images").mkdir()
    pd.DataFrame([dict(id=1, image_file="nope.jpg", dish_name="x", ingredients="a", course="Lunch", diet="Vegetarian",
                       total_time_min=5, region_label="Mars")]).to_csv(tmp_path / "meta.csv", index=False)
    probs = " ".join(validate(tmp_path))
    assert "image not found" in probs and "region_label" in probs and "README" in probs and "1 samples" in probs


def test_lookup_matches_same_photo_and_ignores_unknown(trained, tmp_path):
    from recipe_region.lookup import find_match, predict_with_lookup
    _, model, _, d = trained
    ref = tmp_path / "ref"
    (ref / "images").mkdir(parents=True)
    rows = []
    for k, (_, r) in enumerate(d.groupby("region").head(1).iterrows()):
        f = f"{k:02d}.jpg"
        Image.open(r["image_path"]).save(ref / "images" / f)
        rows.append(dict(id=k, image_file=f, dish_name=r["name"], ingredients=r["ingredients"], course="Lunch",
                         diet="Vegetarian", total_time_min=30, n_ingredients=3, region_label=r["region"]))
    pd.DataFrame(rows).to_csv(ref / "meta.csv", index=False)
    target = rows[2]
    got = find_match(ref / "images" / target["image_file"], ref, min_similarity=0.999)
    assert got["match"]["dish_name"] == target["dish_name"] and got["similarity"] >= 0.999
    out = predict_with_lookup(ref / "images" / target["image_file"], ref, min_similarity=0.999, model_path=model)
    assert out["matched"] and out["reference_label"] == target["region_label"]
    assert out["prediction"]["region"] in out["prediction"]["probabilities"]
    assert "region_label" not in out["details"]            # the label is never passed to the model
    unknown = tmp_path / "unknown.jpg"
    Image.new("RGB", (32, 32), (255, 0, 255)).save(unknown)
    assert predict_with_lookup(unknown, ref, min_similarity=0.999, model_path=model)["matched"] is False
