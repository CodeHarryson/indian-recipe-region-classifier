# What region of India is this dish from?

CIS 4397 Final Project: multimodal ML with our own data.
Team: Zeina, Perry Takyi, Abdul, Nico, Harrison.

The model predicts a dish's region (North, South, East, West, Other) from three kinds of data:
- **Image**: the dish photo, encoded by frozen CLIP ViT-B/32 (512 numbers)
- **Text**: dish name + ingredients, encoded by frozen MiniLM (384 numbers)
- **Tabular**: course, diet, total minutes, ingredient count (scaled and one-hot)

These are concatenated (late fusion) and fed to a small MLP. Baselines and a modality ablation are trained on the same split.
Dataset: [5000 Indian Cuisines Dataset (with images)](https://www.kaggle.com/datasets/campusx/5000-indian-cuisines-datasetwith-images), CampusX, CC0.

## Setup
Python 3.10 or newer.
```bash
git clone https://github.com/CodeHarryson/indian-recipe-region-classifier.git
cd indian-recipe-region-classifier
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```
The first run downloads CLIP and MiniLM from Hugging Face (about 650 MB). A GPU is optional: CPU works, GPU only makes the one-time image encoding faster.

## 1. Check the install (no downloads, about 2 seconds)
```bash
pip install pytest
python -m pytest -q tests
```
This runs the whole pipeline (train, save, predict, personal harness, zip validator) on tiny synthetic data with stand-in encoders. It checks the plumbing only; it says nothing about accuracy.

## 2. Train on the real data
```bash
python -m recipe_region.train --kaggle            # downloads the dataset (needs a free Kaggle login)
# or, with a local copy:
python -m recipe_region.train --data-dir /path/to/dataset
# merge a tiny region into another one if the team decides to:
python -m recipe_region.train --kaggle --merge Other=East
```
Writes `models/region_model.joblib` (all six ablation models + featurizer) and, under `outputs/`:
`results_all.csv`, `results_test.csv` (baselines + ablation), `confusion_matrix.csv`, `classification_report.txt`,
`confident_errors.csv`, `summary.json`. Kaggle login: set `KAGGLE_USERNAME` / `KAGGLE_KEY` or run `kagglehub.login()` once.
Encoded features are cached in `cache/`, so reruns are fast.

The Kaggle dataset is public; in our test `kagglehub` downloaded it without a login. `models/region_model.joblib` (13 MB)
is committed so a clean clone can call `predict_multimodal()` without retraining. Training on CPU takes about 5 minutes.
Robustness checks used in the report: `python scripts/data_audit.py` and `python scripts/robustness.py`.

## 3. `predict_multimodal()`
```python
from recipe_region import predict_multimodal   # or: from predict_multimodal import predict_multimodal

predict_multimodal(
    image="dish.jpg",                                   # path or PIL image
    text="masala dosa. rice, urad dal, potato, onion",  # "dish name. ingredients"
    tabular={"course": "Breakfast", "diet": "Vegetarian", "total_min": 45, "n_ingredients": 8},
)
# {'region': 'South', 'confidence': 0.83, 'probabilities': {'South': 0.83, 'North': 0.09, ...}}
```
Options: `modalities=["text", "tabular"]` uses the matching ablation model; `model_name=` picks a model by name.
Command line: `python predict_multimodal.py --image dish.jpg --name "Masala Dosa" --ingredients "rice, urad dal, potato" --course "South Indian Breakfast" --diet Vegetarian --total-min 45`
(add `--modalities text tabular` to use the model trained without the photo).

The trained model is committed, so after `pip install -r requirements.txt` this works from a clean clone without training.

## 4. Upload / run harness (personal test set)
```bash
python -m recipe_region.personal validate personal_test/            # checks meta.csv, images, labels, count
python -m recipe_region.personal zip personal_test/ personal_test.zip
python -m recipe_region.harness personal_test.zip                    # a folder works too
```
The harness runs `predict_multimodal()` on every dish and writes `outputs/personal/`:
`personal_predictions.csv` (one row per dish), `public_vs_personal.csv` (every ablation model and Baseline B: public test macro F1 and accuracy
next to personal macro F1, accuracy and gap), `personal_summary.json`. Zip format and consent notes: `personal_test/README.md`.

## Demo in Google Colab
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/CodeHarryson/indian-recipe-region-classifier/blob/demo-data/notebooks/demo_colab.ipynb)

`notebooks/demo_colab.ipynb` clones this repo (test photos included), installs the two packages Colab lacks, then
runs `predict_multimodal()` and the harness with the photos shown inline. Run the two setup cells a few minutes early
(encoder download about 650 MB). After the PR is merged,
change `demo-data` to `main` in the link. `notebooks/demo_final.ipynb` is the same demo for a local install.

## 5. Verify on another machine (teammate checklist, about 10 minutes)
```bash
git clone https://github.com/CodeHarryson/indian-recipe-region-classifier.git
cd indian-recipe-region-classifier
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt pytest
python -m pytest -q tests                              # expect: 4 passed
python predict_multimodal.py --image <any food photo> --name "Masala Dosa" --ingredients "rice, urad dal, potato" --course "South Indian Breakfast" --diet Vegetarian --total-min 45
python -m recipe_region.harness personal_test.zip      # once the personal set exists
```
Expected: the prediction prints a region, confidence and five probabilities. Report OS, Python version and the output
in `docs/STATUS.md`. Optional full retrain: `python -m recipe_region.train --kaggle` should reproduce `outputs/results_test.csv`.

## 6. Demo lookup (`demo_verification/`)
`demo_verification/` holds 17 labeled reference photos (4 North, 3 South, 4 East, 4 West, 2 Other) with a `meta.csv` of recipe
details. `recipe_region/lookup.py` matches an input photo to the closest reference photo with CLIP (cosine similarity,
threshold 0.90), reads that row's name, ingredients, course, diet and time, and passes them to `predict_multimodal()`:
```bash
python predict_multimodal.py --image demo_verification/images/07_masala_dosa.jpg --lookup demo_verification
```
```python
from recipe_region.lookup import predict_with_lookup
predict_with_lookup("photo.jpg")   # {'matched': True, 'dish': 'Masala Dosa', 'similarity': 1.0, 'reference_label': 'South', 'prediction': {...}}
```
It recognises the same photo (re-sized, cropped and recompressed copies scored at least 0.91; different dishes at most 0.88).
A different photo of the same dish usually gets `matched: False`. The row's `region_label` is only returned as
`reference_label`; the model never sees it. This is a demo set, not the personal test set.

## Repo map
| path | what |
|---|---|
| `recipe_region/` | package: `data.py` (load + photo matching + region map), `features.py`, `train.py`, `predict.py`, `harness.py`, `personal.py` |
| `predict_multimodal.py` | root entry point and CLI |
| `notebooks/` | the Milestone 2 Colab notebook the package was refactored from |
| `personal_test/` | personal test set template (images/, meta.csv, README.md) |
| `tests/` | offline smoke tests |
| `scripts/` | `data_audit.py` (filter counts), `robustness.py` (5-split ablation, leakage check) |
| `models/`, `outputs/` | trained model bundle and every result file used in the report |
| `demo_verification/` | 17 labeled reference photos + meta.csv for the demo lookup |
| `docs/` | status, demo plan, personal test plan |

## Results (final run, 1,735 usable recipes, seed-42 test split of 261)
Every number comes from `outputs/` (committed). The 5-split column is `scripts/robustness.py` (seeds 42, 0, 1, 2, 3).

| Model | Macro F1 | Accuracy | Macro F1, mean of 5 splits |
|---|---|---|---|
| A: majority class | 0.119 | 0.421 | |
| B: TF-IDF + LogReg (text only) | 0.614 | 0.793 | 0.651 ± 0.044 |
| Tabular only (LogReg) | 0.334 | 0.429 | |
| MLP: all three | 0.530 | 0.713 | 0.523 ± 0.020 |
| MLP: drop image | 0.582 | 0.751 | 0.575 ± 0.047 |
| MLP: drop text | 0.337 | 0.471 | 0.353 ± 0.032 |
| MLP: drop tabular | 0.616 | 0.716 | 0.573 ± 0.059 |
| MLP: image only | 0.274 | 0.391 | 0.293 ± 0.016 |
| MLP: text only | 0.604 | 0.736 | 0.585 ± 0.044 |

Text carries the signal, the photo lowers the fusion score, and Baseline B beats every MLP.
The Milestone 2 numbers (1,749 recipes, B = 0.735) came from a non-deterministic photo match; see Known issues.

Data reduction (`python scripts/data_audit.py`, writes `outputs/data_audit.json`):
4,466 rows → −929 no region (874 plain "Indian") → −1,567 no matching photo → −235 duplicate photo → **1,735 usable**
(South 734, North 526, West 306, East 145, Other 24).

External-set results (13 restaurant-website photos, not team photos): `outputs/personal/`. Fusion MLP 0.308 accuracy
(macro F1 0.333), text-only MLP 0.154, Baseline B 0.846 (macro F1 0.811). Our menu-style ingredient text is much
shorter than the training text (median 11 vs. 75 words), which is the likely cause (`outputs/personal/text_shift.json`).

## Known issues
- **The test set is not self-collected.** `personal_test/` holds 13 photos from Aga's Restaurant's website (Houston),
  disclosed in `personal_test/README.md`; the photos are in `personal_test/images/`, credited to the restaurant
  with each source page in `meta.csv`. External results: fusion 0.308 accuracy, Baseline B 0.846 (`outputs/personal/`).
- Fixed: photo matching broke ties in Python's random set order, so the usable count changed per run (1,744-1,755).
  It is now deterministic (1,735). Milestone 2 numbers (1,749 recipes) are not reproducible for that reason.
- Photo matching tries the file at the expected position first and accepts it at 3-of-5 shared name words, so some
  recipes get a neighbour's photo (example: Jamun Bhog rice matched to a Kalakand photo). Only 55% of rows match at all.
- Leakage: 41% of dish names contain a place word ("Bengali", "Mumbai style") and 193 recipes have a course such as
  "South Indian Breakfast". Removing place words lowers Baseline B from 0.651 to 0.607 macro F1 (5-split mean).
- "Other" has 24 recipes (4 in test); every model scores 0 F1 on it.
- The fusion MLP is below Baseline B. Not fixed (adding TF-IDF to the fusion input is future work).
- `models/region_model.joblib` needs scikit-learn 1.9.1 (pinned in requirements.txt) to load.
- The dataset's diet label is spelled "Non Vegeterian"; personal rows must use that spelling or the value is "unknown".
- The smoke test uses stand-in encoders (`RECIPE_FAKE_ENCODERS=1`). Never use that flag for reported numbers.
- On Windows, set `PYTHONIOENCODING=utf-8` if a script fails printing non-ASCII dish names.
