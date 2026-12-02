# What region of India is this dish from?

CIS 4397 Final Project: multimodal ML with our own data.
Team: Zeina, Perry Takyi, Abdul, Nico, Harrison.

The model predicts a dish's region (North, South, East, West, Other) from three kinds of data:
- **Image**: the dish photo, encoded by frozen CLIP ViT-B/32 (512 numbers)
- **Text**: dish name + ingredients, encoded by frozen MiniLM (384 numbers)
- **Tabular**: course, diet, total minutes, ingredient count (scaled and one-hot)

These are concatenated (late fusion) and fed to a small MLP. Baselines and a modality ablation are trained on the same split.
Dataset: [5000 Indian Cuisines Dataset (with images)](https://www.kaggle.com/datasets/campusx/5000-indian-cuisines-datasetwith-images), CampusX, CC0.

## Quick start: run it from scratch (about 10 minutes)
The trained model is committed, so nothing needs training or a Kaggle account.
```bash
git clone https://github.com/CodeHarryson/indian-recipe-region-classifier.git
cd indian-recipe-region-classifier
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt                    # requirements.txt + pytest
python -m pytest -q tests                              # expect: 5 passed (offline, a few seconds)
python predict_multimodal.py --image personal_test/images/08_chicken_65.jpg --name "Chicken 65" \
    --ingredients "boneless chicken, red chili, curry leaves, ginger, garlic, yogurt, rice flour, spices" \
    --course Appetizer --diet "Non Vegeterian" --total-min 40
python -m recipe_region.harness personal_test/         # the whole test set; results in outputs/personal/
```
Python 3.10 or newer. The first prediction downloads CLIP and MiniLM from Hugging Face (about 650 MB). A GPU is optional.
The prediction prints a region, a confidence and five probabilities (Chicken 65: South, 0.908).
Or skip the install and use the [Colab notebook](#demo-in-google-colab).

## 1. Train on the real data (optional)
```bash
python -m recipe_region.train --kaggle            # downloads the public dataset with kagglehub (no login needed in our test)
python -m recipe_region.train --data-dir /path/to/dataset    # or use a local copy
```
Writes `models/region_model.joblib` (all six ablation models, Baseline B and the featurizer) and, under `outputs/`:
`results_all.csv`, `results_test.csv` (baselines + ablation), `confusion_matrix.csv`, `confusion_matrix_counts.csv`,
`classification_report.txt`, `confident_errors.csv`, `summary.json`. Encoded features are cached in `cache/`, so reruns
are fast; training on CPU takes about 5 minutes. A rerun reproduces the committed `outputs/results_test.csv` exactly.
Robustness checks used in the report: `python scripts/data_audit.py` and `python scripts/robustness.py`.

## 2. `predict_multimodal()`
```python
from predict_multimodal import predict_multimodal   # or: from recipe_region import predict_multimodal

predict_multimodal(
    image="dish.jpg",                                   # path or PIL image
    text="masala dosa. rice, urad dal, potato, onion",  # "dish name. ingredients"
    tabular={"course": "South Indian Breakfast", "diet": "Vegetarian", "total_min": 45, "n_ingredients": 4},
)
# {'region': 'South', 'confidence': ..., 'probabilities': {'North': ..., 'South': ..., ...}}
```
Options: `modalities=["text", "tabular"]` uses the matching ablation model; `model_name=` picks a model by name.
On the command line add `--modalities text tabular` (or `image`, or `text`) to compare with an ablation model.
Use the dataset's own `course` and `diet` words (see `outputs/summary.json`), including its spelling "Non Vegeterian".

## 3. Upload / run harness (test set)
```bash
python -m recipe_region.personal validate personal_test/            # checks meta.csv, images, labels, count
python -m recipe_region.personal zip personal_test/ personal_test.zip
python -m recipe_region.harness personal_test.zip                    # a folder works too
```
The harness runs `predict_multimodal()` on every dish and writes `outputs/personal/`: `personal_predictions.csv`
(one row per dish), `per_model_predictions.csv` (every model's prediction per dish), `public_vs_personal.csv` (every
ablation model and Baseline B: public test macro F1 and accuracy next to test-set macro F1, accuracy and gap) and
`personal_summary.json`. Collection notes: `personal_test/README.md`.

## Demo in Google Colab
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/CodeHarryson/indian-recipe-region-classifier/blob/demo-data/notebooks/demo_colab.ipynb)

`notebooks/demo_colab.ipynb` clones this repo (test photos included), installs the two packages Colab lacks, then runs
`predict_multimodal()`, the photo lookup and the harness with the photos shown inline. Run the two setup cells a few
minutes early (encoder download about 650 MB). Once the `demo-data` pull request is merged, use `main` in the link.
`notebooks/demo_final.ipynb` is the same demo for a local install (run it from the repo with the `.venv` kernel).

## 4. Demo lookup (`demo_verification/`)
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
`reference_label`; the model never sees it. This is a demo set, not the personal test set. Results on the whole set:
`outputs/verification/`.

## Repo map
| path | what |
|---|---|
| `predict_multimodal.py` | root entry point and CLI |
| `recipe_region/` | package: `data.py` (load, photo matching, region map), `features.py`, `train.py`, `predict.py`, `harness.py` (upload/run harness), `personal.py` (validate + zip), `lookup.py` (demo photo lookup) |
| `models/region_model.joblib` | the trained model (scikit-learn 1.9.1) |
| `outputs/` | every result file used in the report: public split, `personal/` (test set), `verification/` (demo set) |
| `personal_test/` | the test set: 13 restaurant-website photos, `meta.csv`, collection README |
| `demo_verification/` | 17 labeled reference photos + `meta.csv` for the demo lookup |
| `notebooks/` | `demo_colab.ipynb` (Google Colab demo), `demo_final.ipynb` (same demo, local) |
| `scripts/` | `data_audit.py` (filter counts), `robustness.py` (5-split ablation, leakage check) |
| `tests/` | offline smoke tests (stand-in encoders, synthetic data) |

## Results (1,735 usable recipes, seed-42 test split of 261)
Every number comes from `outputs/`. The 5-split column is `scripts/robustness.py` (seeds 42, 0, 1, 2, 3).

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

Test-set results (13 restaurant-website photos, not team photos): `outputs/personal/`. Fusion MLP 0.308 accuracy
(macro F1 0.333), text-only MLP 0.154, Baseline B 0.846 (macro F1 0.811). Our menu-style ingredient text is much
shorter than the training text (median 11 vs. 75 words), which is the likely cause (`outputs/personal/text_shift.json`).

## Verification
- Tested from scratch: a fresh clone in a new virtual environment (Windows 11, Python 3.13) installs, passes the tests and
  predicts from the committed model; the Colab notebook runs end to end on Linux (Python 3.12, pandas 2.2).
- Retraining on the real data twice gives identical results.
- Across operating systems the CLIP image features differ in the last decimal places, so a borderline image-only
  prediction can flip: on Linux, Rasmalai's image-only prediction is South instead of North (image-only macro F1 on the
  test set 0.167 instead of 0.172; its accuracy and every other reported number are unchanged).

## Known issues
- **The test set is not self-collected.** `personal_test/` holds 13 photos from Aga's Restaurant's website (Houston),
  disclosed in `personal_test/README.md` and credited with each source page in `meta.csv`.
- Fixed: photo matching broke ties in Python's random set order, so the usable count changed per run (1,744-1,755).
  It is now deterministic (1,735). Milestone 2 numbers (1,749 recipes) are not reproducible for that reason.
- Fixed: the saved model stored a pandas object, so it failed to load under pandas 2.x (Colab). It now stores plain numbers.
- Photo matching tries the file at the expected position first and accepts it at 3-of-5 shared name words, so some
  recipes get a neighbour's photo (example: Jamun Bhog rice matched to a Kalakand photo). Only 55% of rows match at all.
- Leakage: 41% of dish names contain a place word ("Bengali", "Mumbai style") and 193 recipes have a course such as
  "South Indian Breakfast". Removing place words lowers Baseline B from 0.651 to 0.607 macro F1 (5-split mean).
- "Other" has 24 recipes (4 in test); every model scores 0 F1 on it.
- The fusion MLP is below Baseline B. Not fixed (adding TF-IDF to the fusion input is future work).
- `models/region_model.joblib` needs scikit-learn 1.9.1 (pinned in requirements.txt) to load.
- The smoke tests use stand-in encoders (`RECIPE_FAKE_ENCODERS=1`). Never use that flag for reported numbers.
- On Windows, set `PYTHONIOENCODING=utf-8` if a script fails printing non-ASCII dish names.
