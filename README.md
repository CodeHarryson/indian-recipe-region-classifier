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

> **Commit `models/region_model.joblib` after training** so a clean clone can call `predict_multimodal()` without retraining.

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
Command line: `python predict_multimodal.py --image dish.jpg --name "Masala Dosa" --ingredients "rice, urad dal, potato" --course Breakfast --diet Vegetarian --total-min 45`

## 4. Upload / run harness (personal test set)
```bash
python -m recipe_region.personal validate personal_test/            # checks meta.csv, images, labels, count
python -m recipe_region.personal zip personal_test/ personal_test.zip
python -m recipe_region.harness personal_test.zip                    # a folder works too
```
The harness runs `predict_multimodal()` on every dish and writes `outputs/personal/`:
`personal_predictions.csv` (one row per dish), `public_vs_personal.csv` (every ablation model, public test macro F1
next to personal accuracy and gap), `personal_summary.json`. Zip format and consent notes: `personal_test/README.md`.

## Repo map
| path | what |
|---|---|
| `recipe_region/` | package: `data.py` (load + photo matching + region map), `features.py`, `train.py`, `predict.py`, `harness.py`, `personal.py` |
| `predict_multimodal.py` | root entry point and CLI |
| `notebooks/` | the Milestone 2 Colab notebook the package was refactored from |
| `personal_test/` | personal test set template (images/, meta.csv, README.md) |
| `tests/` | offline smoke tests |
| `docs/` | status, demo plan, personal test plan |

## Results so far (Milestone 2 run, 1,749 recipes, test split of 263)
| Model | Macro F1 | Accuracy |
|---|---|---|
| A: majority class | 0.119 | 0.422 |
| B: TF-IDF + LogReg (text only) | 0.735 | 0.787 |
| MLP: all three | 0.540 | 0.707 |
| MLP: drop image | 0.567 | 0.741 |
| MLP: drop text | 0.325 | 0.464 |
| MLP: drop tabular | 0.524 | 0.692 |

Personal-set results: see `outputs/personal/` once the set is collected (not yet).

## Known issues
- `models/region_model.joblib` is not committed yet. Train once (step 2) and commit it.
- The fusion MLP is below Baseline B (0.540 vs 0.735). Planned fix: add TF-IDF features to the fusion input, tune the MLP.
- Only 55% of CSV rows match a photo, so 1,749 of 4,466 recipes are usable. The matching is name-based (`data.py`).
- "Other" has only 24 recipes, so its scores are noisy. Merging it into a neighbor is an open team decision.
- The smoke test uses stand-in encoders (`RECIPE_FAKE_ENCODERS=1`). Never use that flag for reported numbers.
- Training takes a few minutes on a Colab T4 (image encoding dominates); CPU-only is slower.
