# Status (Dec 1, 2026, evening)

Labels: COMPLETE = done; VERIFIED = done and checked by running it; INCOMPLETE = not done; BLOCKED = waiting on the team.

## Code repo
- VERIFIED: full training on the real CampusX data (`python -m recipe_region.train --kaggle`, anonymous Kaggle download), 1,735 usable recipes, baselines + 6-way ablation; `models/region_model.joblib` and `outputs/*` committed.
- VERIFIED: determinism. Two full runs gave identical results after fixing the photo-match tie-break.
- VERIFIED: `predict_multimodal()` from Python and the CLI (`--modalities` too) on the trained model.
- VERIFIED: upload/run harness and zip validator end to end on the trained model (plumbing check with public images only; not reported).
- VERIFIED: clean clone of this branch into a new folder with a fresh virtual environment on the same laptop (Windows 11, Python 3.13): `pip install -r requirements.txt`, 4 smoke tests pass, `predict_multimodal.py` runs from the committed model without training.
- INCOMPLETE: verification on a second physical machine. A teammate should follow README section 5 and record the result here.
- COMPLETE: README (setup, commands, results, known issues), `scripts/data_audit.py`, `scripts/robustness.py`.

## Test data
- INCOMPLETE (requirement not met): no self-collected photos. Substitute: 13 photos from Aga's Restaurant's website, disclosed in `personal_test/README.md`; photos in `personal_test/images/`, credited, with source pages in `meta.csv`.
- VERIFIED: `personal_test.zip` validates; the harness ran on it (`outputs/personal/`): fusion 0.308 accuracy, Baseline B 0.846.

## Report and presentation
- COMPLETE: report (5 pages) and final slides with speaker notes, built from `outputs/`, including the external-set results and disclosure.
- INCOMPLETE: individual contributions on the team slide (each member must confirm their own line).

## GitHub
All changes are in PR #2 (branch `demo-data` -> `main`). Merge it before submitting so the GitHub link shows the final code.
