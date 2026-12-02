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

## Personal test data
- BLOCKED: 0 of 10-20 photos collected. Plan with an Aga's order list and the remaining regions: `docs/PERSONAL_TEST_PLAN.md`.
- COMPLETE: template, consent README (its TODO lines must be filled by the people who took the photos), validator, zip builder.

## Report and presentation
- COMPLETE: report (5 pages) and final slides with speaker notes, built from `outputs/`. The personal-results parts say PENDING until the harness has run; rebuild them after the run.
- INCOMPLETE: individual contributions on the team slide (each member must confirm their own line).

## After the photos exist
```bash
python -m recipe_region.personal validate personal_test/
python -m recipe_region.personal zip personal_test/ personal_test.zip
python -m recipe_region.harness personal_test.zip
```
Then commit `personal_test/` and `outputs/personal/`, and rebuild the report and slides.
