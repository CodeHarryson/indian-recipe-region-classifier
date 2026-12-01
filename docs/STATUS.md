# Status (Dec 1, 2026)

## Complete
- Full pipeline run on the real CampusX data (1,749 usable recipes, 70/15/15 split), baselines and 6-way ablation with real numbers (Milestone 2 slides).
- Code repo: package, `predict_multimodal()`, upload/run harness, zip validator, README, requirements, smoke tests.
- Verified: smoke tests pass; real CLIP + MiniLM encoder path runs end to end on a small synthetic set (trained, saved, predicted).
- Personal test set: template, README with consent notes, collection plan, validator and zip builder.
- Report draft with the Milestone 2 numbers filled in.

## Left
1. Collect and label the 15 to 20 dishes; fill the `TODO` lines in `personal_test/README.md`; strip EXIF.
2. Re-run `python -m recipe_region.train --kaggle` on a machine with Kaggle access, commit `models/region_model.joblib` and `outputs/*.csv`.
3. Fix or at least try the fusion model (add TF-IDF to the input, tune the MLP); decide about the 24-recipe "Other" class.
4. Run the harness on the personal zip; paste the public vs. personal table and error analysis into the report.
5. Push to GitHub, paste the link in the submission, rehearse the demo.

## Blockers and risks
- **Personal photos do not exist yet.** Nothing else depends on this more.
- Fusion below Baseline B: if the fix does not work, the report presents it honestly as a finding (text dominates, photo adds little).
- Kaggle download needs a login; use a Drive copy via `--data-dir` if it fails in class.
- The repo has not been run from a clean clone on the real dataset, only with synthetic data.
