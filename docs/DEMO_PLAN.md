# In-class demo (8 minutes; Dec 2, 2026)

Roles as of Dec 2 (Perry and Harrison swapped): Harrison runs the live demo, Perry opens and closes.
Speaker notes in the final deck have the script, timings and answers to 15 likely questions.

| Core time | Who | What |
|---|---|---|
| 0:00-0:45 | Perry, then everyone | Opening; each member: name, contribution, what they present |
| 0:45-1:45 | Zeina | Problem, region labels, usable vs. unusable recipes (4,466 -> 1,735) |
| 1:45-2:45 | Abdul | Model and ablation: text carries the signal, fusion below the TF-IDF baseline |
| 2:45-3:05 | Nico | External test set: 13 Aga's Restaurant website photos (**not taken by the team**; say this) |
| 3:05-4:05 | Harrison | **Live demo** in Google Colab (below) |
| 4:05-4:30 | Nico | Error analysis |
| 4:30-5:00 | Perry | Distribution shift and conclusion |

For the full 8 minutes add: data slide (Zeina, +0:30), "why text wins" (Abdul, +0:45), and notebook sections 3-5 in the
demo (Harrison, about +1:45).

## Live demo (Harrison)
Notebook: `notebooks/demo_colab.ipynb`
([open in Colab](https://colab.research.google.com/github/CodeHarryson/indian-recipe-region-classifier/blob/demo-data/notebooks/demo_colab.ipynb);
use `main` instead of `demo-data` once the PR is merged and the branch deleted).

Before class (10 minutes early): run "Setup 1/2" (first line should show the latest commit) and "Setup 2/2"
(prints "encoders ready"). If it says RESTART NEEDED: Runtime > Restart session, then run Setup 1/2 again.

Live, one cell at a time:
1. The 13 restaurant photos with the labels set before running the model.
2. Chicken 65 (true South): all three modalities, photo only, text only -> all South.
3. Daal Makhani (true North): fusion says West; photo only says North.
4. Harness on the whole set: fusion 0.308 accuracy vs. TF-IDF baseline 0.846.
5. Optional: Harrison's 17-photo verification set and the photo lookup (a demo set, not the personal test set).

## Backup if Colab or the Wi-Fi fails
- On Perry's laptop: `final_deliverables/Start Demo.bat` runs the same predictions offline (Enter = next step).
- Pre-run notebook with all outputs: `final_deliverables/demo_final_executed.ipynb`.
- Screenshots on the deck's last slide.
