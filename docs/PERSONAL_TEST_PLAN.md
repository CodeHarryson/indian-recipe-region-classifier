# Personal test set plan (10-20 dishes)

Keep it to 17 or fewer so there is room to retake a bad photo. The public data is imbalanced, so we sample
the regions roughly evenly instead of copying that imbalance. Vary lighting and phone on purpose: that is the
distribution shift we are going to analyze.

| Region | Target | Easy-to-find dishes |
|---|---|---|
| North | 4 | butter chicken, rajma chawal, chole bhature, palak paneer, dal makhani |
| South | 4 | masala dosa, idli sambar, bisi bele bath, chicken chettinad, avial |
| East | 3 | macher jhol (fish curry), litti chokha, aloo posto, mishti doi |
| West | 4 | pav bhaji, dhokla, vada pav, misal pav, goan fish curry |
| Other | 2 | fusion dishes (for example paneer pizza, tandoori pasta) |

Rules for each sample
1. One dish per photo, food only, no people or faces in frame.
2. Write the ingredient list yourself from the cook or the menu.
3. Pick `region_label` from the menu or recipe source, not from what the model says.
4. Use the dataset's own `course` and `diet` words (see `outputs/summary.json` after training).
5. Strip EXIF before saving. On a Mac: `exiftool -all= *.jpg` (or export from Preview with location off).

Who collects what: assign 3 or 4 dishes per member so nobody carries the whole set (TODO: fill names).
Check before zipping:  `python -m recipe_region.personal validate personal_test/`
Build the zip:         `python -m recipe_region.personal zip personal_test/ personal_test.zip`
