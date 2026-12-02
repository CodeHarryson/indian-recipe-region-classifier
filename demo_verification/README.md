# Demo / verification set (17 labeled dishes)

CIS 4397 Final Project. Photos assembled and owned by CodeHarryson (`image_source`, `photo_owner` in `meta.csv`).

**Purpose:** reference photos for the live demo. The model matches an input photo against these 17 images
(`recipe_region/lookup.py`), then reads that dish's recipe details from `meta.csv` and runs `predict_multimodal()`.
Mix: North 4, South 3, East 4, West 4, Other 2.

**Not the assignment's personal test set.** The assignment asks for 10-20 samples the team collects itself. These are
clean, styled photos, so they are not a distribution-shift test. Report results from this set separately.

## Contents
```
demo_verification/
  images/01_butter_chicken_murgh_makhani.jpg ... 17_tandoori_paneer_pasta.jpg   (re-encoded JPEG, metadata removed)
  meta.csv     id, image_file, dish_name, ingredients, course, diet, total_time_min, n_ingredients,
               region_label, label_source, image_source, photo_owner
  README.md
```

## How the rows were made
- `region_label`: from each dish's documented origin (`label_source`), set before running the model.
  Fusion dishes (paneer pizza, tandoori pasta) are labelled Other, as the dataset does.
- `ingredients`, `total_time_min`: typical-recipe estimates written for this set, not copied from the training data.
- `course`, `diet`: the dataset's own words (including the spelling "Non Vegeterian").

## Use
```bash
python -m recipe_region.personal validate demo_verification/
python predict_multimodal.py --image demo_verification/images/07_masala_dosa.jpg --lookup demo_verification
python -m recipe_region.harness demo_verification/      # whole set; results go to outputs/personal/
```
The lookup recognises these same photos, even if re-sized, cropped or recompressed. A different photo of the same dish
usually does not reach the 0.90 similarity threshold and gets no match; give the recipe details yourself then.
`region_label` is returned only as `reference_label` for comparison; it is never given to the model.
Because the recipe details come from the matched row, a correct prediction here shows the pipeline works end to end,
not that the model generalises.
