# External test set: restaurant website photos (substitute for a personal set)

CIS 4397 Final Project, Team: Zeina, Perry Takyi, Abdul, Nico, Harrison.

## Disclosure
**These photos were NOT taken by the team.** The assignment asks for 10-20 samples we collect ourselves; we did not
have time to photograph our own dishes, so this set uses 9 photos published on the menu pages of Aga's Restaurant,
Houston (agasrestaurant.com, menus read and photos downloaded on Dec 1, 2026). The page each photo came from is in
`meta.csv` (`image_source`). We use the set only to test the model on photos from a different source than the
training data, and we report it as an external restaurant-photo test, not as personal data.

## What is in this zip
```
personal_test/
  images/01_daal_makhani.jpg ... 13_gobi_manchurian.jpg   9 photos, named by dish, one dish each (re-encoded, max 1024 px; metadata removed)
  meta.csv                             one row per photo
  README.md                            this file
```
The photos belong to Aga's Restaurant. They are included only to evaluate this class project, credited here and with
the source page of each photo in `meta.csv`.

## How the rows were made
- `dish_name`: as written on the menu.
- `ingredients`: written by us from the menu description; where the menu gives none (e.g. Mohanthal) it is our
  estimate of a typical recipe. Restaurant ingredient lists are estimates in every case.
- `course`, `diet`: chosen from the public dataset's own vocabulary (e.g. "Main Course", "Non Vegeterian").
- `total_time_min`: our estimate of a typical recipe time (the menu gives none).
- `region_label`: decided **before** running the model, from the menu text when it states an origin (Daal Makhani
  "Traditional North Indian", Aloo Choley "from Punjab, India", Chicken Handi "A North Indian classic") or from the dish's well-documented origin (Butter Chicken: Delhi; Chicken 65: Chennai;
  Mohanthal: Gujarat). Indo-Chinese dishes are labelled Other, as the dataset does. Column
  `label_source` records which.
- Pakistani dishes on the menu (karahis, nihari, paya) were skipped: they belong to none of our five labels.

Regions: North 5, South 1, West 1, Other 2, East 0. The set is unbalanced because the restaurant is mostly North Indian /
Pakistani; South and West have one dish each and East has none, so their scores rest on single examples.
With 9 photos the set is one short of the assignment's 10 to 20; `recipe_region.personal validate` reports that.

## Privacy
Food only. No people appear in any photo. Paneer Makhani (number 03) was removed because its photo showed the restaurant's logo.
Gajar Halwa (07), Rasmalai (09) and Bhel Puri Chaat (10) were removed by the team before the final run; the numbering keeps the gaps.
