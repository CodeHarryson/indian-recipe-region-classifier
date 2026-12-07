# Test set: 9 restaurant menu photos and 3 photos supplied by a teammate

CIS 4397 Final Project, Team: Zeina, Perry Takyi, Abdul, Nico, Harrison.

## Disclosure
The set has 12 photos from two sources.

- **9 menu photos from Aga's Restaurant, Houston** (ids 1-13, gaps in the numbering). The team visited the restaurant and
  used its menu; the photo files are the restaurant's own menu photos, published on agasrestaurant.com (downloaded on
  Dec 1, 2026). **The team did not take these photos.** The page each photo came from is in `meta.csv` (`image_source`).
- **3 photos supplied by a teammate** (ids 14-16: butter chicken with naan and rice, Malwani chicken curry, chicken tikka
  masala), reported by the team as taken by a teammate who is a professional photographer. We were not given the camera
  originals: the files are 736 px wide with no camera metadata (no EXIF), and the metadata of the Malwani chicken curry
  file tags it as AI-generated media. We kept the files as supplied and record this here, so a reader can judge how
  personal this part of the set is.

We use the set to test the model on photos from a different source than the training data.

## What is in this zip
```
personal_test/
  images/01_daal_makhani.jpg ... 16_chicken_tikka_masala.jpg   12 photos, named by dish, one dish each (menu photos re-encoded, max 1024 px, metadata removed; ids 14-16 as supplied)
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

Regions: North 7, West 2, Other 2, South 1, East 0. The set is unbalanced because the restaurant is mostly North Indian /
Pakistani; South has one dish and East has none, so their scores rest on single examples.
The set has 12 samples, inside the assignment's 10 to 20 (`recipe_region.personal validate` passes).

## Privacy
Food only. No people appear in any photo. Paneer Makhani (number 03) was removed because its photo showed the restaurant's logo.
Gajar Halwa (07), Rasmalai (09) and Bhel Puri Chaat (10) were removed by the team before the final run; the numbering keeps the gaps.
