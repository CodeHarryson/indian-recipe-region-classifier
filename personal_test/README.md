# Personal test set: Indian dish region classifier

CIS 4397 Final Project, Team: Zeina, Perry Takyi, Abdul, Nico, Harrison.

**Status: TEMPLATE. Replace every `TODO` below once the photos are collected, then delete this line.**

## What is in this zip
```
personal_test/
  images/dish_01.jpg ... dish_NN.jpg   (10-20 photos, one dish per photo)
  meta.csv                             one row per photo
  README.md                            this file
```
No audio and no photos of people are included, so the audio and face-data consent rules do not apply.

## meta.csv columns
| column | meaning |
|---|---|
| `id` | 1, 2, 3 ... |
| `image_file` | file name inside `images/` |
| `dish_name` | name of the dish as the cook or menu calls it |
| `ingredients` | comma-separated ingredient list, written by us from the cook or the menu (not copied from the Kaggle dataset) |
| `course` | use the same labels as the public dataset (Breakfast, Lunch, Dinner, Snack, Dessert ... see `outputs/summary.json`) |
| `diet` | use the same labels as the public dataset (Vegetarian, Non Vegetarian ... see `outputs/summary.json`) |
| `total_time_min` | total time in minutes (estimate from the cook or recipe) |
| `n_ingredients` | count of items in `ingredients` (filled in automatically if left blank) |
| `region_label` | `North`, `South`, `East`, `West` or `Other`, decided from the menu or the recipe source |

## How it was collected
- Who took the photos: TODO (names of members, one or two photos each).
- Where: TODO (home-cooked dishes, local restaurants, a school event).
- Device and lighting: TODO (phone model, indoor or outdoor, flash or not). Deliberately varied so we can discuss distribution shift.
- Dates: TODO.
- How region labels were assigned: TODO (menu section, the cook's stated origin, or the recipe source we followed). Fusion or ambiguous dishes are labelled `Other`.
- Collection cap respected: no more than 20 samples.

## Consent and privacy notes
- Every photo shows food only. No faces, hands, name tags, screens, receipts or other identifying details are in frame. TODO: confirm for every photo.
- Photos taken at restaurants were taken at our own table. No other diners are visible. TODO: confirm.
- Dishes cooked by a family member or friend: they agreed to the dish being photographed and described. TODO: list who agreed.
- Photo metadata (EXIF, including GPS location) was removed before zipping. TODO: confirm.
- Nothing was scraped or copied from another person's account or website.
- The data is used only for this class project and is shared only with the instructor and the course staff.
