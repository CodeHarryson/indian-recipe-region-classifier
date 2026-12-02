# Personal test set plan (10-20 dishes)

**Status (Dec 1, 2026): no team photos were taken. A disclosed substitute of 13 Aga's Restaurant website photos is in
`personal_test/` (see its README). If team photos are taken later, replace the images and meta.csv rows and rerun.**

## Rules (the professor checks these)
1. **We take every photo ourselves**, of food we ordered or cooked. No images from menus, websites or apps.
2. One dish per photo, food only: no faces, hands, receipts, screens or other diners.
3. `region_label` comes from the menu text or the recipe source, **written down before running the model**.
4. Ingredients are written by us from the menu description or the cook. Restaurant lists are estimates; say so in the README.
5. `course` and `diet` must use the dataset's own words (below), or the model sees them as unknown.
6. Strip location data: on iPhone tap *Options > Location off* when sharing; on Android use *Remove location data*;
   or on Windows right-click > Properties > Details > *Remove Properties and Personal Information*.
7. Vary phones, lighting and plates on purpose; write down the conditions per photo (we analyze them as distribution shift).

Dataset vocabulary (from `outputs/summary.json`):
- `course`: Lunch, Dinner, Side Dish, Main Course, Snack, Appetizer, Dessert, South Indian Breakfast, North Indian Breakfast, Indian Breakfast, One Pot Dish
- `diet`: Vegetarian, **Non Vegeterian** (the dataset's spelling), Eggetarian, High Protein Vegetarian, High Protein Non Vegetarian, Vegan, Gluten Free

## Target mix (about 16 dishes)
Region balance matters more than count: with only North dishes, macro F1 means nothing.

| Region | Target | Where |
|---|---|---|
| North | 4 | Aga's (list below) |
| South | 4 | Aga's Chicken 65 + a South Indian restaurant or home: masala dosa, idli sambar, medu vada, bisi bele bath, Chettinad chicken |
| East | 3 | home cooking: macher jhol (fish curry), aloo posto, litti chokha, mishti doi, cholar dal |
| West | 4 | home or a Gujarati/Mumbai street-food place: pav bhaji, dhokla, vada pav, misal pav, thepla, Goan fish curry |
| Other | 1-2 | Aga's Paneer Chili (Indo-Chinese), or a fusion dish (paneer pizza, tandoori pasta) |

Avoid Aga's Pakistani dishes (karahis, Shinwari, Peshawari, nihari, paya, haleem): they are not one of our
five Indian regions, so they have no correct label.

## Aga's Restaurant order list (Houston menu, read Dec 1, 2026)
Only dishes whose region the menu states, or whose origin is well documented. Ingredient lists come from the
menu description plus our estimate; confirm against the actual dish when it arrives.

| dish_name | region_label | label source | course | diet | ingredients (estimate, from the menu text) |
|---|---|---|---|---|---|
| Daal Makhani | North | menu: "Traditional North Indian recipe" | Main Course | Vegetarian | black lentils, kidney beans, butter, cream, tomato, ginger, garlic, spices |
| Aloo Choley Masala | North | menu: "A special treat from Punjab, India" | Main Course | Vegetarian | chickpeas, potato, onion, tomato, ginger, garlic, chole masala |
| Paneer Makhani | North | menu: "A North Indian classic" | Main Course | Vegetarian | paneer, tomato, cream, butter, sugar, spices |
| Chicken Handi | North | menu: "A North Indian classic" | Main Course | Non Vegeterian | chicken, butter, onion, tomato, spices |
| Butter Chicken (Makhani) | North | Delhi/Punjabi dish (Moti Mahal, Delhi) | Main Course | Non Vegeterian | chicken, tomato, cream, butter, herbs, spices |
| Chicken 65 | South | Chennai dish (Buhari Hotel) | Appetizer | Non Vegeterian | boneless chicken, chili, curry leaves, ginger, garlic, yogurt, rice flour, spices |
| Paneer Chili | Other | Indo-Chinese (dataset maps Indo Chinese to Other) | Appetizer | Vegetarian | paneer, jalapeno, onion, green chili, soy sauce |

## Who collects what (fill in names)
| Member | Dishes |
|---|---|
| Zeina | TODO |
| Perry Takyi | TODO |
| Abdul | TODO |
| Nico | TODO |
| Harrison | TODO |

## Steps once the photos exist (about 10 minutes)
1. Save photos as `personal_test/images/01_<dish_name>.jpg ...` (location data removed).
2. Fill `personal_test/meta.csv` (one row per photo; columns in `personal_test/README.md`).
3. Replace every `TODO` in `personal_test/README.md` (who, where, device, lighting, dates, label source, consent).
4. Run:
   ```bash
   python -m recipe_region.personal validate personal_test/
   python -m recipe_region.personal zip personal_test/ personal_test.zip
   python -m recipe_region.harness personal_test.zip
   ```
5. Commit `personal_test/` and `outputs/personal/`; rebuild the report and slides (see `docs/STATUS.md`).
