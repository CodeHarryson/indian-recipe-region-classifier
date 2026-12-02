"""Root-level entry point so `from predict_multimodal import predict_multimodal` works from a clean clone.

CLI example:
    python predict_multimodal.py --image dish.jpg --name "Masala Dosa" \
        --ingredients "rice, urad dal, potato, onion, mustard seeds, curry leaves" \
        --course "South Indian Breakfast" --diet Vegetarian --total-min 45
    add --modalities text tabular   (or image, or text) to compare with an ablation model
"""
import argparse
import json

from recipe_region.predict import predict_multimodal
from recipe_region.features import count_ingredients, make_text

__all__ = ["predict_multimodal"]

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--ingredients", required=True)
    ap.add_argument("--course", default="unknown")
    ap.add_argument("--diet", default="unknown")
    ap.add_argument("--total-min", type=float, default=None)
    ap.add_argument("--modalities", nargs="+", choices=["image", "text", "tabular"], default=None,
                    help="use the ablation model trained on exactly these modalities, e.g. --modalities text tabular")
    ap.add_argument("--model-path", default=None)
    a = ap.parse_args()
    out = predict_multimodal(a.image, make_text(a.name, a.ingredients),
                             dict(course=a.course, diet=a.diet, total_min=a.total_min,
                                  n_ingredients=count_ingredients(a.ingredients)),
                             modalities=a.modalities, model_path=a.model_path)
    print(json.dumps(out, indent=2))
