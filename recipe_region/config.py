"""Shared constants for the Indian recipe region classifier."""
from pathlib import Path

SEED = 42
REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = REPO_ROOT / "models" / "region_model.joblib"
DEFAULT_MODEL_NAME = "All three (image+text+tabular)"

KAGGLE_SLUG = "campusx/5000-indian-cuisines-datasetwith-images"  # verify against the Kaggle URL

REGIONS = ["North", "South", "East", "West", "Other"]

# "Indian" with no region is dropped (we cannot know the region).
REGION_KEYWORDS = {
    "North": ["north indian", "punjabi", "kashmiri", "mughlai", "uttar pradesh", "awadhi", "lucknowi",
              "himachal", "haryana", "uttarakhand", "delhi", "pahadi"],
    "South": ["south indian", "tamil", "kerala", "andhra", "karnataka", "chettinad", "telangana",
              "hyderabadi", "mangalorean", "udupi", "malabar"],
    "East": ["bengali", "odisha", "oriya", "bihari", "assamese", "jharkhand", "north east", "northeast",
             "sikkim", "manipuri", "nagaland", "tripura", "mizo"],
    "West": ["gujarati", "maharashtrian", "goan", "malvani", "konkan", "rajasthani", "parsi", "sindhi", "kutchi"],
    "Other": ["continental", "fusion", "chinese", "italian", "mexican", "thai", "asian", "american",
              "european", "mediterranean", "middle eastern", "french", "greek"],
}

ABLATION = {
    "All three (image+text+tabular)": ["image", "text", "tabular"],
    "Drop image": ["text", "tabular"],
    "Drop text": ["image", "tabular"],
    "Drop tabular": ["image", "text"],
    "Image only": ["image"],
    "Text only": ["text"],
}

CLIP_NAME = "openai/clip-vit-base-patch32"
TEXT_ENCODER_NAME = "all-MiniLM-L6-v2"

# Columns required in personal_test/meta.csv (n_ingredients is optional; computed if missing).
PERSONAL_REQUIRED = ["id", "image_file", "dish_name", "ingredients", "course", "diet",
                     "total_time_min", "region_label"]
