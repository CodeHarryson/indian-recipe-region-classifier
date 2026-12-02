"""Feature extraction: tabular featurizer and frozen image/text encoders.

Set RECIPE_FAKE_ENCODERS=1 to swap CLIP/MiniLM for cheap deterministic stand-ins. That is only for
the offline smoke test (tests/); never use it for reported results.
"""
import hashlib
import os
import re

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import CLIP_NAME, TEXT_ENCODER_NAME


# ---------------------------------------------------------------- tabular ----
def parse_minutes(s):
    """'Total in 40 M', '1 H 20 M', '2 Hrs' -> minutes (NaN if unreadable)."""
    s = str(s).lower()
    h = re.search(r"(\d+)\s*h", s)
    m = re.search(r"(\d+)\s*m", s)
    if not h and not m:
        n = re.search(r"(\d+)", s)
        return float(n.group(1)) if n else np.nan
    return (int(h.group(1)) * 60 if h else 0) + (int(m.group(1)) if m else 0)


def count_ingredients(s):
    return len([x for x in re.split(r"[,;\n]", str(s)) if x.strip()]) if isinstance(s, str) else 0


def make_text(name, ingredients):
    """Text modality: 'dish name. ingredient list', lower-cased."""
    return f"{'' if name is None else name}. {'' if ingredients is None else ingredients}".lower()


class TabularFeaturizer:
    """Scaled numeric columns + one-hot course/diet. Fit on the training split only."""
    NUM = ["total_min", "n_ingredients"]
    CAT = ["course", "diet"]

    def fit(self, df):
        num = df[self.NUM].apply(pd.to_numeric, errors="coerce")
        # plain floats, not a pandas Series: the saved model must load under any pandas version (Colab ships pandas 2.x)
        self.med_ = {k: float(v) for k, v in num.median().fillna(0.0).items()}
        self.scaler_ = StandardScaler().fit(num.fillna(self.med_))
        self.ohe_ = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(df[self.CAT].astype(str))
        return self

    def transform(self, df):
        num = df[self.NUM].apply(pd.to_numeric, errors="coerce").fillna(self.med_)
        a = self.scaler_.transform(num)
        b = self.ohe_.transform(df[self.CAT].astype(str))
        return np.hstack([a, b]).astype("float32")


# --------------------------------------------------------------- encoders ----
def _unit(v):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-8)


def _word_vec(word, dim):
    seed = int(hashlib.md5(word.encode()).hexdigest()[:8], 16)
    return np.random.default_rng(seed).standard_normal(dim)


class Encoders:
    """Frozen CLIP (images) and MiniLM (text). Models load lazily on first use."""

    def __init__(self, device=None):
        self.fake = os.environ.get("RECIPE_FAKE_ENCODERS") == "1"
        self.device = device
        self._clip = self._proc = self._st = None

    def _get_device(self):
        if self.device is None:
            import torch
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        return self.device

    # images
    @staticmethod
    def _open(x):
        try:
            return (x if isinstance(x, Image.Image) else Image.open(x)).convert("RGB")
        except Exception:
            return Image.new("RGB", (224, 224))   # unreadable file -> blank image

    def images(self, items, batch=64):
        items = list(items)
        if self.fake:
            out = []
            for x in items:
                a = np.asarray(self._open(x).resize((4, 4)), dtype="float32").ravel() / 255.0
                out.append(np.tile(a, 11)[:512])
            return _unit(np.array(out, dtype="float32")).astype("float32")
        import torch
        from transformers import CLIPModel, CLIPProcessor
        if self._clip is None:
            dev = self._get_device()
            self._clip = CLIPModel.from_pretrained(CLIP_NAME).to(dev).eval()
            self._proc = CLIPProcessor.from_pretrained(CLIP_NAME)
        out = []
        for i in range(0, len(items), batch):
            ims = [self._open(p) for p in items[i:i + batch]]
            with torch.no_grad():
                f = self._clip.get_image_features(**self._proc(images=ims, return_tensors="pt").to(self.device))
                if not torch.is_tensor(f):   # newer transformers return an output object
                    f = f.image_embeds if getattr(f, "image_embeds", None) is not None else f.pooler_output
            out.append(torch.nn.functional.normalize(f, dim=-1).cpu().numpy())
        return np.vstack(out).astype("float32")

    # text
    def texts(self, texts, batch=128):
        texts = [str(t).lower() for t in texts]
        if self.fake:
            out = []
            for t in texts:
                ws = re.findall(r"[a-z0-9]+", t) or ["_"]
                out.append(sum(_word_vec(w, 384) for w in ws))
            return _unit(np.array(out)).astype("float32")
        from sentence_transformers import SentenceTransformer
        if self._st is None:
            self._st = SentenceTransformer(TEXT_ENCODER_NAME, device=self._get_device())
        return self._st.encode(texts, batch_size=batch, normalize_embeddings=True,
                               show_progress_bar=len(texts) > 200).astype("float32")


_ENC = None


def get_encoders():
    global _ENC
    if _ENC is None:
        _ENC = Encoders()
    return _ENC
