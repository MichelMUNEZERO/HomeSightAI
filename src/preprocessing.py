"""
HemoSight AI - shared preprocessing functions.

Used by:
  - notebooks/02_preprocessing.ipynb  (to build the processed dataset)
  - model training (later steps)
  - the API (step 7): a new photo MUST be prepared exactly like the training images.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split

IMG_SIZE = 224                 # standard input size for pretrained CNNs (ResNet, EfficientNet, MobileNet)
BACKGROUND = (0, 0, 0)         # transparent pixels in the raw PNGs already hide black RGB values
SEED = 42                      # fixed random seed -> the same split every time

# ImageNet statistics: pretrained models expect inputs normalized with these
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def to_rgb(img: Image.Image, background=BACKGROUND) -> Image.Image:
    """RGBA (transparent background) -> RGB on a solid background."""
    if img.mode in ("RGBA", "LA", "P"):
        img = img.convert("RGBA")
        canvas = Image.new("RGBA", img.size, background + (255,))
        return Image.alpha_composite(canvas, img).convert("RGB")
    return img.convert("RGB")


def pad_to_square(img: Image.Image, background=BACKGROUND) -> Image.Image:
    """Put the image in the centre of a square canvas WITHOUT stretching it.
    Conjunctiva crops are long thin crescents: stretching would distort their shape."""
    w, h = img.size
    side = max(w, h)
    canvas = Image.new("RGB", (side, side), background)
    canvas.paste(img, ((side - w) // 2, (side - h) // 2))
    return canvas


def preprocess_image(img: Image.Image, size: int = IMG_SIZE) -> Image.Image:
    """Full pipeline for ONE image: RGB on black -> pad to square -> resize to size x size."""
    img = pad_to_square(to_rgb(img))
    return img.resize((size, size), Image.Resampling.LANCZOS)


def tissue_mask(img_rgba: Image.Image) -> np.ndarray:
    """Boolean mask of real conjunctiva pixels (alpha > 0). Useful for colour features."""
    return np.array(img_rgba.convert("RGBA"))[..., 3] > 0


def group_split(meta: pd.DataFrame, val_size=0.15, test_size=0.15, seed=SEED) -> pd.DataFrame:
    """Split by GROUP (original photo), stratified by label.
    All images of one group land in the same split -> no data leakage."""
    groups = meta.groupby("group_id")["label"].first().reset_index()
    train_g, temp_g = train_test_split(
        groups, test_size=val_size + test_size, stratify=groups.label, random_state=seed)
    val_g, test_g = train_test_split(
        temp_g, test_size=test_size / (val_size + test_size), stratify=temp_g.label, random_state=seed)
    split_of = {**{g: "train" for g in train_g.group_id},
                **{g: "val" for g in val_g.group_id},
                **{g: "test" for g in test_g.group_id}}
    out = meta.copy()
    out["split"] = out.group_id.map(split_of)
    return out


def train_transforms(size: int = IMG_SIZE):
    """On-the-fly augmentation for TRAINING images only.
    Geometric changes only (+ very mild brightness): the COLOUR of the conjunctiva is the
    medical signal (pale = anaemic), so we must not change hue or saturation."""
    from torchvision import transforms as T
    return T.Compose([
        T.RandomHorizontalFlip(),
        T.RandomVerticalFlip(),
        T.RandomRotation(20, fill=0),
        T.RandomResizedCrop(size, scale=(0.85, 1.0), ratio=(0.9, 1.1)),
        T.ColorJitter(brightness=0.1),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def eval_transforms():
    """Validation / test / API: no randomness, only tensor + normalization."""
    from torchvision import transforms as T
    return T.Compose([T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])


def project_root() -> Path:
    """Find the project root whether we run from the root or from notebooks/."""
    here = Path.cwd().resolve()
    for p in (here, *here.parents):
        if (p / "src" / "preprocessing.py").exists():
            return p
    raise FileNotFoundError("Could not find the HemoSight AI project root")
