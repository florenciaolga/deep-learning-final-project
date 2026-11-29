"""Dataset class, preprocessing and augmentation.

Preprocessing (proposal Section II):
  * resize to 128x128,
  * scale to [0, 1] and standardise each RGB channel with the TRAINING-set mean/std,
  * augmentation on the training set only. Two options are compared in group F:
      - "geo":       random crop (80-100% of the area), horizontal flip, rotation +-15 deg
      - "geo_color": the same + mild colour jitter (brightness/contrast/saturation 0.2, hue 0.02)
"""
import json

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from .config import DATA_DIR, ROOT

_IMAGE_CACHE = {}


def load_image(rel_path):
    """Open an image once and keep it in memory (the whole dataset is ~0.5 GB)."""
    img = _IMAGE_CACHE.get(rel_path)
    if img is None:
        with Image.open(ROOT / rel_path) as im:
            img = im.convert("RGB")
        _IMAGE_CACHE[rel_path] = img
    return img


def load_splits():
    return pd.read_csv(DATA_DIR / "splits.csv")


def load_preprocess():
    with open(DATA_DIR / "preprocess.json", "r", encoding="utf-8") as f:
        return json.load(f)


def build_transform(augmentation, mean, std, size=128):
    normalise = [T.ToTensor(), T.Normalize(mean, std)]
    if augmentation == "none":
        return T.Compose([T.Resize((size, size)), *normalise])
    geo = [
        T.RandomRotation(15),
        T.RandomResizedCrop(size, scale=(0.8, 1.0), ratio=(0.9, 1.1)),
        T.RandomHorizontalFlip(),
    ]
    if augmentation == "geo":
        return T.Compose([*geo, *normalise])
    if augmentation == "geo_color":
        jitter = T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02)
        return T.Compose([*geo, jitter, *normalise])
    raise ValueError(f"Unknown augmentation: {augmentation}")


def eval_transform(pre, size=None):
    """Resize + normalise only. `size` is the model's input size (cfg["img_size"]);
    if omitted, the project default from preprocess.json (128) is used."""
    return build_transform("none", pre["mean"], pre["std"], size or pre["img_size"])


class FishEyeDataset(Dataset):
    """Returns (image tensor, freshness label, row index).

    `perturb` is an optional PIL->PIL function applied before the transform; it is
    only used for the robustness test (blur, darkness, JPEG compression, ...).
    """

    def __init__(self, df, transform, perturb=None):
        self.df = df.reset_index(drop=True)
        self.transform = transform
        self.perturb = perturb

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        img = load_image(row["filepath"])
        if self.perturb is not None:
            img = self.perturb(img)
        return self.transform(img), int(row["label"]), i


def make_loader(df, transform, batch_size, shuffle, seed=42, perturb=None):
    # num_workers=0: images are cached in RAM, and worker processes are slow to
    # start on Windows, so loading in the main process is fastest here.
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(
        FishEyeDataset(df, transform, perturb),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        generator=g if shuffle else None,
        pin_memory=torch.cuda.is_available(),
    )
