"""Create the 70/15/15 split (stratified by the 24 species x freshness classes,
seed 42) and compute the training-set channel mean/std.

Duplicate handling (decided from the data check):
  * byte-identical copies inside the same class -> keep one copy, so the same
    picture can never be in both training and test;
  * byte-identical copies with DIFFERENT labels   -> drop all copies (label conflict).
Near-duplicates that cross splits are counted and reported as a leakage risk.

Run:  python scripts/make_split.py
Writes: data/splits.csv, data/preprocess.json, results/data_check/split_*.{csv,json}
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torchvision import transforms as T

from src.config import CLASS_LABELS, CLASS_NAMES, DATA_DIR, RESULTS_DIR
from src.data import load_image
from src.utils import save_json

SEED = 42
IMG_SIZE = 128
CHECK = RESULTS_DIR / "data_check"


def group_stratified_split(inv, fractions=(0.70, 0.15, 0.15)):
    """70/15/15 split done separately inside each of the 24 classes, assigning whole
    photos (groups of crops) so that no photo is shared between splits."""
    rng = np.random.default_rng(SEED)
    parts = []
    for _, cls in inv.groupby("strata", sort=True):
        sizes = cls.groupby("photo_id").size()
        photos = sizes.index.to_numpy().copy()
        rng.shuffle(photos)
        n, cum, assign = len(cls), 0, {}
        for p in photos:
            frac = cum / n
            assign[p] = "train" if frac < fractions[0] else ("val" if frac < fractions[0] + fractions[1] else "test")
            cum += sizes[p]
        parts.append(cls.assign(split=cls.photo_id.map(assign)))
    return pd.concat(parts).sort_values("filepath")


def main():
    inv = pd.read_csv(CHECK / "image_inventory.csv")
    n_total = len(inv)
    inv = inv[~inv.broken]
    n_broken = n_total - len(inv)

    # --- exact duplicates
    conflict_md5 = inv.groupby("md5").freshness.nunique()
    conflict_md5 = set(conflict_md5[conflict_md5 > 1].index)
    n_conflict = int(inv.md5.isin(conflict_md5).sum())
    inv = inv[~inv.md5.isin(conflict_md5)]
    before = len(inv)
    inv = inv.drop_duplicates("md5", keep="first")
    n_dupe_removed = before - len(inv)

    inv = inv.copy()
    inv["strata"] = inv.species + "|" + inv.freshness
    # Photo id from the file name: IMG_<date>_<time>[_<crop number>].jpg. Crops
    # with the same date+time were cut from ONE original photo (several fish in
    # one shot), so they share lighting/background and must stay in one split.
    name = inv.filepath.str.split("/").str[-1]
    inv["photo_id"] = name.str.extract(r"(IMG_\d{8}_\d+)")[0].fillna(name)
    inv["capture_date"] = name.str.extract(r"IMG_(\d{8})")[0]

    df = group_stratified_split(inv)
    cols = ["filepath", "species", "freshness", "label", "split", "photo_id", "capture_date", "md5", "dhash"]
    DATA_DIR.mkdir(exist_ok=True)
    df[cols].to_csv(DATA_DIR / "splits.csv", index=False)
    train = df[df.split == "train"]
    val = df[df.split == "val"]
    test = df[df.split == "test"]

    # Plain image-level stratified split (what the proposal first described),
    # kept ONLY for the leakage check experiment in tuning.py --leakage-check.
    tr, rest = train_test_split(inv, test_size=0.30, stratify=inv.strata, random_state=SEED)
    va, te = train_test_split(rest, test_size=0.50, stratify=rest.strata, random_state=SEED)
    naive = pd.concat([tr.assign(split="train"), va.assign(split="val"), te.assign(split="test")])
    naive[cols].sort_values("filepath").to_csv(DATA_DIR / "splits_image_level.csv", index=False)
    naive_shared = len(set(naive[naive.split == "train"].photo_id) & set(naive[naive.split != "train"].photo_id))

    # --- distribution table
    dist = df.pivot_table(index=["species", "freshness"], columns="split", values="filepath",
                          aggfunc="count", fill_value=0)[["train", "val", "test"]]
    dist.to_csv(CHECK / "split_distribution.csv")
    by_fresh = df.pivot_table(index="freshness", columns="split", values="filepath", aggfunc="count")[
        ["train", "val", "test"]].reindex(CLASS_NAMES)
    by_fresh.to_csv(CHECK / "split_by_freshness.csv")
    print(by_fresh)

    # --- leakage check with near-duplicates
    near = pd.read_csv(CHECK / "near_duplicates.csv")
    split_of = dict(zip(df.filepath, df.split))
    leak = {}
    if len(near):
        near["split_i"] = near.file_i.map(split_of)
        near["split_j"] = near.file_j.map(split_of)
        near = near.dropna(subset=["split_i", "split_j"])
        cross = near[near.split_i != near.split_j]
        for t in (2, 4, 6):
            c = cross[cross.hamming <= t]
            leak[f"cross_split_pairs_hamming<={t}"] = int(len(c))
            leak[f"test_images_with_train_neighbour_hamming<={t}"] = int(len(set(
                c[(c.split_i == "test") & (c.split_j == "train")].file_i) | set(
                c[(c.split_j == "test") & (c.split_i == "train")].file_j)))
        cross.to_csv(CHECK / "split_cross_near_duplicates.csv", index=False)

    # --- training-set channel statistics (after resizing to 128x128, in [0, 1])
    tf = T.Compose([T.Resize((IMG_SIZE, IMG_SIZE)), T.ToTensor()])
    s, s2, n = torch.zeros(3), torch.zeros(3), 0
    for f in train.filepath:
        x = tf(load_image(f))
        s += x.sum((1, 2))
        s2 += (x ** 2).sum((1, 2))
        n += x.shape[1] * x.shape[2]
    mean = s / n
    std = (s2 / n - mean ** 2).sqrt()
    pre = {
        "img_size": IMG_SIZE,
        "mean": [round(float(v), 5) for v in mean],
        "std": [round(float(v), 5) for v in std],
        "class_names": CLASS_NAMES,
        "class_labels": CLASS_LABELS,
        "seed": SEED,
        "stats_from": "training split only",
    }
    save_json(pre, DATA_DIR / "preprocess.json")

    report = {
        "files_in_dataset": n_total,
        "broken_removed": n_broken,
        "conflicting_label_duplicates_removed": n_conflict,
        "same_label_duplicate_copies_removed": n_dupe_removed,
        "images_used": int(len(df)),
        "unique_photos": int(df.photo_id.nunique()),
        "photos_with_multiple_crops": int((df.groupby("photo_id").size() > 1).sum()),
        "images_from_multi_crop_photos": int(df.groupby("photo_id").filepath.transform("size").gt(1).sum()),
        "max_crops_per_photo": int(df.groupby("photo_id").size().max()),
        "split_method": "stratified by 24 classes, whole photos assigned to one split",
        "photos_shared_between_train_and_val_or_test": int(len(set(train.photo_id) & set(pd.concat([val, test]).photo_id))),
        "image_level_split_would_share_photos": int(naive_shared),
        "train": int(len(train)), "val": int(len(val)), "test": int(len(test)),
        "train_fraction": round(len(train) / len(df), 4), "val_fraction": round(len(val) / len(df), 4),
        "test_fraction": round(len(test) / len(df), 4),
        "capture_dates_per_class": {f"{sp} | {fr}": sorted(g.capture_date.dropna().unique().tolist())
                                    for (sp, fr), g in df.groupby(["species", "freshness"])},
        "seed": SEED,
        "near_duplicate_leakage": leak,
        "train_mean": pre["mean"], "train_std": pre["std"],
    }
    save_json(report, CHECK / "split_report.json")
    print(report)


if __name__ == "__main__":
    main()
