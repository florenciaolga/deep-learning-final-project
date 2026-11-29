"""Project-wide paths, class names and default training settings.

Every experiment is described by a small YAML file in configs/. A config can
inherit from another one with `base: <name>` and then override single values,
which is how the one-factor-at-a-time tuning groups (A-F) are defined.
"""
from pathlib import Path
import copy

import yaml

ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = ROOT / "Dataset"
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
CONFIG_DIR = ROOT / "configs"
APP_DIR = ROOT / "app"

# Freshness is ordinal: index 0 = freshest, index 2 = least fresh.
CLASS_NAMES = ["highly_fresh", "fresh", "not_fresh"]
CLASS_LABELS = ["Highly fresh", "Fresh", "Not fresh"]
NOT_FRESH = CLASS_NAMES.index("not_fresh")

# Default configuration from the proposal (Section III, Experiment Scenarios).
DEFAULTS = {
    "name": "default",
    "model": "baseline",            # baseline | resnet | mobilenet
    "optimizer": "adam",            # adam | adamw | sgd
    "lr": 1e-3,
    "weight_decay": 0.0,
    "momentum": 0.9,                # only used by SGD
    "batch_size": 32,
    "epochs": 30,
    "early_stopping_patience": None,  # None = train for all epochs
    "augmentation": "none",         # none | geo | geo_color
    "seed": 42,
    "img_size": 128,
}


def load_config(path_or_name, **overrides):
    """Load a YAML config (by path or by name inside configs/), resolving `base:`."""
    p = Path(path_or_name)
    # names like "D_mom0.0" contain a dot, so only .yaml/.yml count as a file path
    if p.suffix.lower() not in (".yaml", ".yml"):
        p = CONFIG_DIR / f"{p.name}.yaml"
    with open(p, "r", encoding="utf-8") as f:
        cfg_file = yaml.safe_load(f) or {}
    base = cfg_file.pop("base", None)
    cfg = load_config(base) if base else copy.deepcopy(DEFAULTS)
    cfg.update(cfg_file)
    cfg.update(overrides)
    cfg["name"] = cfg_file.get("name", overrides.get("name", p.stem))
    return cfg


def save_config(cfg, path):
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
