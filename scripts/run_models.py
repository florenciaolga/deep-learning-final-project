"""Combine the best value of each tuning group into one final configuration and
train all three architectures with it (same split, input size and seed).

Combination rule (needed because some groups depend on each other):
  * optimizer            <- best of group C
      - if SGD wins:     lr 1e-2 and the best momentum of group D
      - if Adam/AdamW:   the best learning rate of group A (tuned with Adam)
  * batch size           <- best of group B
  * max epochs + early stopping <- best of group E
  * augmentation         <- best of group F

Run:  python scripts/run_models.py [--models baseline resnet mobilenet] [--force]
Writes: configs/final_<model>.yaml, results/final/<model>/...
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import CONFIG_DIR, DEFAULTS, RESULTS_DIR, load_config, save_config
from src.data import load_preprocess, load_splits
from src.train import run_experiment
from src.utils import get_device, load_json, save_json

TUNING = RESULTS_DIR / "tuning"
OUT = RESULTS_DIR / "final"
MODELS = ["baseline", "resnet", "mobilenet"]


def run_cfg(run):
    return load_config(TUNING / run / "config.yaml")


def final_settings():
    best = load_json(TUNING / "best_per_group.json")
    cfg = dict(DEFAULTS)
    c = run_cfg(best["C"]["run"])
    cfg["optimizer"] = c["optimizer"]
    cfg["weight_decay"] = c["weight_decay"]
    if c["optimizer"] == "sgd":
        d = run_cfg(best["D"]["run"])
        cfg["lr"], cfg["momentum"] = d["lr"], d["momentum"]
    else:
        cfg["lr"] = run_cfg(best["A"]["run"])["lr"]
    cfg["batch_size"] = run_cfg(best["B"]["run"])["batch_size"]
    e = run_cfg(best["E"]["run"])
    cfg["epochs"], cfg["early_stopping_patience"] = e["epochs"], e["early_stopping_patience"]
    cfg["augmentation"] = run_cfg(best["F"]["run"])["augmentation"]
    choice = {g: f"{v['variable']} = {v['value']} (val macro F1 {v['val_macro_f1']:.4f})" for g, v in best.items()}
    return cfg, choice


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=MODELS)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    base, choice = final_settings()
    print("Chosen per group:", *choice.items(), sep="\n  ")
    OUT.mkdir(parents=True, exist_ok=True)
    save_json({"per_group_choice": choice, "final_config": base}, OUT / "final_config.json")

    device = get_device()
    df, pre = load_splits(), load_preprocess()
    for m in args.models:
        cfg = dict(base, model=m, name=f"final_{m}")
        save_config(cfg, CONFIG_DIR / f"final_{m}.yaml")
        out = OUT / m
        if (out / "summary.json").exists() and not args.force:
            print(f"{m}: already trained, skipping")
            continue
        print(f"Training {m} ...")
        run_experiment(cfg, df, pre, out, device)


if __name__ == "__main__":
    main()
