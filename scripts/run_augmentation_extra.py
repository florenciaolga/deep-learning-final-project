"""EXTRA EXPERIMENT (outside the proposal): does geometric augmentation fix the
overfitting of the larger models?

Background: all three final models share the settings tuned on the baseline CNN,
and tuning group F picked "no augmentation" because augmentation did not help the
baseline. Small ResNet and MobileNetV3-small then overfit within a few epochs
(train accuracy 95-99% while validation loss rose). This script retrains them
with ONE change, geometric augmentation (random crop 80-100%, horizontal flip,
rotation +-15 deg), and everything else identical to configs/final_<model>.yaml.
No colour jitter: colour is a freshness cue and jitter scored worst in group F.

The comparison is made on the VALIDATION set. Each augmented model is also
scored on the test set once, reported in a separate table; the main comparison
(results/final/comparison.csv) and the deployed app model are not changed.

Run:  python scripts/run_augmentation_extra.py                       (resnet + mobilenet)
      python scripts/run_augmentation_extra.py --models baseline     (add the baseline later)
      --force retrains, --force-test re-scores the test set (avoid: test once)
Needs: configs/extra_<model>_geo.yaml, results/final/<model>/ (the no-augmentation runs)
Writes: results/extra_augmentation/<model>/..., comparison.csv, comparison.png
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.config import RESULTS_DIR, load_config
from src.data import load_preprocess, load_splits
from src.evaluate import evaluate_split, load_checkpoint, robustness_eval
from src.models import MODEL_DISPLAY_NAMES
from src.train import run_experiment
from src.utils import get_device, load_json, save_json

OUT = RESULTS_DIR / "extra_augmentation"
FINAL = RESULTS_DIR / "final"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=["resnet", "mobilenet"])
    ap.add_argument("--force", action="store_true", help="retrain even if a run exists")
    ap.add_argument("--force-test", action="store_true", help="re-score the test set")
    args = ap.parse_args()

    device = get_device()
    df, pre = load_splits(), load_preprocess()
    test_df = df[df.split == "test"]

    for m in args.models:
        out = OUT / m
        if args.force or not (out / "summary.json").exists():
            cfg = load_config(f"extra_{m}_geo")
            print(f"Training {m} + geometric augmentation ...")
            run_experiment(cfg, df, pre, out, device)
        else:
            print(f"{m}: already trained, skipping")

        if args.force_test or not (out / "test_metrics.json").exists():
            print(f"{m}: scoring the test set once ...")
            model, _ = load_checkpoint(out / "best.pt", device)
            metrics, _ = evaluate_split(model, test_df, pre, device, out,
                                        f"{MODEL_DISPLAY_NAMES[m]} + geometric augmentation - test set")
            robustness_eval(model, test_df, pre, device).to_csv(out / "robustness.csv", index=False)
            save_json({"test": metrics}, out / "test_metrics.json")
        else:
            print(f"{m}: already tested once, reusing saved test results")

    build_comparison()


def _row(model, variant, run_dir):
    s = load_json(run_dir / "summary.json")
    t = load_json(run_dir / "test_metrics.json")["test"]
    return {
        "model": model, "display_name": MODEL_DISPLAY_NAMES[model], "augmentation": variant,
        "val_macro_f1": s["val_macro_f1"], "val_accuracy": s["val_accuracy"],
        "val_not_fresh_recall": s["val_not_fresh_recall"], "val_loss_at_best": s["val_loss"],
        "best_epoch": s["best_epoch"], "epochs_run": s["epochs_run"],
        "train_acc_at_best": s["train_accuracy_at_best"],
        "gap_train_minus_val_acc": s["gap_train_minus_val_acc_at_best"],
        "min_val_loss": s["min_val_loss"], "train_time_s": s["train_time_s"],
        "test_accuracy": t["accuracy"], "test_macro_f1": t["macro_f1"],
        "test_not_fresh_recall": t["not_fresh_recall"], "test_precision_not_fresh": t["precision_not_fresh"],
        "test_errors_adjacent": t["errors_adjacent"], "test_errors_extreme": t["errors_extreme"],
    }


def build_comparison():
    rows, done = [], []
    for m in ["baseline", "resnet", "mobilenet"]:
        aug_dir = OUT / m
        if not (aug_dir / "test_metrics.json").exists():
            continue
        rows.append(_row(m, "none (main result)", FINAL / m))
        rows.append(_row(m, "geometric", aug_dir))
        done.append(m)
    if not rows:
        return
    comp = pd.DataFrame(rows)
    comp.to_csv(OUT / "comparison.csv", index=False)
    print(comp.set_index(["display_name", "augmentation"]).round(4).T.to_string())

    # robustness, with vs without augmentation
    rob = []
    for m in done:
        rob.append(pd.read_csv(FINAL / m / "robustness.csv").assign(model=m, augmentation="none"))
        rob.append(pd.read_csv(OUT / m / "robustness.csv").assign(model=m, augmentation="geometric"))
    pd.concat(rob).to_csv(OUT / "robustness_comparison.csv", index=False)

    # figure: validation curves with vs without augmentation + bar summary
    fig, ax = plt.subplots(len(done), 3, figsize=(16, 3.8 * len(done)), squeeze=False)
    for i, m in enumerate(done):
        for variant, d, color in (("no aug", FINAL / m, "#d62728"), ("geometric aug", OUT / m, "#1f77b4")):
            h = pd.read_csv(d / "history.csv")
            ax[i, 0].plot(h.epoch, h.train_loss, ls="--", color=color)
            ax[i, 0].plot(h.epoch, h.val_loss, color=color, label=f"{variant} (dashed = train)")
            ax[i, 1].plot(h.epoch, h.train_accuracy, ls="--", color=color)
            ax[i, 1].plot(h.epoch, h.val_accuracy, color=color, label=variant)
            ax[i, 2].plot(h.epoch, h.val_macro_f1, color=color, label=variant)
        for a, t in zip(ax[i], ["loss", "accuracy (dashed = train)", "validation macro F1"]):
            a.set_title(f"{MODEL_DISPLAY_NAMES[m]}: {t}")
            a.set_xlabel("epoch")
            a.grid(alpha=0.3)
            a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "comparison.png", dpi=130)
    plt.close(fig)
    save_json({"note": "extra experiment outside the proposal; main comparison and app unchanged",
               "models": done}, OUT / "README.json")


if __name__ == "__main__":
    main()
