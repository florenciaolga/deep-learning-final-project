"""Evaluate each final model on the TEST set exactly once, measure computational
cost and robustness, pick the model to deploy, and copy it into app/.

The deployed model is chosen with VALIDATION results only (proposal Section V):
highest validation macro F1; models within 0.01 of the best count as tied and the
tie is broken by validation not-fresh recall, then by the smaller model.

Run:  python scripts/test_final.py           (refuses to re-test a model already tested)
      python scripts/test_final.py --force   (only if you really need to re-run)
Writes: results/final/<model>/test_metrics.json, confusion_matrix.png, per_species.csv,
        predictions.csv, misclassified/, robustness.csv
        results/final/comparison.csv, robustness_all.csv, selected_model.json
        app/model.pt, app/models.py, app/preprocess.json
"""
import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch

from src.config import APP_DIR, DATA_DIR, RESULTS_DIR
from src.data import load_preprocess, load_splits
from src.evaluate import (cost_profile, evaluate_split, load_checkpoint, robustness_eval,
                          save_perturbation_examples)
from src.models import MODEL_DISPLAY_NAMES
from src.utils import get_device, load_json, save_json

OUT = RESULTS_DIR / "final"
MODELS = ["baseline", "resnet", "mobilenet"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    device = get_device()
    df, pre = load_splits(), load_preprocess()
    test_df = df[df.split == "test"]
    rows, robust = [], []
    for m in MODELS:
        d = OUT / m
        if not (d / "best.pt").exists():
            print(f"{m}: not trained yet, skipping")
            continue
        model, ckpt = load_checkpoint(d / "best.pt", device)
        summary = load_json(d / "summary.json")
        if (d / "test_metrics.json").exists() and not args.force:
            print(f"{m}: already tested once -> reusing saved test results (use --force to redo)")
            res = load_json(d / "test_metrics.json")
        else:
            print(f"{m}: evaluating on the test set ...")
            metrics, _ = evaluate_split(model, test_df, pre, device, d, f"{MODEL_DISPLAY_NAMES[m]} - test set")
            cost = cost_profile(model, pre, device)
            rob = robustness_eval(model, test_df, pre, device)
            rob.to_csv(d / "robustness.csv", index=False)
            res = {"test": metrics, "cost": cost}
            save_json(res, d / "test_metrics.json")
        rob = pd.read_csv(d / "robustness.csv").assign(model=m)
        robust.append(rob)
        t, c = res["test"], res["cost"]
        rows.append({
            "model": m, "display_name": MODEL_DISPLAY_NAMES[m],
            "params": c["params"], "model_size_mb": c["model_size_mb"],
            "train_time_s": summary["train_time_s"], "epochs_run": summary["epochs_run"],
            "best_epoch": summary["best_epoch"], "peak_train_gpu_memory_mb": summary["peak_gpu_memory_mb"],
            "val_macro_f1": summary["val_macro_f1"], "val_not_fresh_recall": summary["val_not_fresh_recall"],
            "val_accuracy": summary["val_accuracy"],
            "test_accuracy": t["accuracy"], "test_macro_f1": t["macro_f1"],
            "test_not_fresh_recall": t["not_fresh_recall"],
            "test_precision_not_fresh": t["precision_not_fresh"],
            "test_errors_adjacent": t["errors_adjacent"], "test_errors_extreme": t["errors_extreme"],
            "test_not_fresh_missed": t["not_fresh_predicted_as_fresh_or_better"],
            "cpu_ms_per_image": c["cpu_ms_per_image"], "gpu_ms_per_image": c.get("gpu_ms_per_image"),
            "gpu_peak_inference_memory_mb": c.get("gpu_peak_inference_memory_mb"),
        })
    comp = pd.DataFrame(rows)
    comp.to_csv(OUT / "comparison.csv", index=False)
    print(comp.round(4).T.to_string())
    if robust:
        rob_all = pd.concat(robust)
        rob_all.to_csv(OUT / "robustness_all.csv", index=False)
        plot_robustness(rob_all)
        save_perturbation_examples(test_df, OUT / "perturbation_examples.png")
    plot_comparison(comp)

    # ---- choose the deployment model using validation results only
    best_f1 = comp.val_macro_f1.max()
    cand = comp[comp.val_macro_f1 >= best_f1 - 0.01]
    chosen = cand.sort_values(["val_not_fresh_recall", "params"], ascending=[False, True]).iloc[0]
    sel = {"model": chosen.model, "rule": "highest val macro F1; within 0.01 -> higher val not-fresh recall -> fewer params",
           "val_macro_f1": chosen.val_macro_f1, "val_not_fresh_recall": chosen.val_not_fresh_recall,
           "candidates_within_0.01": cand.model.tolist()}
    save_json(sel, OUT / "selected_model.json")
    print("Selected for deployment:", sel)

    # ---- copy into app/
    APP_DIR.mkdir(exist_ok=True)
    ckpt = torch.load(OUT / chosen.model / "best.pt", map_location="cpu", weights_only=False)
    torch.save({"model_name": ckpt["model_name"], "state_dict": ckpt["state_dict"]}, APP_DIR / "model.pt")
    shutil.copy(ROOT / "src" / "models.py", APP_DIR / "models.py")
    shutil.copy(DATA_DIR / "preprocess.json", APP_DIR / "preprocess.json")
    print("Copied model.pt, models.py and preprocess.json into app/")


def plot_comparison(comp):
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    x = range(len(comp))
    for k, (col, lab) in enumerate([("test_accuracy", "accuracy"), ("test_macro_f1", "macro F1"),
                                    ("test_not_fresh_recall", "not-fresh recall")]):
        ax[0].bar([i + (k - 1) * 0.27 for i in x], comp[col], 0.27, label=lab)
    ax[0].set_xticks(list(x), comp.display_name)
    ax[0].set_ylim(0, 1)
    ax[0].legend(fontsize=8)
    ax[0].set_title("Test performance")
    ax[1].bar(x, comp.params / 1e6, color="#7f7f7f")
    ax[1].set_xticks(list(x), comp.display_name)
    ax[1].set_title("Parameters (millions)")
    ax[2].bar([i - 0.2 for i in x], comp.cpu_ms_per_image, 0.4, label="CPU")
    if comp.gpu_ms_per_image.notna().all():
        ax[2].bar([i + 0.2 for i in x], comp.gpu_ms_per_image, 0.4, label="GPU")
    ax[2].set_xticks(list(x), comp.display_name)
    ax[2].set_title("Inference time per image (ms, batch 1)")
    ax[2].legend()
    fig.tight_layout()
    fig.savefig(OUT / "model_comparison.png", dpi=130)
    plt.close(fig)


def plot_robustness(rob):
    piv = rob.pivot(index="perturbation", columns="model", values="macro_f1")
    piv = piv.reindex(rob.perturbation.unique())
    ax = piv.plot.barh(figsize=(8, 5))
    ax.set_xlabel("test macro F1")
    ax.set_xlim(0, 1)
    ax.set_title("Robustness: test macro F1 under image changes")
    ax.invert_yaxis()
    plt.tight_layout()
    plt.savefig(OUT / "robustness.png", dpi=130)
    plt.close()


if __name__ == "__main__":
    main()
