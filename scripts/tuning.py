"""One-factor-at-a-time tuning of the baseline CNN (proposal groups A-F).

Each run changes ONE setting from the default (Adam, lr 1e-3, batch 32, 30 epochs,
no augmentation). Runs shared between groups (e.g. the default is the
"1e-3" point of group A and the "Adam" point of group C) are trained only once.
The best value of each group is chosen by validation macro F1. The test set is
never touched here.

Run:  python scripts/tuning.py            (skips runs that already finished)
      python scripts/tuning.py --force    (re-runs everything)
Writes: results/tuning/<run>/..., results/tuning/tuning_summary.csv, best_per_group.json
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
from src.train import run_experiment
from src.utils import get_device, load_json, save_json

OUT = RESULTS_DIR / "tuning"

# group -> (variable name, [(value label, run name), ...])
GROUPS = {
    "A": ("learning rate", [("1e-2", "A_lr_1e-2"), ("1e-3", "default"), ("1e-4", "A_lr_1e-4")]),
    "B": ("batch size", [("16", "B_bs16"), ("32", "default"), ("64", "B_bs64")]),
    "C": ("optimizer", [("Adam", "default"), ("AdamW (wd 1e-4)", "C_adamw"), ("SGD (lr 1e-2, m 0.9)", "C_sgd")]),
    "D": ("SGD momentum", [("0.0", "D_mom0.0"), ("0.9", "C_sgd"), ("0.99", "D_mom0.99")]),
    "E": ("max epochs (+early stopping)", [("15", "E_ep15"), ("30", "E_ep30"), ("50", "E_ep50")]),
    "F": ("augmentation", [("none", "default"), ("geometric", "F_geo"), ("geometric + colour", "F_geo_color")]),
}


def all_runs():
    seen = []
    for _, (_, members) in GROUPS.items():
        for _, run in members:
            if run not in seen:
                seen.append(run)
    return seen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--only", nargs="*", help="run only these config names")
    ap.add_argument("--leakage-check", action="store_true",
                    help="train the default config on the image-level split (crops of one photo may be "
                         "in train AND val) to measure how much a naive split inflates the scores")
    args = ap.parse_args()
    if args.leakage_check:
        return leakage_check(args.force)

    device = get_device()
    print("device:", device)
    df, pre = load_splits(), load_preprocess()
    runs = args.only or all_runs()
    for i, name in enumerate(runs, 1):
        out = OUT / name
        if (out / "summary.json").exists() and not args.force:
            print(f"[{i}/{len(runs)}] {name}: already done, skipping")
            continue
        print(f"[{i}/{len(runs)}] {name}")
        cfg = load_config(name)
        run_experiment(cfg, df, pre, out, device)

    # ---- summary table
    rows = []
    for g, (var, members) in GROUPS.items():
        for value, run in members:
            p = OUT / run / "summary.json"
            if not p.exists():
                continue
            s = load_json(p)
            rows.append({
                "group": g, "variable": var, "value": value, "run": run,
                "val_macro_f1": s["val_macro_f1"], "val_accuracy": s["val_accuracy"],
                "val_not_fresh_recall": s["val_not_fresh_recall"], "val_loss": s["val_loss"],
                "best_epoch": s["best_epoch"], "epochs_run": s["epochs_run"],
                "stopped_early": s["stopped_early"], "diverged": s["diverged"],
                "train_acc_at_best": s["train_accuracy_at_best"],
                "gap_train_minus_val_acc": s["gap_train_minus_val_acc_at_best"],
                "min_val_loss_epoch": s["min_val_loss_epoch"],
                "final_epoch_val_loss": s["final_epoch_val_loss"],
                "train_time_s": s["train_time_s"], "peak_gpu_memory_mb": s["peak_gpu_memory_mb"],
            })
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "tuning_summary.csv", index=False)
    print(table.round(4).to_string())

    best = {}
    for g, sub in table.groupby("group"):
        if len(sub) < len(GROUPS[g][1]):
            continue
        # highest val macro F1; ties broken by higher not-fresh recall, then lower val loss
        r = sub.sort_values(["val_macro_f1", "val_not_fresh_recall", "val_loss"],
                            ascending=[False, False, True]).iloc[0]
        best[g] = {"variable": r.variable, "value": r.value, "run": r.run,
                   "val_macro_f1": r.val_macro_f1, "val_not_fresh_recall": r.val_not_fresh_recall}
    save_json(best, OUT / "best_per_group.json")
    print(best)
    plot_groups(table)


def leakage_check(force=False):
    """Same default config, two different splits. Each run is scored on its own
    validation set; the image-level split lets crops of the same photo appear in
    both train and val, so a higher score there is optimism caused by leakage."""
    from src.config import DATA_DIR
    device = get_device()
    pre = load_preprocess()
    naive = pd.read_csv(DATA_DIR / "splits_image_level.csv")
    out = OUT / "leakage_check_image_level_split"
    if force or not (out / "summary.json").exists():
        cfg = load_config("default", name="leakage_check_image_level_split")
        run_experiment(cfg, naive, pre, out, device, save_weights=False)
    a, b = load_json(OUT / "default" / "summary.json"), load_json(out / "summary.json")
    res = {k: {"photo_grouped_split": a[k], "image_level_split": b[k], "difference": b[k] - a[k]}
           for k in ("val_macro_f1", "val_accuracy", "val_not_fresh_recall")}
    save_json(res, OUT / "leakage_check.json")
    print(res)


def plot_groups(table):
    fig, axes = plt.subplots(1, len(GROUPS), figsize=(4 * len(GROUPS), 3.8), sharey=True)
    for ax, (g, (var, members)) in zip(axes, GROUPS.items()):
        sub = table[table.group == g]
        x = range(len(sub))
        ax.bar([i - 0.2 for i in x], sub.val_macro_f1, 0.4, label="val macro F1")
        ax.bar([i + 0.2 for i in x], sub.val_not_fresh_recall, 0.4, label="val not-fresh recall")
        ax.set_xticks(list(x), sub.value, rotation=20, fontsize=8)
        ax.set_title(f"{g}: {var}", fontsize=10)
        ax.set_ylim(0, 1)
        ax.grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=8, loc="lower left")
    fig.suptitle("Baseline CNN tuning (validation set)")
    fig.tight_layout()
    fig.savefig(OUT / "tuning_groups.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
