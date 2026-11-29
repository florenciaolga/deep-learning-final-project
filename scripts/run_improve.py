"""IMPROVEMENT EXPERIMENT (after the main results): can the three models get better?

Three stages, each chosen on VALIDATION macro F1 (ties -> lower val loss):

  Stage 1  baseline: more epochs.
           The final baseline was still improving at its last epoch (best 49 of 50).
           Candidates: 50 epochs (existing results/final/baseline), 100
           (configs/improve_baseline_ep100.yaml, patience 15).

  Stage 2  ResNet + MobileNet WITH geometric augmentation: learning rate.
           Candidates: 1e-4 (existing results/extra_augmentation/<model>),
           3e-4, 1e-3 (configs/improve_<model>_geo_lr*.yaml). 3e-5 was left out:
           1e-4 already learns slowly, so a smaller rate is unlikely to win.

  Stage 3  all three models: input resolution.
           The winner of stage 1/2 for each model is retrained at 224 px
           (128 = the winner itself), plus the follow-ups in EXTRA_STAGE3
           (ResNet 224 px with a 100-epoch cap). The size configs are written to
           configs/improve_<model>_img<size>.yaml when this stage runs.

At the end, the overall validation winner of each model is scored on the TEST set
once and compared with the main result (results/final) and, for ResNet/MobileNet,
with the augmented run (results/extra_augmentation). The main comparison and the
deployed app are not changed.

Run:  python scripts/run_improve.py                      (everything; skips finished runs)
      python scripts/run_improve.py --stages 1 2         (only stage 1 and 2)
      python scripts/run_improve.py --models baseline    (only one model)
      python scripts/run_improve.py --no-test            (train + val summary only)
      --sizes 160 224 changes the stage-3 resolutions, --force retrains,
      --force-test re-scores the test set (avoid: test once)
Writes: results/improve/<run>/..., val_summary.csv, best_per_model.json,
        comparison.csv, val_curves.png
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

from src.config import CONFIG_DIR, RESULTS_DIR, load_config, save_config
from src.data import load_preprocess, load_splits
from src.evaluate import evaluate_split, load_checkpoint, robustness_eval
from src.models import MODEL_DISPLAY_NAMES
from src.train import run_experiment
from src.utils import get_device, load_json, save_json

OUT = RESULTS_DIR / "improve"
FINAL = RESULTS_DIR / "final"
EXTRA = RESULTS_DIR / "extra_augmentation"
MODELS = ["baseline", "resnet", "mobilenet"]

# stage 1 / 2 candidates: model -> [(label, run dir, config name or None if it already exists)]
STAGE_12 = {
    "baseline": ("1", "max epochs", [
        ("50 ep (main result)", FINAL / "baseline", None),
        ("100 ep", OUT / "improve_baseline_ep100", "improve_baseline_ep100"),
    ]),
    "resnet": ("2", "learning rate (geo aug)", [
        ("lr 1e-4 (extra aug run)", EXTRA / "resnet", None),
        ("lr 3e-4", OUT / "improve_resnet_geo_lr3e-4", "improve_resnet_geo_lr3e-4"),
        ("lr 1e-3", OUT / "improve_resnet_geo_lr1e-3", "improve_resnet_geo_lr1e-3"),
    ]),
    "mobilenet": ("2", "learning rate (geo aug)", [
        ("lr 1e-4 (extra aug run)", EXTRA / "mobilenet", None),
        ("lr 3e-4", OUT / "improve_mobilenet_geo_lr3e-4", "improve_mobilenet_geo_lr3e-4"),
        ("lr 1e-3", OUT / "improve_mobilenet_geo_lr1e-3", "improve_mobilenet_geo_lr1e-3"),
    ]),
}


# stage 3 follow-ups with a fixed config file: model -> [(label, config name)]
EXTRA_STAGE3 = {
    # ResNet at 224 px hit the 50-epoch cap while still improving (best epoch 47 of 50)
    "resnet": [("224 px, 100 ep", "improve_resnet_img224_ep100")],
}


def finished(d):
    return (Path(d) / "summary.json").exists()


def train(cfg, out, df, pre, device, force):
    if finished(out) and not force:
        print(f"  {cfg['name']}: already trained, skipping")
        return
    print(f"Training {cfg['name']} ({cfg['model']}, lr {cfg['lr']}, {cfg['epochs']} ep, "
          f"aug {cfg['augmentation']}, {cfg['img_size']} px) ...", flush=True)
    run_experiment(cfg, df, pre, out, device)


def pick_best(cands):
    """cands: [(label, dir)]; only finished runs count. Best val macro F1, ties -> lower val loss."""
    rows = [(lbl, d, load_json(Path(d) / "summary.json")) for lbl, d in cands if finished(d)]
    if not rows:
        return None
    return max(rows, key=lambda r: (r[2]["val_macro_f1"], -r[2]["val_loss"]))


def stage3_candidates(model, sizes):
    """The stage-1/2 winner at 128 px plus one run per larger size."""
    _, _, cands = STAGE_12[model]
    best = pick_best([(lbl, d) for lbl, d, _ in cands])
    if best is None:
        return None, []
    lbl, d, s = best
    out = [(f"128 px = {lbl}", d, None)]
    for size in sizes:
        name = f"improve_{model}_img{size}"
        out.append((f"{size} px", OUT / name, name))
    for lbl, name in EXTRA_STAGE3.get(model, []):
        out.append((lbl, OUT / name, name))
    return best, out


def stage3_config(model, size, winner_dir):
    """Winner of stage 1/2 with only img_size changed; saved to configs/ for the record."""
    cfg = load_config(Path(winner_dir) / "config.yaml")
    cfg.update(img_size=size, name=f"improve_{model}_img{size}")
    save_config(cfg, CONFIG_DIR / f"{cfg['name']}.yaml")
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=MODELS, choices=MODELS)
    ap.add_argument("--stages", nargs="*", type=int, default=[1, 2, 3], choices=[1, 2, 3])
    ap.add_argument("--sizes", nargs="*", type=int, default=[224])
    ap.add_argument("--force", action="store_true", help="retrain even if a run exists")
    ap.add_argument("--no-test", action="store_true", help="skip the final test-set evaluation")
    ap.add_argument("--force-test", action="store_true", help="re-score the test set")
    args = ap.parse_args()

    device = get_device()
    df, pre = load_splits(), load_preprocess()
    OUT.mkdir(parents=True, exist_ok=True)

    for m in args.models:
        stage, _, cands = STAGE_12[m]
        if int(stage) in args.stages:
            print(f"\n=== Stage {stage}: {m} ===")
            for _, out, cfg_name in cands:
                if cfg_name is None:
                    if not finished(out):
                        print(f"  WARNING: reference run {out} is missing (run the main pipeline first)")
                    continue
                train(load_config(cfg_name), out, df, pre, device, args.force)

    if 3 in args.stages:
        for m in args.models:
            best, cands = stage3_candidates(m, args.sizes)
            if best is None:
                print(f"\n=== Stage 3: {m}: no finished stage-1/2 run, skipping ===")
                continue
            print(f"\n=== Stage 3: {m} (starting from '{best[0]}', val F1 {best[2]['val_macro_f1']:.4f}) ===")
            for _, out, cfg_name in cands:
                if cfg_name is None:
                    continue
                if cfg_name in dict((n, l) for l, n in EXTRA_STAGE3.get(m, [])):
                    train(load_config(cfg_name), out, df, pre, device, args.force)
                    continue
                size = int(cfg_name.rsplit("img", 1)[1])
                if finished(out) and not args.force:
                    old = load_json(out / "summary.json")["config"]
                    ref = dict(best[2]["config"], img_size=size, name=cfg_name)
                    if {k: old.get(k) for k in ref} != ref:
                        print(f"  WARNING: {cfg_name} was trained from a different stage-1/2 winner; "
                              f"rerun with --stages 3 --force to update it")
                    print(f"  {cfg_name}: already trained, skipping")
                    continue
                train(stage3_config(m, size, best[1]), out, df, pre, device, args.force)

    winners = build_val_summary(args.sizes)
    if not args.no_test:
        test_winners(winners, df, pre, device, args.force_test)
    build_comparison(winners)


def build_val_summary(sizes):
    """Validation table of every candidate, and the overall winner per model."""
    rows, winners = [], {}
    for m in MODELS:
        stage, variable, cands = STAGE_12[m]
        groups = [(stage, variable, [(lbl, d) for lbl, d, _ in cands])]
        _, c3 = stage3_candidates(m, sizes)
        if c3:
            groups.append(("3", "input resolution", [(lbl, d) for lbl, d, _ in c3]))
        everything = []
        for stg, var, cs in groups:
            best = pick_best(cs)
            for lbl, d in cs:
                if not finished(d):
                    continue
                s = load_json(Path(d) / "summary.json")
                c = s["config"]
                rows.append({
                    "model": m, "stage": stg, "variable": var, "candidate": lbl, "run_dir": str(Path(d).relative_to(ROOT).as_posix()),
                    "lr": c["lr"], "epochs": c["epochs"], "patience": c.get("early_stopping_patience"),
                    "augmentation": c["augmentation"], "img_size": c["img_size"],
                    "val_macro_f1": s["val_macro_f1"], "val_accuracy": s["val_accuracy"],
                    "val_not_fresh_recall": s["val_not_fresh_recall"], "val_loss_at_best": s["val_loss"],
                    "best_epoch": s["best_epoch"], "epochs_run": s["epochs_run"],
                    "gap_train_minus_val_acc": s["gap_train_minus_val_acc_at_best"],
                    "train_time_s": s["train_time_s"], "peak_gpu_memory_mb": s.get("peak_gpu_memory_mb"),
                    "best_in_stage": best is not None and Path(d) == Path(best[1]),
                })
                everything.append((lbl, d))
        overall = pick_best(everything)
        if overall:
            winners[m] = {"candidate": overall[0], "run_dir": str(Path(overall[1]).relative_to(ROOT).as_posix()),
                          "val_macro_f1": overall[2]["val_macro_f1"], "config": overall[2]["config"]}
    if rows:
        val = pd.DataFrame(rows).drop_duplicates(["model", "stage", "run_dir"])
        val.to_csv(OUT / "val_summary.csv", index=False)
        print("\nValidation summary:")
        print(val[["model", "stage", "candidate", "val_macro_f1", "val_accuracy", "val_not_fresh_recall",
                   "best_epoch", "epochs_run", "best_in_stage"]].round(4).to_string(index=False))
        save_json(winners, OUT / "best_per_model.json")
        plot_val_curves(val)
    return winners


def test_winners(winners, df, pre, device, force):
    test_df = df[df.split == "test"]
    for m, w in winners.items():
        d = ROOT / w["run_dir"]
        if not d.is_relative_to(OUT):
            print(f"{m}: best run is an existing one ({w['run_dir']}), already tested there")
            continue
        if (d / "test_metrics.json").exists() and not force:
            print(f"{m}: already tested once, reusing saved test results")
            continue
        print(f"{m}: scoring the test set once with {d.name} ...")
        model, ckpt = load_checkpoint(d / "best.pt", device)
        size = ckpt["config"]["img_size"]
        title = f"{MODEL_DISPLAY_NAMES[m]} ({d.name}) - test set"
        metrics, _ = evaluate_split(model, test_df, pre, device, d, title, img_size=size)
        robustness_eval(model, test_df, pre, device, img_size=size).to_csv(d / "robustness.csv", index=False)
        save_json({"test": metrics}, d / "test_metrics.json")


def _test_row(m, variant, d):
    d = Path(d)
    if not (d / "test_metrics.json").exists():
        return None
    s = load_json(d / "summary.json")
    t = load_json(d / "test_metrics.json")["test"]
    c = s["config"]
    return {
        "model": m, "display_name": MODEL_DISPLAY_NAMES[m], "variant": variant,
        "lr": c["lr"], "epochs_max": c["epochs"], "augmentation": c["augmentation"], "img_size": c["img_size"],
        "val_macro_f1": s["val_macro_f1"], "best_epoch": s["best_epoch"], "epochs_run": s["epochs_run"],
        "test_accuracy": t["accuracy"], "test_macro_f1": t["macro_f1"],
        "test_not_fresh_recall": t["not_fresh_recall"], "test_precision_not_fresh": t["precision_not_fresh"],
        "test_errors_adjacent": t["errors_adjacent"], "test_errors_extreme": t["errors_extreme"],
        "train_time_s": s["train_time_s"],
    }


def build_comparison(winners):
    rows = []
    for m, w in winners.items():
        rows.append(_test_row(m, "main result (no aug)", FINAL / m))
        if m != "baseline":
            rows.append(_test_row(m, "extra: geo aug, lr 1e-4", EXTRA / m))
        d = ROOT / w["run_dir"]
        if d.is_relative_to(OUT):
            rows.append(_test_row(m, f"improved: {w['candidate']} ({d.name})", d))
    rows = [r for r in rows if r]
    if not rows:
        return
    comp = pd.DataFrame(rows)
    comp.to_csv(OUT / "comparison.csv", index=False)
    print("\nTest-set comparison (each model scored once):")
    print(comp.set_index(["display_name", "variant"])[
        ["img_size", "lr", "val_macro_f1", "test_accuracy", "test_macro_f1", "test_not_fresh_recall"]
    ].round(4).to_string())


def plot_val_curves(val):
    """Validation macro F1 per epoch for every candidate, one panel per model and stage."""
    panels = list(val.groupby(["model", "stage"], sort=False))
    fig, ax = plt.subplots(1, len(panels), figsize=(5.5 * len(panels), 4), squeeze=False)
    for a, ((m, stg), g) in zip(ax[0], panels):
        for _, r in g.iterrows():
            h = pd.read_csv(ROOT / r.run_dir / "history.csv")
            a.plot(h.epoch, h.val_macro_f1, label=f"{r.candidate} ({r.val_macro_f1:.3f})",
                   lw=2.2 if r.best_in_stage else 1.2)
        a.set_title(f"{MODEL_DISPLAY_NAMES[m]} - stage {stg}: {g.variable.iloc[0]}")
        a.set_xlabel("epoch")
        a.set_ylabel("validation macro F1")
        a.grid(alpha=0.3)
        a.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "val_curves.png", dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    main()
