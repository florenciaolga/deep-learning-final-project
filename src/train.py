"""Training loop with per-epoch logging, best-checkpoint selection and early stopping.

Loss: cross-entropy (standard for single-label multi-class classification; it is
the negative log-likelihood of the softmax output).

What is logged every epoch (history.csv):
  * train / val loss, accuracy, macro F1, not-fresh recall
  * gradient norms: whole model, first conv layer, last (classifier) layer.
    These let us look for vanishing/exploding gradients and unstable training.
The checkpoint with the best validation macro F1 is kept (ties -> lower val loss).
"""
import copy
import math
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from .config import save_config
from .data import build_transform, eval_transform, make_loader
from .models import build_model
from .utils import compute_metrics, count_params, model_size_mb, save_json, set_seed


def make_optimizer(cfg, params):
    opt = cfg["optimizer"].lower()
    if opt == "adam":
        return torch.optim.Adam(params, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    if opt == "adamw":
        return torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    if opt == "sgd":
        return torch.optim.SGD(
            params, lr=cfg["lr"], momentum=cfg["momentum"], weight_decay=cfg["weight_decay"]
        )
    raise ValueError(f"Unknown optimizer: {opt}")


def _first_and_last_weights(model):
    """First conv kernel and last linear weight, for layer-wise gradient norms."""
    convs = [p for n, p in model.named_parameters() if p.ndim == 4]
    linears = [p for n, p in model.named_parameters() if p.ndim == 2]
    return convs[0], linears[-1]


@torch.no_grad()
def predict(model, loader, device, criterion=None):
    """Returns (mean loss or None, y_true, y_pred, probabilities, row indices)."""
    model.eval()
    losses, ys, preds, probs, idxs = [], [], [], [], []
    for x, y, idx in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        logits = model(x)
        if criterion is not None:
            losses.append(criterion(logits, y).item() * len(y))
        p = torch.softmax(logits, 1)
        ys.append(y.cpu())
        preds.append(p.argmax(1).cpu())
        probs.append(p.cpu())
        idxs.append(idx)
    y_true = torch.cat(ys).numpy()
    loss = sum(losses) / len(y_true) if criterion is not None else None
    return loss, y_true, torch.cat(preds).numpy(), torch.cat(probs).numpy(), torch.cat(idxs).numpy()


def run_experiment(cfg, df, pre, out_dir, device, save_weights=True, verbose=True):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_config(cfg, out_dir / "config.yaml")
    set_seed(cfg["seed"])

    train_df = df[df.split == "train"]
    val_df = df[df.split == "val"]
    train_tf = build_transform(cfg["augmentation"], pre["mean"], pre["std"], cfg["img_size"])
    train_loader = make_loader(train_df, train_tf, cfg["batch_size"], shuffle=True, seed=cfg["seed"])
    # validate at the same input size the model is trained on
    val_loader = make_loader(val_df, eval_transform(pre, cfg["img_size"]), 128, shuffle=False)

    model = build_model(cfg["model"]).to(device)
    optimizer = make_optimizer(cfg, model.parameters())
    criterion = nn.CrossEntropyLoss()
    first_w, last_w = _first_and_last_weights(model)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    history, best, best_state, bad_epochs = [], None, None, 0
    diverged, stopped_early = False, False
    t_start = time.perf_counter()
    for epoch in range(1, cfg["epochs"] + 1):
        t0 = time.perf_counter()
        model.train()
        tot_loss, ys, ps = 0.0, [], []
        g_total, g_first, g_last = [], [], []
        for x, y, _ in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            norms = [p.grad.detach().norm() for p in model.parameters() if p.grad is not None]
            g_total.append(torch.stack(norms).norm().item())
            g_first.append(first_w.grad.norm().item())
            g_last.append(last_w.grad.norm().item())
            optimizer.step()
            tot_loss += loss.item() * len(y)
            ys.append(y.cpu())
            ps.append(logits.argmax(1).cpu())
        train_loss = tot_loss / len(train_df)
        train_m = compute_metrics(torch.cat(ys).numpy(), torch.cat(ps).numpy())

        val_loss, vy, vp, _, _ = predict(model, val_loader, device, criterion)
        val_m = compute_metrics(vy, vp)
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_m["accuracy"],
            "train_macro_f1": train_m["macro_f1"],
            "train_not_fresh_recall": train_m["not_fresh_recall"],
            "val_loss": val_loss,
            "val_accuracy": val_m["accuracy"],
            "val_macro_f1": val_m["macro_f1"],
            "val_not_fresh_recall": val_m["not_fresh_recall"],
            "grad_norm_mean": float(np.mean(g_total)),
            "grad_norm_max": float(np.max(g_total)),
            "grad_norm_first_layer": float(np.mean(g_first)),
            "grad_norm_last_layer": float(np.mean(g_last)),
            "epoch_time_s": time.perf_counter() - t0,
        }
        history.append(row)
        if verbose:
            print(
                f"  [{cfg['name']}] ep {epoch:02d}  train loss {train_loss:.3f} acc {train_m['accuracy']:.3f} | "
                f"val loss {val_loss:.3f} acc {val_m['accuracy']:.3f} F1 {val_m['macro_f1']:.3f} "
                f"NF-rec {val_m['not_fresh_recall']:.3f} | grad {row['grad_norm_mean']:.2f}  ({row['epoch_time_s']:.1f}s)",
                flush=True,
            )

        if not math.isfinite(train_loss) or not math.isfinite(val_loss):
            diverged = True
            print(f"  [{cfg['name']}] loss became NaN/inf -> training diverged, stopping.")
            break

        improved = best is None or val_m["macro_f1"] > best["val_macro_f1"] or (
            val_m["macro_f1"] == best["val_macro_f1"] and val_loss < best["val_loss"]
        )
        if improved:
            best = dict(row)
            best_state = copy.deepcopy(model.state_dict())
            bad_epochs = 0
        else:
            bad_epochs += 1
            patience = cfg.get("early_stopping_patience")
            if patience and bad_epochs >= patience:
                stopped_early = True
                if verbose:
                    print(f"  [{cfg['name']}] early stopping after {patience} epochs without improvement.")
                break
    train_time = time.perf_counter() - t_start

    hist_df = pd.DataFrame(history)
    hist_df.to_csv(out_dir / "history.csv", index=False)
    plot_history(hist_df, cfg["name"], out_dir / "curves.png", best_epoch=best["epoch"] if best else None)

    if best_state is not None:
        model.load_state_dict(best_state)
    if save_weights:
        torch.save(
            {"model_name": cfg["model"], "state_dict": model.state_dict(), "config": cfg},
            out_dir / "best.pt",
        )

    last = history[-1]
    summary = {
        "name": cfg["name"],
        "config": cfg,
        "best_epoch": best["epoch"] if best else None,
        "epochs_run": len(history),
        "stopped_early": stopped_early,
        "diverged": diverged,
        "val_macro_f1": best["val_macro_f1"] if best else float("nan"),
        "val_accuracy": best["val_accuracy"] if best else float("nan"),
        "val_not_fresh_recall": best["val_not_fresh_recall"] if best else float("nan"),
        "val_loss": best["val_loss"] if best else float("nan"),
        "train_accuracy_at_best": best["train_accuracy"] if best else float("nan"),
        "train_loss_at_best": best["train_loss"] if best else float("nan"),
        "gap_train_minus_val_acc_at_best": (best["train_accuracy"] - best["val_accuracy"]) if best else float("nan"),
        "final_epoch_val_macro_f1": last["val_macro_f1"],
        "final_epoch_train_accuracy": last["train_accuracy"],
        "final_epoch_val_loss": last["val_loss"],
        "min_val_loss": float(hist_df.val_loss.min()),
        "min_val_loss_epoch": int(hist_df.val_loss.idxmin() + 1),
        "train_time_s": train_time,
        "mean_epoch_time_s": float(hist_df.epoch_time_s.mean()),
        "peak_gpu_memory_mb": torch.cuda.max_memory_allocated(device) / 1e6 if device.type == "cuda" else None,
        "params": count_params(model),
        "model_size_mb": model_size_mb(model),
    }
    save_json(summary, out_dir / "summary.json")
    return model, summary


def plot_history(h, title, path, best_epoch=None):
    fig, ax = plt.subplots(1, 4, figsize=(18, 4))
    pairs = [
        ("loss", "Cross-entropy loss"),
        ("accuracy", "Accuracy"),
        ("macro_f1", "Macro F1"),
    ]
    for a, (k, label) in zip(ax[:3], pairs):
        a.plot(h.epoch, h[f"train_{k}"], label="train", color="#1f77b4")
        a.plot(h.epoch, h[f"val_{k}"], label="validation", color="#d62728")
        a.set_title(label)
        a.set_xlabel("epoch")
        a.grid(alpha=0.3)
    ax[0].legend()
    ax[3].plot(h.epoch, h.grad_norm_mean, label="whole model", color="#2ca02c")
    ax[3].plot(h.epoch, h.grad_norm_first_layer, label="first conv", color="#9467bd")
    ax[3].plot(h.epoch, h.grad_norm_last_layer, label="last layer", color="#8c564b")
    ax[3].set_yscale("log")
    ax[3].set_title("Gradient norm (mean per epoch)")
    ax[3].set_xlabel("epoch")
    ax[3].legend()
    ax[3].grid(alpha=0.3)
    if best_epoch:
        for a in ax[:3]:
            a.axvline(best_epoch, color="gray", ls="--", lw=1)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
