"""Test-set evaluation, per-species analysis, error analysis, timing and robustness."""
import copy
import io
import shutil
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageEnhance, ImageFilter

from .config import CLASS_LABELS, CLASS_NAMES, ROOT
from .data import eval_transform, make_loader
from .models import build_model
from .train import predict
from .utils import compute_metrics, confusion, count_params, model_size_mb


def load_checkpoint(path, device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = build_model(ckpt["model_name"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


def plot_confusion(cm, title, path):
    cm_norm = cm / cm.sum(1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
    for a, m, fmt, t in [(ax[0], cm, "d", "counts"), (ax[1], cm_norm, ".2f", "row-normalised (recall)")]:
        a.imshow(m, cmap="Blues")
        a.set_xticks(range(3), CLASS_LABELS)
        a.set_yticks(range(3), CLASS_LABELS)
        a.set_xlabel("Predicted")
        a.set_ylabel("True")
        a.set_title(t)
        thr = m.max() / 2
        for i in range(3):
            for j in range(3):
                a.text(j, i, format(m[i, j], fmt), ha="center", va="center",
                       color="white" if m[i, j] > thr else "black")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def evaluate_split(model, df, pre, device, out_dir, title, save_misclassified=True, img_size=None):
    """Full evaluation of one model on one split (normally the test set).
    `img_size`: the model's input size (ckpt["config"]["img_size"]); None = 128."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    loader = make_loader(df, eval_transform(pre, img_size), 128, shuffle=False)
    _, y, p, prob, idx = predict(model, loader, device)
    d = df.reset_index(drop=True).iloc[idx].copy()
    d["true"] = [CLASS_NAMES[i] for i in y]
    d["pred"] = [CLASS_NAMES[i] for i in p]
    for k, c in enumerate(CLASS_NAMES):
        d[f"prob_{c}"] = prob[:, k]
    d["confidence"] = prob.max(1)
    d["correct"] = y == p
    d.to_csv(out_dir / "predictions.csv", index=False)

    metrics = compute_metrics(y, p)
    cm = confusion(y, p)
    metrics["confusion_matrix"] = cm.tolist()
    plot_confusion(cm, title, out_dir / "confusion_matrix.png")

    # Per-species breakdown (secondary analysis in the proposal).
    rows = []
    for sp, g in d.groupby("species"):
        m = compute_metrics(g.label.values, [CLASS_NAMES.index(c) for c in g.pred])
        rows.append({"species": sp, "n": len(g), "accuracy": m["accuracy"], "macro_f1": m["macro_f1"],
                     "not_fresh_recall": m["not_fresh_recall"], "errors_adjacent": m["errors_adjacent"],
                     "errors_extreme": m["errors_extreme"]})
    pd.DataFrame(rows).sort_values("macro_f1").to_csv(out_dir / "per_species.csv", index=False)

    # Confidence of correct vs wrong predictions (is the model "honest"?).
    metrics["mean_confidence_correct"] = float(d.loc[d.correct, "confidence"].mean())
    metrics["mean_confidence_wrong"] = float(d.loc[~d.correct, "confidence"].mean()) if (~d.correct).any() else None

    if save_misclassified:
        mis_dir = out_dir / "misclassified"
        if mis_dir.exists():
            shutil.rmtree(mis_dir)
        for _, r in d[~d.correct].iterrows():
            sub = mis_dir / f"true_{r.true}__pred_{r.pred}"
            sub.mkdir(parents=True, exist_ok=True)
            src = ROOT / r.filepath
            sp = r.species.replace(" ", "")
            shutil.copy(src, sub / f"{sp}_{r.confidence:.2f}_{Path(r.filepath).name}")
        plot_misclassified_grid(d, out_dir / "misclassified_grid.png", title)
    return metrics, d


def plot_misclassified_grid(d, path, title, n=24):
    wrong = d[~d.correct].sort_values("confidence", ascending=False).head(n)
    if wrong.empty:
        return
    cols = 6
    rows = int(np.ceil(len(wrong) / cols))
    fig, ax = plt.subplots(rows, cols, figsize=(cols * 2.3, rows * 2.6))
    ax = np.atleast_2d(ax)
    for a in ax.ravel():
        a.axis("off")
    for a, (_, r) in zip(ax.ravel(), wrong.iterrows()):
        a.imshow(Image.open(ROOT / r.filepath).convert("RGB"))
        a.set_title(f"{r.species.split()[0]}\nT:{r.true} P:{r.pred}\n{r.confidence:.2f}", fontsize=7)
    fig.suptitle(f"{title}: most confident mistakes")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def measure_inference(model, pre, device, n=200, warmup=20, img_size=None):
    """Milliseconds per image with batch size 1 (one phone photo at a time)."""
    model = model.to(device).eval()
    s = img_size or pre["img_size"]
    x = torch.randn(1, 3, s, s, device=device)
    with torch.no_grad():
        for _ in range(warmup):
            model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n):
            model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
    return (time.perf_counter() - t0) / n * 1000


def cost_profile(model, pre, device):
    cpu_model = copy.deepcopy(model).cpu()
    prof = {
        "params": count_params(model),
        "model_size_mb": model_size_mb(model),
        "cpu_ms_per_image": measure_inference(cpu_model, pre, torch.device("cpu"), n=100),
        "cpu_threads": torch.get_num_threads(),
    }
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        prof["gpu_ms_per_image"] = measure_inference(model, pre, device)
        prof["gpu_peak_inference_memory_mb"] = torch.cuda.max_memory_allocated(device) / 1e6
    return prof


# ---------------------------------------------------------------- robustness
def _jpeg(q):
    def f(img):
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=q)
        buf.seek(0)
        return Image.open(buf).convert("RGB")
    return f


def _noise(sigma, seed=0):
    def f(img):
        rng = np.random.default_rng(seed + img.size[0] * 7 + img.size[1])
        a = np.asarray(img).astype(np.float32) / 255.0
        a = np.clip(a + rng.normal(0, sigma, a.shape), 0, 1)
        return Image.fromarray((a * 255).astype(np.uint8))
    return f


def _lowres(size):
    def f(img):
        w, h = img.size
        return img.resize((size, size), Image.BILINEAR).resize((w, h), Image.BILINEAR)
    return f


PERTURBATIONS = {
    "original": None,
    "blur_radius1": lambda im: im.filter(ImageFilter.GaussianBlur(1)),
    "blur_radius2": lambda im: im.filter(ImageFilter.GaussianBlur(2)),
    "darker_0.6": lambda im: ImageEnhance.Brightness(im).enhance(0.6),
    "brighter_1.4": lambda im: ImageEnhance.Brightness(im).enhance(1.4),
    "low_contrast_0.6": lambda im: ImageEnhance.Contrast(im).enhance(0.6),
    "warm_tint": lambda im: Image.merge("RGB", [
        im.getchannel(0).point(lambda v: min(255, int(v * 1.12))),
        im.getchannel(1),
        im.getchannel(2).point(lambda v: int(v * 0.88))]),
    "jpeg_quality20": _jpeg(20),
    "gaussian_noise_0.05": _noise(0.05),
    "low_resolution_48px": _lowres(48),
}


def robustness_eval(model, df, pre, device, img_size=None):
    """Same test images, changed the way a phone photo might differ from the lab photos."""
    rows = []
    for name, fn in PERTURBATIONS.items():
        loader = make_loader(df, eval_transform(pre, img_size), 128, shuffle=False, perturb=fn)
        _, y, p, _, _ = predict(model, loader, device)
        m = compute_metrics(y, p)
        rows.append({"perturbation": name, "accuracy": m["accuracy"], "macro_f1": m["macro_f1"],
                     "not_fresh_recall": m["not_fresh_recall"]})
    return pd.DataFrame(rows)


def save_perturbation_examples(df, path, n=3):
    from .data import load_image
    sample = df.groupby("label").head(1).head(n)
    names = list(PERTURBATIONS)
    fig, ax = plt.subplots(len(sample), len(names), figsize=(len(names) * 1.6, len(sample) * 1.8))
    for i, (_, r) in enumerate(sample.iterrows()):
        img = load_image(r.filepath)
        for j, k in enumerate(names):
            fn = PERTURBATIONS[k]
            ax[i, j].imshow(img if fn is None else fn(img))
            ax[i, j].axis("off")
            if i == 0:
                ax[i, j].set_title(k, fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
