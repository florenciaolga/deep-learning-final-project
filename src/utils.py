"""Seeding, metrics and small helpers shared by every script."""
import io
import json
import random

import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from .config import CLASS_NAMES, NOT_FRESH


def set_seed(seed: int):
    """Make runs repeatable. cuDNN is forced into deterministic mode; a few CUDA
    kernels (e.g. pooling backward) can still differ in the last decimals."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def compute_metrics(y_true, y_pred, labels=None):
    """Accuracy, macro F1, recall of 'not fresh', and per-class precision/recall/F1.

    `labels=None` uses all three classes (normal case). For small sets that may
    miss a class (phone photos), pass the labels actually present so the macro
    average is not dragged down by empty classes.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    all_labels = list(range(len(CLASS_NAMES)))
    p, r, f, s = precision_recall_fscore_support(
        y_true, y_pred, labels=all_labels, zero_division=0
    )
    macro_labels = all_labels if labels is None else list(labels)
    out = {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)) if len(y_true) else float("nan"),
        "macro_f1": float(np.mean([f[i] for i in macro_labels])),
        "not_fresh_recall": float(r[NOT_FRESH]),
    }
    for i, c in enumerate(CLASS_NAMES):
        out[f"precision_{c}"] = float(p[i])
        out[f"recall_{c}"] = float(r[i])
        out[f"f1_{c}"] = float(f[i])
        out[f"support_{c}"] = int(s[i])
    # Ordinal view of the errors: neighbour mistakes vs. extreme mistakes.
    diff = np.abs(y_true - y_pred)
    out["errors_adjacent"] = int((diff == 1).sum())
    out["errors_extreme"] = int((diff == 2).sum())
    # The most harmful mistake: a not-fresh fish predicted as highly fresh/fresh.
    out["not_fresh_predicted_as_fresh_or_better"] = int(
        ((y_true == NOT_FRESH) & (y_pred != NOT_FRESH)).sum()
    )
    return out


def confusion(y_true, y_pred):
    return confusion_matrix(y_true, y_pred, labels=list(range(len(CLASS_NAMES))))


def count_params(model):
    return int(sum(p.numel() for p in model.parameters()))


def model_size_mb(model):
    """Size of the saved weights (state_dict) in megabytes."""
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.getbuffer().nbytes / 1e6


def save_json(obj, path):
    def default(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return str(o)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=default)


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
