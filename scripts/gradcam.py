"""Grad-CAM heatmaps: which part of the eye image drives the prediction?

For each final model, takes test images (correct and wrong, from every class)
and overlays the Grad-CAM map of the predicted class on the image.
Grad-CAM (Selvaraju et al., 2017): weight each channel of the last conv feature
map by the mean gradient of the class score, sum, ReLU, upsample.

Run:  python scripts/gradcam.py
Writes: results/final/<model>/gradcam.png
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from src.config import CLASS_NAMES, RESULTS_DIR
from src.data import eval_transform, load_image, load_preprocess
from src.evaluate import load_checkpoint
from src.models import MODEL_DISPLAY_NAMES, gradcam_layer
from src.utils import get_device

OUT = RESULTS_DIR / "final"


class GradCAM:
    def __init__(self, model, layer):
        self.model, self.acts, self.grads = model, None, None
        layer.register_forward_hook(self._fwd)

    def _fwd(self, module, inp, out):
        self.acts = out
        out.register_hook(lambda g: setattr(self, "grads", g))

    def __call__(self, x, cls=None):
        self.model.zero_grad()
        logits = self.model(x)
        prob = torch.softmax(logits, 1)[0]
        cls = int(prob.argmax()) if cls is None else cls
        logits[0, cls].backward()
        w = self.grads.mean((2, 3), keepdim=True)
        cam = F.relu((w * self.acts).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        cam = cam / (cam.max() + 1e-8)
        return cam.detach().cpu().numpy(), cls, prob.detach().cpu().numpy()


def main():
    device = get_device()
    pre = load_preprocess()
    tf = eval_transform(pre)
    for m in ["baseline", "resnet", "mobilenet"]:
        d = OUT / m
        if not (d / "predictions.csv").exists():
            continue
        model, _ = load_checkpoint(d / "best.pt", device)
        # inplace ReLUs break backward hooks on some layers -> disable them
        for mod in model.modules():
            if hasattr(mod, "inplace"):
                mod.inplace = False
        cam = GradCAM(model, gradcam_layer(model, m))
        pred = pd.read_csv(d / "predictions.csv")
        picks = []
        for cls in CLASS_NAMES:
            picks += pred[(pred.true == cls) & pred.correct].sample(frac=1, random_state=0).head(2).to_dict("records")
            picks += pred[(pred.true == cls) & ~pred.correct].sort_values("confidence", ascending=False).head(2).to_dict("records")
        fig, ax = plt.subplots(2, len(picks), figsize=(len(picks) * 1.7, 3.9))
        for k, r in enumerate(picks):
            img = load_image(r["filepath"]).resize((pre["img_size"], pre["img_size"]))
            x = tf(load_image(r["filepath"])).unsqueeze(0).to(device)
            heat, c, prob = cam(x)
            ax[0, k].imshow(img)
            ax[1, k].imshow(img)
            ax[1, k].imshow(heat, cmap="jet", alpha=0.45)
            ok = "OK" if r["correct"] else "WRONG"
            ax[0, k].set_title(f"{ok}\nT:{r['true']}\nP:{CLASS_NAMES[c]} {prob[c]:.2f}", fontsize=6)
            for a in ax[:, k]:
                a.axis("off")
        fig.suptitle(f"Grad-CAM - {MODEL_DISPLAY_NAMES[m]} (test images)")
        fig.tight_layout()
        fig.savefig(d / "gradcam.png", dpi=130)
        plt.close(fig)
        print("saved", d / "gradcam.png")


if __name__ == "__main__":
    main()
