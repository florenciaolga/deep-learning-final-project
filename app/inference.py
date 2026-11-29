"""Load the trained model and run one prediction. CPU only (Hugging Face free tier).

Pipeline: PIL image -> RGB -> resize 128x128 -> [0,1] -> standardise with the
training mean/std -> model -> softmax -> probabilities for the 3 freshness levels.
This must stay identical to src/data.py:eval_transform, otherwise the deployed
model would see differently processed images than during training.
"""
import json
from pathlib import Path

import torch
from PIL import Image, ImageOps
from torchvision import transforms as T

from models import build_model

HERE = Path(__file__).resolve().parent


class FreshnessModel:
    def __init__(self, weights=HERE / "model.pt", preprocess=HERE / "preprocess.json"):
        with open(preprocess, "r", encoding="utf-8") as f:
            self.pre = json.load(f)
        ckpt = torch.load(weights, map_location="cpu", weights_only=False)
        self.model_name = ckpt["model_name"]
        self.model = build_model(self.model_name, num_classes=len(self.pre["class_names"]))
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()
        s = self.pre["img_size"]
        self.tf = T.Compose([T.Resize((s, s)), T.ToTensor(), T.Normalize(self.pre["mean"], self.pre["std"])])
        self.labels = self.pre["class_labels"]

    @torch.no_grad()
    def predict(self, img: Image.Image):
        img = ImageOps.exif_transpose(img).convert("RGB")  # phone photos carry a rotation flag
        x = self.tf(img).unsqueeze(0)
        prob = torch.softmax(self.model(x), 1)[0].tolist()
        return dict(zip(self.labels, prob))
