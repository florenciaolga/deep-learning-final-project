"""Fish Freshness Checker: Gradio web app (runs locally or on Hugging Face Spaces).

User input (photo of a fish eye, cropped in the editor) -> preprocessing (resize
128x128, normalise) -> trained CNN -> softmax -> 3 freshness probabilities ->
verdict text shown to the user.
"""
from pathlib import Path

import gradio as gr
from PIL import Image

from inference import FreshnessModel

HERE = Path(__file__).resolve().parent
MODEL = FreshnessModel()
DISPLAY = {"baseline": "Baseline CNN", "resnet": "Small ResNet", "mobilenet": "MobileNetV3-small"}

# Warn about possible spoilage even when "not fresh" is not the top class, because
# missing a not-fresh fish is the most harmful error (proposal Section I).
NOT_FRESH_WARNING = 0.30
LOW_CONFIDENCE = 0.50

SPECIES = ("milkfish (bandeng), Johnius croaker (tigawaja), yellow drum, island mackerel (kembung), "
           "goldband goatfish (biji nangka), fourfinger threadfin (senangin), "
           "Mozambique tilapia (mujair), Nile tilapia (nila)")


def _to_image(value):
    """ImageEditor returns {'background', 'layers', 'composite'}; use the cropped composite."""
    if value is None:
        return None
    if isinstance(value, dict):
        img = value.get("composite") or value.get("background")
    else:
        img = value
    if img is None:
        return None
    if not isinstance(img, Image.Image):
        img = Image.fromarray(img)
    return img.convert("RGB")


def check(value):
    img = _to_image(value)
    if img is None:
        return None, "Please take or upload a photo of a fish eye first.", None
    probs = MODEL.predict(img)
    top = max(probs, key=probs.get)
    p_top, p_nf = probs[top], probs["Not fresh"]

    if top == "Not fresh":
        verdict = (f"### ⚠️ Likely **NOT fresh** ({p_nf:.0%})\n"
                   "The eye looks like fish stored for 5–6 days. Better not to buy it, or check it very carefully.")
    elif p_nf >= NOT_FRESH_WARNING:
        verdict = (f"### ⚠️ **{top}** ({p_top:.0%}), but possibly not fresh ({p_nf:.0%})\n"
                   "The model is not sure. Check the smell, gills and how firm the flesh is before buying.")
    elif top == "Highly fresh":
        verdict = f"### ✅ Likely **highly fresh** ({p_top:.0%})\nThe eye looks like fish stored for 1–2 days."
    else:
        verdict = f"### 🙂 Likely **fresh** ({p_top:.0%})\nThe eye looks like fish stored for 3–4 days."
    if p_top < LOW_CONFIDENCE:
        verdict += ("\n\n**Low confidence.** Try another photo: crop closer to the eye, avoid glare and shadows, "
                    "and hold the phone steady.")
    s = MODEL.pre["img_size"]
    return probs, verdict, img.resize((s, s))


examples = sorted(str(p) for p in (HERE / "examples").glob("*.jpg"))

with gr.Blocks(title="Fish Freshness Checker") as demo:
    gr.Markdown(
        "# 🐟 Fish Freshness Checker\n"
        "Estimate how fresh a fish is from **one photo of its eye**.\n\n"
        "1. Take a photo or upload one.  2. Click the **image tool** (top icon on the left), then the "
        "**crop** icon, and crop so the **eye fills most of the frame** (or crop in your phone's gallery "
        "before uploading).  3. Press **Check freshness**."
    )
    with gr.Row():
        with gr.Column():
            # Gradio 6 hides the whole toolbar (including crop) when brush and eraser
            # are disabled, so they stay enabled; users are told not to draw.
            editor = gr.ImageEditor(
                label="Fish eye photo: image tool ▸ crop icon, then crop to the eye (don't draw on it)",
                type="pil", image_mode="RGB", sources=["upload", "webcam"], transforms=["crop"],
                layers=False, interactive=True, height=420,
            )
            btn = gr.Button("Check freshness", variant="primary")
        with gr.Column():
            verdict = gr.Markdown()
            label = gr.Label(label="Probability per freshness level", num_top_classes=3)
            seen = gr.Image(label="What the model sees (128×128)", height=160, interactive=False)
    if examples:
        gr.Examples(examples=examples, inputs=editor, label="Example eye images from the test set")
    gr.Markdown(
        f"**Model:** {DISPLAY.get(MODEL.model_name, MODEL.model_name)}, trained from scratch on the "
        "*Freshness of the Fish Eyes* dataset (Prasetyo et al., 2022).\n\n"
        f"**Works best for:** {SPECIES}.\n\n"
        "**Limitations:** the training photos were taken in one study under similar conditions. Labels "
        "come from storage day (1–2, 3–4, 5–6), not lab spoilage tests. Results on other species, or on "
        "blurry, dark or uncropped photos, are less reliable. This is a student prototype, not a "
        "food-safety device: always also use smell, gills and firmness."
    )
    btn.click(check, inputs=editor, outputs=[label, verdict, seen])

if __name__ == "__main__":
    demo.launch()
