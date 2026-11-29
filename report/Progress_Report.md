# Progress Report: Detecting Fish Freshness from Eye Images

COMP6826001 Deep Learning, Group 7 (LF01)

**Task:** given one photo of a fish eye, classify it as **highly fresh / fresh / not fresh** (3 classes).
**Framework:** PyTorch only. All numbers below are read from files in `results/`.

---

## 1. Dataset and Data Preparation

### 1.1 Dataset

| Item | Value |
|---|---|
| Source | *Freshness of the Fish Eyes (FFE)*, Prasetyo et al. (2022), Mendeley Data, doi:10.17632/xzyx7pbr3w.1 |
| Size | 4,390 RGB JPEG images, 8 species × 3 freshness levels = 24 folders |
| Labels used | Freshness: highly fresh (stored 1–2 days), fresh (3–4 days), not fresh (5–6 days). Species is kept only for stratifying the split and for per-species analysis. |
| Image size | median 323 × 319 px, range 145–3120 × 143–4160 px, aspect ratio 0.38–1.70 |

**Class distribution**

| Species | Highly fresh | Fresh | Not fresh | Total |
|---|---:|---:|---:|---:|
| Chanos chanos | 168 | 162 | 170 | 500 |
| Eleutheronema tetradactylum | 80 | 80 | 80 | 240 |
| Johnius trachycephalus | 80 | 80 | 80 | 240 |
| Nibea albiflora | 173 | 125 | 121 | 419 |
| Oreochromis mossambicus | 289 | 174 | 162 | 625 |
| Oreochromis niloticus | 328 | 231 | 246 | 805 |
| Rastrelliger faughni | 336 | 216 | 217 | 769 |
| Upeneus moluccensis | 310 | 252 | 230 | 792 |
| **Total** | **1,764 (40.2%)** | **1,320 (30.1%)** | **1,306 (29.7%)** | **4,390** |

![Class counts](figures/class_counts.png)
![Sample images](figures/sample_grid.png)

**Data quality** (`scripts/check_data.py` → `results/data_check/`)

- 0 broken files. All 4,390 images open and are RGB.
- 0 byte-identical duplicates (MD5).
- Near-duplicates (perceptual dHash): 34 pairs at Hamming distance ≤ 2 and 213 pairs at ≤ 4. Some pairs cross freshness classes, so they are not copy errors. They are fish photographed in the same way on different days.
- **1,655 images (37.7%) are crops cut from 491 original multi-fish photos**, up to 13 crops per photo. The file name `IMG_<date>_<time>[_n]` tells us which crops come from the same photo. The dataset has 3,226 unique photos.

**Possible bias and limitations**

1. **Capture-day confound.** Each freshness class of a species was photographed on its own days (e.g. Chanos chanos highly fresh on 30 Sep–1 Oct, not fresh on 4–5 Oct). The model could partly learn day-specific lighting or background instead of eye features. Simple colour statistics already differ by class: mean saturation is 0.177 for highly fresh and 0.203 for not fresh.
2. **Class imbalance.** The imbalance is mild overall (40/30/30), but per class it ranges from 80 to 336 images. Two species have only 80 images per class.
3. **Narrow domain.** The photos come from one research setting with 8 Indonesian market species. Phone photos taken in a market (different light, angles and species) may look different, which limits generalisation.
4. **Label meaning.** The label is storage time, not a sensory or chemical freshness score, so neighbouring classes (e.g. day 2 vs day 3) overlap visually.
5. **Aspect ratio.** Resizing to a square stretches the most elongated crops.

### 1.2 Preprocessing

| Step | What | Why |
|---|---|---|
| Cleaning | Check for broken files, exact duplicates and label conflicts (none found, nothing removed). Group crops by source photo. | Avoid corrupt inputs and train/test leakage. |
| Resize | 128 × 128, bilinear (`T.Resize`) | The median image is about 320 px. 128 px keeps the eye detail, lets all 4,390 images stay cached in RAM, makes training fast on an RTX 3060 and keeps app inference on CPU cheap (about 6 ms per image). |
| Scale + normalise | `ToTensor()` to [0, 1], then per-channel standardisation with the **training-set** mean (0.483, 0.448, 0.429) and std (0.199, 0.199, 0.198) | Inputs centred near zero train more stably. The statistics come from the training split only, so no information leaks from val/test. |
| Augmentation (training only, tested as an experiment) | *geo*: RandomRotation ±15°, RandomResizedCrop (80–100% area, ratio 0.9–1.1), horizontal flip. *geo_color*: geo plus ColorJitter (brightness, contrast and saturation 0.2, hue 0.02). | Fish eyes appear at different angles and positions. Colour jitter imitates lighting changes. Augmentation is **off in the baseline** and its effect is measured in E6. |
| Tokenisation | Not applicable (image data) | – |

### 1.3 Train / validation / test split

- **70 / 15 / 15**, stratified by the 24 species × freshness classes, seed 42 (`scripts/make_split.py` → `data/splits.csv`).
- **Split by photo, not by image.** All crops from one original photo go to the same split. A plain image-level split would have put 301 photos in both train and val/test.
- The **same `splits.csv` is used for every experiment.**

| Freshness | Train | Val | Test |
|---|---:|---:|---:|
| Highly fresh | 1,248 | 268 | 248 |
| Fresh | 930 | 198 | 192 |
| Not fresh | 916 | 197 | 193 |
| **Total** | **3,094 (70.5%)** | **663 (15.1%)** | **633 (14.4%)** |

Remaining leakage risk: 5 test images still have a near-duplicate (dHash ≤ 2) in train, because the same fish was photographed on another day. That is 0.8% of the test set.

---

## 2. Model Construction

### 2.1 Baseline architecture: `BaselineCNN` (trained from scratch)

```
Input 3×128×128 (normalised RGB)
→ [Conv3×3(32) → BatchNorm → ReLU → MaxPool2]   → 32×64×64
→ [Conv3×3(64) → BatchNorm → ReLU → MaxPool2]   → 64×32×32
→ [Conv3×3(128)→ BatchNorm → ReLU → MaxPool2]   → 128×16×16
→ AdaptiveAvgPool(4×4) → Flatten (2048)
→ FC 256 → ReLU → Dropout 0.5 → FC 3 (logits)
Output: 3 logits → softmax → P(highly fresh), P(fresh), P(not fresh)
Parameters: 618,787 (2.5 MB)
```

Why this design: with only about 3,100 training images, a small 3-block CNN is a sensible starting point. BatchNorm speeds up and stabilises training, and Dropout 0.5 on the dense head limits overfitting.

### 2.2 Training configuration

| Setting | Baseline | Final (tuned) | Reason |
|---|---|---|---|
| Loss | Cross-entropy | Cross-entropy | Standard loss for single-label multi-class classification (negative log-likelihood of the softmax). |
| Optimizer | Adam | AdamW, weight decay 1e-4 | Adam is a robust default. AdamW won experiment E3. |
| Learning rate | 1e-3 | 1e-4 | 1e-3 is the usual Adam default. 1e-4 won experiment E1. |
| Batch size | 32 | 64 | 32 is a common default that fits easily in GPU memory. 64 won experiment E2. |
| Epochs | 30 (fixed) | max 50 + early stopping (patience 7 on val macro-F1) | E5 showed the model was still improving at epoch 30. |
| Checkpoint | best val macro-F1 | best val macro-F1 | Macro-F1 weights all 3 classes equally despite the imbalance. |
| Seed | 42 | 42 | Reproducibility |

**Metrics:** macro-F1 is the main metric. We also report accuracy and **not-fresh recall**, because selling a not-fresh fish as fresh is the most harmful mistake. Every epoch we also log gradient norms (whole model, first conv, last layer) to check for vanishing or exploding gradients.

### 2.3 Other architectures (experiment E7)

| Model | Description | Params |
|---|---|---:|
| Small ResNet | ResNet-18 layout (4 stages × 2 basic blocks, skip connections) at half width (32–256 channels) | 2,795,811 |
| MobileNetV3-small | torchvision implementation, `weights=None`. BatchNorm momentum is set to 0.1 instead of 0.01, because with only about 49 steps per epoch the running statistics did not converge and the model predicted a single class in eval mode. | 1,520,931 |

### 2.4 Pretrained models

**No pretrained weights are used.** All three networks are trained from scratch and all layers are trainable, so nothing is frozen. We chose this so the architecture comparison is fair: every model starts from the same random initialisation and sees the same 3,094 images. An ImageNet-pretrained variant is listed as an optional extension in Section 5.

---

## 3. Experiment Plan

All experiments use the same `data/splits.csv`, seed 42, and select the best epoch on the validation set. **Each experiment changes exactly one variable** relative to its reference run.

| ID | Variable changed | Values tried (reference in bold) | Why |
|---|---|---|---|
| **Baseline** | – | BaselineCNN, Adam, lr 1e-3, batch 32, 30 epochs, no augmentation | Reference point for all experiments |
| E1 | Learning rate | 1e-2, **1e-3**, 1e-4 | Learning rate is usually the most sensitive hyperparameter. Too high gives noisy or unstable training, too low gives slow convergence. |
| E2 | Batch size | 16, **32**, 64 | Trades gradient noise (which can regularise) against stable updates and speed. |
| E3 | Optimizer | **Adam**, AdamW (wd 1e-4), SGD + momentum 0.9 (lr 1e-2)\* | Compares adaptive optimisers, decoupled weight decay as regularisation, and classic SGD. |
| E4 | SGD momentum | 0.0, **0.9**, 0.99 (reference: SGD run from E3) | Shows how momentum affects convergence speed and stability. |
| E5 | Max epochs (+ early stopping, patience 7) | 15, **30**, 50 | Checks whether the model under- or over-trains at 30 epochs. |
| E6 | Data augmentation | **none**, geometric, geometric + colour jitter | Tests whether augmentation reduces overfitting and improves generalisation. |
| E7 | Architecture | **BaselineCNN**, Small ResNet, MobileNetV3-small (all with the final tuned settings) | Tests whether deeper or more efficient architectures beat the simple CNN on a small dataset. |
| E8 (extra) | Augmentation per architecture | none vs geometric, with the final settings for each of the 3 models | Checks whether the E6 conclusion, measured on the baseline only, holds for the other architectures. |

\*SGD needs a larger learning rate than Adam to make progress, so SGD is run with lr 1e-2. Strictly, this changes two things relative to the baseline. The clean one-variable optimizer comparison is Adam vs AdamW, and E4 changes only momentum relative to the SGD run.

**How the final configuration was built:** the best value from E1, E2, E3 and E5 was combined (AdamW, lr 1e-4, batch 64, 50 epochs + early stopping, no augmentation), then used for E7.

---

## 4. Initial Results

All the experiments above **have been run** (more than the required baseline + 1). Hardware: NVIDIA RTX 3060, CUDA 12.4.

### 4.1 Results table: tuning experiments on BaselineCNN (validation set, best epoch)

Parameters: **618,787 for every row** (same architecture).

| Run | Change | Val macro-F1 | Val acc | Val not-fresh recall | Best epoch / run | Train acc at best | Train − val acc gap | Train time (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Baseline** | – | **0.643** | 0.661 | 0.533 | 26 / 30 | 0.727 | 0.066 | 282 |
| E1a | lr 1e-2 | 0.609 | 0.640 | 0.396 | 29 / 30 | 0.657 | 0.018 | 244 |
| E1b | lr 1e-4 | 0.662 | 0.671 | 0.569 | 29 / 30 | 0.782 | 0.111 | 255 |
| E2a | batch 16 | 0.644 | 0.668 | 0.457 | 24 / 30 | 0.700 | 0.032 | 289 |
| E2b | batch 64 | 0.659 | 0.682 | 0.487 | 24 / 30 | 0.747 | 0.065 | 271 |
| E3a | AdamW (wd 1e-4) | **0.671** | **0.691** | **0.589** | 26 / 30 | 0.735 | 0.044 | 284 |
| E3b | SGD (lr 1e-2, m 0.9) | 0.634 | 0.658 | 0.518 | 30 / 30 | 0.707 | 0.049 | 278 |
| E4a | SGD momentum 0.0 | 0.635 | 0.652 | 0.574 | 21 / 30 | 0.714 | 0.062 | 317 |
| E4b | SGD momentum 0.99 | 0.395 | 0.486 | 0.168 | 2 / 30 | 0.480 | −0.006 | 271 |
| E5a | max 15 epochs | 0.619 | 0.640 | 0.467 | 14 / 15 | 0.677 | 0.037 | 135 |
| E5c | max 50 epochs + ES | 0.669 | 0.688 | 0.523 | 35 / 42 (stopped early) | 0.773 | 0.086 | 375 |
| E6a | geometric aug. | 0.622 | 0.644 | 0.442 | 24 / 30 | 0.654 | 0.010 | 378 |
| E6b | geometric + colour aug. | 0.612 | 0.633 | 0.513 | 29 / 30 | 0.629 | −0.005 | 662 |

![Tuning groups](figures/tuning_groups.png)

### 4.2 Results table: architectures with the final settings (E7) and augmentation (E8), validation set

| Model | Aug. | Params | Size (MB) | Val macro-F1 | Val acc | Val not-fresh recall | Best epoch / run | Train acc at best | Gap | Train time (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **BaselineCNN (final)** | none | 618,787 | 2.5 | **0.688** | **0.703** | 0.528 | 49 / 50 | 0.839 | 0.137 | 434 |
| Small ResNet | none | 2,795,811 | 11.2 | 0.580 | 0.605 | 0.609 | 4 / 11 | 0.763 | 0.158 | 146 |
| MobileNetV3-small | none | 1,520,931 | 6.2 | 0.493 | 0.508 | 0.452 | 7 / 14 | 0.797 | 0.289 | 106 |
| BaselineCNN | geometric | 618,787 | 2.5 | 0.617 | 0.635 | 0.497 | 31 / 38 | 0.672 | 0.037 | 448 |
| Small ResNet | geometric | 2,795,811 | 11.2 | 0.669 | 0.685 | **0.690** | 20 / 27 | 0.732 | 0.047 | 367 |
| MobileNetV3-small | geometric | 1,520,931 | 6.2 | 0.632 | 0.649 | 0.518 | 30 / 37 | 0.699 | 0.051 | 388 |

**Test set** (evaluated once per final model, after all choices were made on validation):

| Model | Test acc | Test macro-F1 | Not-fresh recall | Not-fresh precision | CPU ms/image |
|---|---:|---:|---:|---:|---:|
| **BaselineCNN (selected for app)** | **0.728** | **0.721** | 0.611 | 0.837 | 6.1 |
| Small ResNet | 0.624 | 0.606 | 0.710 | 0.542 | 13.6 |
| MobileNetV3-small | 0.513 | 0.501 | 0.482 | 0.454 | 8.2 |

![Confusion matrix, baseline](figures/confusion_matrix_baseline.png)

Of the selected model's 172 test errors, 142 (83%) are between **neighbouring** classes (e.g. fresh ↔ highly fresh). Only 30 are highly fresh ↔ not fresh.

### 4.3 Training and validation curves

![Tuning curves](figures/progress_curves_tuning.png)
![Architecture curves](figures/progress_curves_architectures.png)

(Per-run curves including macro-F1 and gradient norms: `results/tuning/<run>/curves.png` and `results/final/<model>/curves.png`.)

### 4.4 Analysis

**Baseline: stable, mild overfitting, not fully converged.** Training loss falls steadily from 1.03 to 0.56. Validation loss falls until about epoch 15 and then plateaus around 0.76–0.78. At the best epoch, training accuracy is 6.6 points above validation accuracy. Validation F1 is still slowly rising at epoch 30. Gradient norms stay flat at about 2.4–2.7 for all 30 epochs, so there are no vanishing or exploding gradients. Overall the model is stable, slightly overfitting, and limited by capacity and data more than by optimisation.

**Effect of each change:**

- **E1 (learning rate):** lr 1e-4 gives smoother curves and the lowest validation loss (+0.020 F1). lr 1e-2 is noisy and underfits (train acc only 0.66).
- **E2 (batch size):** batch 64 gives a small gain (+0.017 F1) and the run is slightly faster. Batch 16 makes no difference.
- **E3 (optimizer):** **AdamW is the best single change** (+0.028 F1, +0.056 not-fresh recall) with a smaller train–val gap (0.044 vs 0.066), consistent with weight decay acting as regularisation. SGD is slightly worse than Adam.
- **E4 (momentum):** momentum 0.99 makes SGD unstable. The best epoch is epoch 2 and the model stays near chance (F1 0.39) because the effective step size is too large. Momentum 0 and 0.9 perform about the same.
- **E5 (epochs):** 15 epochs underfits (0.619). Allowing up to 50 epochs with early stopping reaches 0.669 (best at epoch 35), which confirms the baseline was not converged at 30.
- **E6 (augmentation):** augmentation **almost removes overfitting** (gap 0.066 → 0.010), but validation F1 **drops** (−0.021 geometric, −0.031 with colour). Within 30 epochs the augmented model **underfits**: the task becomes harder and needs more training. The validation photos also come from the same capture sessions as training, so robustness to new conditions is not rewarded on this split. Colour jitter may also hide the colour and saturation cues that differ between classes.
- **E7 (architecture):** the bigger models **overfit strongly**. Small ResNet reaches 99% training accuracy by epoch 10, while its validation loss rises from epoch 3. MobileNetV3-small's validation loss climbs to 2.8. With about 3,100 training images, the 619k-parameter baseline generalises best (val F1 0.688, test F1 0.721) and is also the smallest and fastest model.
- **E8 (augmentation per model):** geometric augmentation, which hurt the baseline, **is exactly what the larger models need**. Small ResNet improves 0.580 → 0.669 val F1 and MobileNet 0.493 → 0.632, and both train–val gaps shrink to about 0.05. So the "best value per group" found on the baseline **does not transfer** to the other architectures.

**Caveats:** all results use a single seed, and the validation set has 663 images. Differences below about 0.02 F1 may be noise and should not be over-interpreted.

**Leakage sanity check:** we retrained the baseline on a plain image-level split. Validation F1 was 0.616 (vs 0.643 with the photo-grouped split), so in this case the shared photos did not inflate the score. We keep the photo-grouped split because it is the more honest choice.

---

## 5. Next Steps (before final submission)

**Remaining experiments and improvements**

1. **Repeat key runs with 3 seeds** (baseline, final baseline, ResNet + augmentation) and report mean ± std, so we can tell whether the 0.01–0.03 F1 differences are real.
2. **Tune each architecture separately.** E8 shows the larger models need augmentation. Next we will try ResNet and MobileNet with augmentation plus stronger regularisation (dropout before the classifier, higher weight decay) and a learning-rate schedule (cosine or ReduceLROnPlateau). All of this will be decided on validation only.
3. **Longer training with augmentation for the baseline.** The baseline underfit with augmentation at 30 epochs. Running up to 80–100 epochs with early stopping would check whether augmentation then pays off.
4. **Improve not-fresh recall** (currently 0.61 on test, the most important safety metric). Options: class-weighted cross-entropy, tuning the not-fresh probability threshold on validation (the app already warns when P(not fresh) ≥ 0.30), and measuring the recall/precision trade-off.
5. **Robustness to lighting.** On the perturbed test set, the selected model drops to 0.53 accuracy on darker images and 0.39 on low-contrast images. Targeted brightness and contrast augmentation will be tested as a fix.
6. **Optional: transfer learning.** Fine-tune an ImageNet-pretrained MobileNetV3-small (first freeze the backbone and train the head, then unfreeze the last blocks) and compare it with the from-scratch models.
7. **Interpretability.** Use Grad-CAM (already implemented, `scripts/gradcam.py`) to check whether the model looks at the eye (cornea and pupil cloudiness) or at the background, which bears on the capture-day bias in Section 1.1.

**Application / MVP**

- **Current state:** a Gradio web app (`app/`) runs locally. The user uploads or takes a photo, crops it to the eye in the built-in editor, and the image is resized to 128 × 128, normalised and passed to the BaselineCNN. The app shows the three class probabilities and a verdict. It shows an extra warning when P(not fresh) ≥ 30% and a low-confidence note when the top class is below 50%. Inference takes about 6 ms per image on CPU, and the model file is 2.5 MB.
- **To do:** deploy `app/` to Hugging Face Spaces (free CPU tier), test it on phones with real market photos, add example images and a short guide on how to crop, and update the model if a better one comes out of steps 1–4.

**Report:** finish the technical report, check every number against `results/`, write the discussion in our own words, and complete the AI usage log.
