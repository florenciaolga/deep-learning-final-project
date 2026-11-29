# Detecting Fish Freshness from Eye Images (Group 7, LF01)

COMP6826001 Deep Learning final project. A CNN predicts **highly fresh / fresh /
not fresh** from one photo of a fish eye. Built with **PyTorch only** (no TensorFlow
or Keras).

Dataset: *Freshness of the Fish Eyes (FFE)*, Prasetyo et al. (2022), Mendeley Data,
<https://doi.org/10.17632/xzyx7pbr3w.1>. Put the 24 class folders in `Dataset/`.

## Setup (Windows, Python 3.11)

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
.venv\Scripts\python -m pip install -r requirements.txt
```

Without an NVIDIA GPU, install plain `torch torchvision` instead. Everything still
runs, but training is much slower.

## Run everything in order

```powershell
.venv\Scripts\python scripts\check_data.py              # data audit -> results/data_check/
.venv\Scripts\python scripts\make_split.py              # 70/15/15 split + train mean/std -> data/
.venv\Scripts\python scripts\tuning.py                  # groups A-F on the baseline -> results/tuning/
.venv\Scripts\python scripts\tuning.py --leakage-check  # photo-grouped vs image-level split
.venv\Scripts\python scripts\run_models.py              # 3 models with the best settings -> results/final/
.venv\Scripts\python scripts\test_final.py              # test set ONCE, cost, robustness, copy model to app/
.venv\Scripts\python scripts\gradcam.py                 # Grad-CAM heatmaps
.venv\Scripts\python scripts\run_augmentation_extra.py --models baseline resnet mobilenet  # extra experiment
.venv\Scripts\python scriptsun_improve.py              # improvement experiment -> results/improve/
.venv\Scripts\jupyter nbconvert --to notebook --execute --inplace notebooks\figures.ipynb
```

Run the app locally:

```powershell
cd app; ..\.venv\Scripts\python app.py
```

## Folder layout

| Folder | What is in it |
|---|---|
| `Dataset/` | original images, never edited |
| `data/` | `splits.csv` (which image is train/val/test), `preprocess.json` (size, mean/std) |
| `src/` | shared code: `config`, `data`, `models`, `train`, `evaluate`, `utils` |
| `scripts/` | the steps of the workflow, run in the order shown above |
| `configs/` | one YAML file per experiment; `base:` inherits from another config |
| `results/` | everything written by the scripts (never typed by hand) |
| `results/improve/` | improvement experiment (see below): `comparison.csv`, `val_summary.csv`, one folder per run |
| `notebooks/figures.ipynb` | report figures and tables built from `results/` |
| `app/` | Gradio app; this folder alone is uploaded to Hugging Face Spaces |
| `report/` | technical report draft, figures, AI usage log |

## Improvement experiment (after the main results)

`scripts/run_improve.py` checks whether longer training, a tuned learning rate and
a larger input size improve the three models. Every choice is made on **validation
macro F1**. The test set is scored once, only for each model's validation winner.
`results/final/` and the deployed app are **not** changed by this experiment.

| Stage | Model | What changes | Candidates |
|---|---|---|---|
| 1 | Baseline (no aug) | max epochs | 50 (main result), 100 (patience 15) |
| 2 | ResNet, MobileNet (geometric aug) | learning rate | 1e-4 (extra aug run), 3e-4, 1e-3 |
| 3 | all three | input size | 128 (stage 1/2 winner), 224; plus ResNet 224 px with a 100-epoch cap |

Configs: `configs/improve_*.yaml` (the `improve_<model>_img224.yaml` files are
written by the script). Small code change for this: `eval_transform`,
`evaluate_split`, `robustness_eval` and the validation loader now use the model's
`img_size` instead of always 128.

Test-set results (`results/improve/comparison.csv`):

| Model | Setting | Test acc | Test macro F1 | Not-fresh recall | Before (test macro F1) |
|---|---|---|---|---|---|
| Baseline CNN | 100 epochs, 128 px | 0.735 | 0.725 | 0.674 | 0.721 (main result) |
| Small ResNet | geo aug, lr 3e-4, **224 px, 100 epochs** | **0.739** | **0.736** | 0.710 | 0.606 (main) / 0.680 (extra aug) |
| MobileNetV3-small | geo aug, lr 1e-3, 224 px | 0.698 | 0.685 | 0.653 | 0.501 (main) / 0.668 (extra aug) |

What we learned:

- Longer training (baseline) and a higher learning rate (ResNet, MobileNet with
  augmentation) both helped. lr 1e-4 was too small once augmentation was added.
- 224 px helped MobileNet (designed for 224 px input). For ResNet it only helped
  once the epoch cap was raised: at 50 epochs it was cut off at epoch 47 while still
  improving; with 100 epochs it stopped early at 65 (best epoch 58).
- 224 px costs 3-4x the training time of 128 px.

Be honest about these limits in the report:

- The ResNet 224 px / 100-epoch run was added **after** the test scores of the other
  winners were seen. It was still chosen on validation, but it is a follow-up run.
- One seed per setting. The ResNet vs baseline gap (0.011 macro F1) is small and
  may not hold across seeds.
- The `best.pt` checkpoints are not in git (`*.pt` is ignored), so other members
  must re-run `run_improve.py` or get the files from the shared drive to load these
  models. To deploy ResNet 224 px, replace `app/model.pt` **and** set `img_size` to
  224 in `app/preprocess.json`.

## Rules for the team

- Every number in the report must come from a file in `results/`. That file is the
  proof the experiment really ran.
- The test set is evaluated **once** per final model (`test_final.py` refuses to
  re-test unless you pass `--force`). All choices are made on the validation set.
- Log every AI use in `report/ai_usage_log.md` (date, tool, purpose, how you checked it).

## Deploying to Hugging Face Spaces

1. Create a new Space (SDK: Gradio, hardware: CPU basic).
2. Upload **the contents of `app/`** (`app.py`, `inference.py`, `models.py`,
   `model.pt`, `preprocess.json`, `requirements.txt`, `README.md`).
3. Wait for the build, then open the Space URL on a phone.
