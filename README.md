# Detecting Fish Freshness from Eye Images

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
.venv\Scripts\python scripts
un_improve.py              # improvement experiment -> results/improve/
.venv\Scripts\jupyter nbconvert --to notebook --execute --inplace notebooks\figures.ipynb
```

Run the app locally:

```powershell
cd app; ..\.venv\Scripts\python app.py
```
