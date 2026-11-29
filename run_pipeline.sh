#!/bin/bash
# Runs the experiments in order: tuning -> leakage check -> final models -> test -> Grad-CAM.
# Run check_data.py and make_split.py first. Logs to results/pipeline.log when redirected.
set -e
cd "$(dirname "$0")"
PY=./.venv/Scripts/python
export PYTHONIOENCODING=utf-8 PYTHONWARNINGS=ignore
$PY scripts/tuning.py
$PY scripts/tuning.py --leakage-check
$PY scripts/run_models.py
$PY scripts/test_final.py
$PY scripts/gradcam.py
echo PIPELINE_DONE
