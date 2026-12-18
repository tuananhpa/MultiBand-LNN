#!/usr/bin/env bash
# Kaggle setup (notebook cell 1): packages, GPU, MUSDB18-HQ under /kaggle/input, GitHub token, MLflow.
#
#   !bash /kaggle/working/MultiBand-LNN/script/setup_kaggle.sh
#
# Env, each one optional:
#   DAGSHUB_USER + DAGSHUB_TOKEN           curves and scores live on MLflow (or MLFLOW_TRACKING_URI: another server)
#   GITHUB_TOKEN                           results and checkpoints -> your repository
#   SHEET_URL                              every step, score and error live -> Google Sheet (script/google_sheet.gs)
#   OVERLEAF_TOKEN + OVERLEAF_PROJECT_ID   tables and figures -> Overleaf

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
. script/_lib.sh

[ -f "$SESSION_START" ] || date +%s > "$SESSION_START"
say "setup · kaggle"
pip install -q museval mlflow requests
gpu_check
data_check
github_check
mlflow_check
python -m mbda.status
sheet_check
say "setup done: now cell 2 (script/run.sh --platform kaggle --model ... --seed ... --name ...)"
