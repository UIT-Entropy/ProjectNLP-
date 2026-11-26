#!/usr/bin/env bash
#SBATCH --job-name=scope_audit
#SBATCH --account=uit
#SBATCH --partition=normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --gres=gpu:2g.35gb:1
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from project root}"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
source /datastore/$USER/venv/bin/activate
export PYTHONPATH="/datastore/$USER/projects/qwen_graph_builder/.scope_deps:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME="/datastore/$USER/models/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_XET_CACHE="$HF_HOME/xet"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
mkdir -p "$HF_HUB_CACHE" "$HF_XET_CACHE"
RUN_DIR="${SCOPE_AUDIT_RUN:-runs/scope_audit/scope_all_train_v1}"
python -B -m scope_audit.core verify --run "$RUN_DIR"
nvidia-smi
python -u -B -m scope_audit.train --run "$RUN_DIR"
