#!/usr/bin/env bash
#SBATCH --job-name=scope_ensemble
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --account=uit
#SBATCH --partition=normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --gres=gpu:2g.35gb:1

set -euo pipefail
ROOT="${SLURM_SUBMIT_DIR:?Submit using scripts/submit_scope_ensemble.sh}"
cd "$ROOT"
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
if [[ ! "${RUN_TAG:-}" =~ ^[A-Za-z0-9_-]+$ ]]; then
  echo "[error] Missing/invalid RUN_TAG" >&2; exit 2
fi
RUN="runs/scope_ensemble/$RUN_TAG"
test -f "$RUN/manifest.json"
source "/datastore/$USER/venv/bin/activate"
export HF_HOME="/datastore/$USER/models/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_XET_CACHE="$HF_HOME/xet"
export PYTHONPATH="$ROOT/.scope_deps${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
mkdir -p "$HF_HUB_CACHE" "$HF_XET_CACHE"
exec 8>"$RUN/.write.lock"
flock -n 8 || { echo "[error] Another job owns $RUN" >&2; exit 2; }
echo "[scope] job=$SLURM_JOB_ID run=$RUN cache=$HF_HUB_CACHE"
python -B -m scope_ensemble.core verify --run "$RUN"
python -c 'import torch, transformers, sentencepiece, google.protobuf; print("torch",torch.__version__,"transformers",transformers.__version__); assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))'
nvidia-smi
python -B -m scope_ensemble.train --run "$RUN"
