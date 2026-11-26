#!/usr/bin/env bash
#SBATCH --job-name=scope_languages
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
cd "${SLURM_SUBMIT_DIR:?}"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
[[ "${RUN_TAG:-}" =~ ^[A-Za-z0-9_-]+$ ]] || exit 2
source "/datastore/$USER/venv/bin/activate"
export PYTHONPATH="$PWD/.scope_deps${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME="/datastore/$USER/models/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_XET_CACHE="$HF_HOME/xet"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
RUN="runs/scope_strategies/$RUN_TAG"
test -f "$RUN/manifest.json"
exec 8>"$RUN/.write.lock"
flock -n 8 || { echo '[error] Another writer owns this run'; exit 2; }
echo "[scope_languages] job=$SLURM_JOB_ID run=$RUN cache=$HF_HUB_CACHE"
python -B -m scope_strategies.pipeline verify --run "$RUN"
python -B -m scope_strategies.pipeline train --run "$RUN"
