#!/usr/bin/env bash
#SBATCH --job-name=baselines
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --account=uit
#SBATCH --partition=normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --gres=gpu:2g.35gb:1

set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
source "${VENV_DIR:-/datastore/$USER/venv}/bin/activate"
set -u
source scripts/env.sh
export HF_HOME="/datastore/$USER/models/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_XET_CACHE="$HF_HOME/xet"
mkdir -p "$HF_HUB_CACHE" "$HF_XET_CACHE"
exec python -u -B -m baseline.runner "$@"
