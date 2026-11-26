#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME="/datastore/$USER/models/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_XET_CACHE="$HF_HOME/xet"
export PYTHONUNBUFFERED=1
export PYTHONPATH="$ROOT/.scope_deps${PYTHONPATH:+:$PYTHONPATH}"
source "/datastore/$USER/venv/bin/activate"
export RUN_TAG="${RUN_TAG:-scope_v1}"
if [[ ! "$RUN_TAG" =~ ^[A-Za-z0-9_-]+$ ]]; then
  echo "[error] Invalid RUN_TAG" >&2; exit 2
fi
command -v sbatch >/dev/null
command -v flock >/dev/null
python -c 'import sentencepiece, google.protobuf; print("[dependencies] PASS")'
mkdir -p logs runs/scope_ensemble
exec 9>runs/scope_ensemble/.submit.lock
flock -n 9 || { echo "[error] Another scope submission is being prepared" >&2; exit 2; }
RUN="runs/scope_ensemble/$RUN_TAG"
if [ -e "$RUN" ]; then
  echo "[error] Run already exists: $RUN. Check job_id.txt and squeue; do not submit duplicates." >&2
  exit 2
fi
python -B -m scope_ensemble.core prepare --run "$RUN" --data archive --config "${SCOPE_CONFIG:-src/scope_ensemble/config.json}"
job_id="$(sbatch --parsable --export=ALL --chdir="$ROOT" "$@" scripts/run_scope_ensemble.sh)"
if [[ ! "$job_id" =~ ^[0-9]+(\;[A-Za-z0-9._-]+)?$ ]]; then
  printf '%s\n' "$job_id" > "$RUN/submission_response.txt"
  echo "[error] Unexpected sbatch response; inspect queue before retrying." >&2; exit 2
fi
printf '%s\n' "$job_id" > "$RUN/job_id.txt"
echo "[submitted] RUN_TAG=$RUN_TAG JOB_ID=$job_id"
