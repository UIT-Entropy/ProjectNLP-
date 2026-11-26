#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
source "/datastore/$USER/venv/bin/activate"
export PYTHONPATH="$ROOT/.scope_deps${PYTHONPATH:+:$PYTHONPATH}"
export RUN_TAG="${RUN_TAG:-scope_lang_v1}"
if [[ ! "$RUN_TAG" =~ ^[A-Za-z0-9_-]+$ ]]; then exit 2; fi
command -v sbatch >/dev/null
mkdir -p logs runs/scope_strategies
exec 9>runs/scope_strategies/.submit.lock
flock -n 9 || { echo '[error] Submission already in progress'; exit 2; }
RUN="runs/scope_strategies/$RUN_TAG"
if [ -e "$RUN" ]; then echo "[error] Existing run $RUN; inspect job_id.txt and queue"; exit 2; fi
python -B -m scope_strategies.pipeline prepare --run "$RUN" --data archive --selection-run runs/scope_ensemble/scope_v1
job_id="$(sbatch --parsable --export=ALL --chdir="$ROOT" "$@" scripts/run_scope_strategies.sh)"
printf '%s\n' "$job_id" > "$RUN/submission_response.txt"
if [[ ! "$job_id" =~ ^[0-9]+(\;[A-Za-z0-9._-]+)?$ ]]; then echo '[error] Inspect queue before retrying'; exit 2; fi
printf '%s\n' "$job_id" > "$RUN/job_id.txt"
echo "[submitted] RUN_TAG=$RUN_TAG JOB_ID=$job_id"
