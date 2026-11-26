#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
source "/datastore/$USER/venv/bin/activate"
export PYTHONPATH="$ROOT/.scope_deps${PYTHONPATH:+:$PYTHONPATH}"
export RUN_TAG="${RUN_TAG:-scope_trials_v1}"
[[ "$RUN_TAG" =~ ^[A-Za-z0-9_-]+$ ]] || exit 2
command -v sbatch >/dev/null
command -v flock >/dev/null
if [ "$#" -ne 0 ]; then echo '[error] This wrapper accepts no sbatch flags; exactly one non-array job'; exit 2; fi
mkdir -p logs runs/scope_trials
exec 9>runs/scope_trials/.submit.lock
flock -n 9 || { echo '[error] Submission in progress'; exit 2; }
RUN="runs/scope_trials/$RUN_TAG"
if [ -e "$RUN" ]; then echo "[error] Existing run $RUN; check job_id.txt and queue, no duplicate submission"; exit 2; fi
python -B -m scope_trials.suite prepare --run "$RUN" --data archive
job_id="$(sbatch --parsable --export=ALL --chdir="$ROOT" scripts/run_scope_trials.sh)"
printf '%s\n' "$job_id" > "$RUN/submission_response.txt"
[[ "$job_id" =~ ^[0-9]+(\;[A-Za-z0-9._-]+)?$ ]] || { echo '[error] Unexpected response; check queue before retry'; exit 2; }
printf '%s\n' "$job_id" > "$RUN/job_id.txt"
echo "[submitted] ONE_JOB=$job_id RUN_TAG=$RUN_TAG"
