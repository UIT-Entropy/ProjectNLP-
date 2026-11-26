#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
[[ "$#" -eq 0 ]] || { echo 'No sbatch flags: one non-array job only'; exit 2; }
source "/datastore/$USER/venv/bin/activate"
export PYTHONPATH="$ROOT/.scope_deps${PYTHONPATH:+:$PYTHONPATH}"
export RUN_TAG="${RUN_TAG:-scope_fixes_v1}"
[[ "$RUN_TAG" =~ ^[A-Za-z0-9_-]+$ ]] || exit 2
mkdir -p logs runs/scope_fixes
exec 9>runs/scope_fixes/.submit.lock
flock -n 9 || exit 2
RUN="runs/scope_fixes/$RUN_TAG"
[[ ! -e "$RUN" ]] || { echo 'Run exists; inspect job_id.txt, do not resubmit'; exit 2; }
args=()
[[ -z "${REVIEWED_PAIRS:-}" ]] || args+=(--pairs "$REVIEWED_PAIRS")
[[ -z "${REVIEWED_EVIDENCE:-}" ]] || args+=(--evidence "$REVIEWED_EVIDENCE")
python -B -m scope_fixes.suite prepare --run "$RUN" "${args[@]}"
job_id="$(sbatch --parsable --export=ALL --chdir="$ROOT" scripts/run_scope_fixes.sh)"
printf '%s\n' "$job_id" > "$RUN/submission_response.txt"
[[ "$job_id" =~ ^[0-9]+(\;[A-Za-z0-9._-]+)?$ ]] || { echo 'Check queue before retry'; exit 2; }
printf '%s\n' "$job_id" > "$RUN/job_id.txt"
echo "ONE_JOB=$job_id RUN=$RUN"
