#!/usr/bin/env bash
# Lightweight preparation on the login node; inference is submitted to Slurm.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
source "${VENV_DIR:-/datastore/$USER/venv}/bin/activate"
export PYTHONUNBUFFERED=1
export RUN_TAG="${RUN_TAG:-review_v2}"
export CONTEXT_FAILURE_POLICY="${CONTEXT_FAILURE_POLICY:-error}"
export GRAPH_MAX_NEW_TOKENS="${GRAPH_MAX_NEW_TOKENS:-4096}"
export REASON_MAX_NEW_TOKENS="${REASON_MAX_NEW_TOKENS:-512}"
export SMOKE_FIRST="${SMOKE_FIRST:-2}"
if [[ ! "$RUN_TAG" =~ ^[A-Za-z0-9_-]+$ ]]; then
  echo "[error] Invalid RUN_TAG" >&2
  exit 2
fi
command -v sbatch >/dev/null
command -v flock >/dev/null
mkdir -p logs runs
# Atomic marker stays after submission or an interrupted submit, preventing a
# repeated paste from submitting the same experiment again.
if ! mkdir "runs/$RUN_TAG" 2>/dev/null; then
  echo "[stop] RUN_TAG=$RUN_TAG already has a submission/preparation marker." >&2
  if [ -f "runs/$RUN_TAG/job_id.txt" ]; then
    echo "Recorded job: $(cat "runs/$RUN_TAG/job_id.txt")" >&2
  fi
  echo "Check squeue/logs first. Use a NEW RUN_TAG for an intentional new run." >&2
  exit 2
fi
echo "[prepare] Checking pinned data and recording code/config; no GPU model is loaded."
python -m baseline.preflight --data "${DATA_ARCHIVE:-archive}" --write-manifest "runs/$RUN_TAG/manifest.json"
echo "[submit] Sending ONE array submission to Slurm; wait for the printed job ID."
job_id=$(sbatch --parsable --export=ALL --chdir="$ROOT" "$@" scripts/run_baselines.sh)
job_pattern='^[0-9]+(;[^[:space:]]+)?$'
if [[ ! "$job_id" =~ $job_pattern ]]; then
  printf '%s\n' "$job_id" > "runs/$RUN_TAG/submission_response.txt"
  echo "[stop] Unexpected sbatch response; check squeue before any further submission. The marker was kept." >&2
  exit 2
fi
printf '%s\n' "$job_id" > "runs/$RUN_TAG/job_id.txt"
printf '[submitted] RUN_TAG=%s JOB_ID=%s\n' "$RUN_TAG" "$job_id"
printf 'Check queue: squeue -j %s\n' "${job_id%%;*}"
