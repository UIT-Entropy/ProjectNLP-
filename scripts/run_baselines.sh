#!/usr/bin/env bash
#SBATCH --job-name=baselines
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --account=uit
#SBATCH --partition=normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --gres=gpu:2g.35gb:1
#SBATCH --array=0-5%1

set -euo pipefail

ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
if [ ! -f "$ROOT/src/baseline/runtime.py" ] || [ ! -f "$ROOT/src/baseline_context/schema.py" ]; then
  echo "[error] Submit from the project root containing both baseline packages." >&2
  exit 2
fi
task="${SLURM_ARRAY_TASK_ID:-}"
if [[ ! "$task" =~ ^[0-5]$ ]]; then
  echo "[error] Use sbatch with array indices 0 through 5." >&2
  exit 2
fi
pairs=(baseline:en baseline:it baseline:nl baseline_context:en baseline_context:it baseline_context:nl)
pair="${pairs[$task]}"
package="${pair%%:*}"
language="${pair##*:}"

VENV="${VENV_DIR:-/datastore/$USER/venv}"
export HF_HOME="/datastore/$USER/models/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_XET_CACHE="$HF_HOME/xet"
if [ ! -f "$VENV/bin/activate" ]; then
  echo "[error] Existing venv not found: $VENV" >&2
  exit 2
fi
source "$VENV/bin/activate"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
cd "$ROOT"
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
if [ -z "${RUN_TAG:-}" ] || [ ! -f "runs/$RUN_TAG/manifest.json" ]; then
  echo "[error] Missing prepared run manifest. Submit with: RUN_TAG=review_v2 bash scripts/submit_baselines.sh" >&2
  exit 2
fi
OUTPUT_ROOT="$package/outputs/$language"
if [ -n "${RUN_TAG:-}" ]; then
  if [[ ! "$RUN_TAG" =~ ^[A-Za-z0-9_-]+$ ]]; then
    echo "[error] RUN_TAG may contain letters, digits, underscores and hyphens only." >&2
    exit 2
  fi
  OUTPUT_ROOT="$OUTPUT_ROOT/$RUN_TAG"
fi
mkdir -p "$HF_HUB_CACHE" "$HF_XET_CACHE" "$OUTPUT_ROOT"
# Kernel-backed lock is released even when Slurm terminates the job.
exec 9>"$OUTPUT_ROOT/.write.lock"
if ! flock -n 9; then
  echo "[error] Another job is writing this output directory: $OUTPUT_ROOT" >&2
  exit 2
fi
graph_prefix=graphs
if [ "$package" = baseline_context ]; then
  graph_prefix=context_graphs
fi
GRAPHS="$OUTPUT_ROOT/${graph_prefix}_${language}_test_v8.jsonl"
PREDICTIONS="$OUTPUT_ROOT/predictions_${language}_test_v8.jsonl"

MODEL="${MODEL_ID:-Qwen/Qwen2.5-14B-Instruct}"
DATA="${DATA_ARCHIVE:-archive}"
pipeline_args=()
if [ -n "${SMOKE_LIMIT:-}" ]; then
  if [[ ! "$SMOKE_LIMIT" =~ ^[1-9][0-9]*$ ]]; then
    echo "[error] SMOKE_LIMIT must be a positive integer." >&2
    exit 2
  fi
  pipeline_args+=(--limit "$SMOKE_LIMIT")
fi

echo "Job=${SLURM_ARRAY_JOB_ID}_${task} Package=$package Language=$language Model=$MODEL"
echo "HF_HOME=$HF_HOME HF_HUB_CACHE=$HF_HUB_CACHE"
echo "SMOKE_LIMIT=${SMOKE_LIMIT:-full} CONTEXT_FAILURE_POLICY=${CONTEXT_FAILURE_POLICY:-error}"
which python
nvidia-smi

preflight_args=()
if [ -n "${RUN_TAG:-}" ] && [ -f "runs/$RUN_TAG/manifest.json" ]; then
  preflight_args+=(--verify-manifest "runs/$RUN_TAG/manifest.json")
fi
python -m baseline.preflight --data "$DATA" --gpu "${preflight_args[@]}"
python -m baseline.pipeline --package "$package" --language "$language" --data "$DATA" \
  --graphs "$GRAPHS" --predictions "$PREDICTIONS" --model "$MODEL" \
  --graph-tokens "${GRAPH_MAX_NEW_TOKENS:-4096}" --reason-tokens "${REASON_MAX_NEW_TOKENS:-512}" \
  --smoke-first "${SMOKE_FIRST:-2}" --failure-policy "${CONTEXT_FAILURE_POLICY:-error}" "${pipeline_args[@]}"
