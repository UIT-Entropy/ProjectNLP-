#!/usr/bin/env bash
# Local shell integration test. All sbatch/python/nvidia-smi calls are mocks.
set -euo pipefail
if ! command -v flock >/dev/null; then
  echo 'SKIP: shell integration requires flock (run on Linux); no job was submitted.'
  exit 77
fi
SOURCE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TEST_ROOT="$(mktemp -d /tmp/qwen-slurm-test.XXXXXX)"
mkdir -p "$TEST_ROOT/scripts" "$TEST_ROOT/src/baseline" "$TEST_ROOT/src/baseline_context" "$TEST_ROOT/bin" "$TEST_ROOT/venv/bin"
cp "$SOURCE_ROOT/scripts/submit_baselines.sh" "$SOURCE_ROOT/scripts/run_baselines.sh" "$TEST_ROOT/scripts/"
touch "$TEST_ROOT/src/baseline/runtime.py" "$TEST_ROOT/src/baseline_context/schema.py"
printf 'true\n' > "$TEST_ROOT/venv/bin/activate"
cat > "$TEST_ROOT/bin/python" <<'MOCK'
#!/usr/bin/env bash
printf '%s\n' "$*" >> "$MOCK_CALLS"
previous=""
for arg in "$@"; do
  if [ "$previous" = --write-manifest ]; then printf '{}\n' > "$arg"; fi
  previous="$arg"
done
MOCK
cat > "$TEST_ROOT/bin/sbatch" <<'MOCK'
#!/usr/bin/env bash
printf 'submit\n' >> "$MOCK_SUBMITS"
printf '9999\n'
MOCK
printf '#!/usr/bin/env bash\ntrue\n' > "$TEST_ROOT/bin/nvidia-smi"
chmod +x "$TEST_ROOT/bin/"*
export PATH="$TEST_ROOT/bin:$PATH"
export VENV_DIR="$TEST_ROOT/venv"
export MOCK_CALLS="$TEST_ROOT/calls.txt"
export MOCK_SUBMITS="$TEST_ROOT/submits.txt"
export RUN_TAG=integration
cd "$TEST_ROOT"
bash scripts/submit_baselines.sh > submit.log
if bash scripts/submit_baselines.sh > duplicate.log 2>&1; then
  echo 'FAIL: duplicate submission was accepted' >&2
  exit 1
fi
test "$(wc -l < "$MOCK_SUBMITS")" -eq 1
test "$(cat runs/integration/job_id.txt)" = 9999
# Redirect task data/cache writes inside this temporary test tree.
export USER="qwen_mock_${BASHPID}"
# The production script deliberately pins /datastore/$USER; intercept mkdir for
# those cache paths only, while retaining native mkdir for the test output tree.
mkdir() {
  local arg
  local kept=()
  for arg in "$@"; do
    case "$arg" in /datastore/*) ;; *) kept+=("$arg");; esac
  done
  command mkdir "${kept[@]}"
}
export -f mkdir
packages=(baseline baseline baseline baseline_context baseline_context baseline_context)
languages=(en it nl en it nl)
for index in 0 1 2 3 4 5; do
  export PROJECT_ROOT="$TEST_ROOT" SLURM_ARRAY_TASK_ID="$index" SLURM_ARRAY_JOB_ID=9999
  bash scripts/run_baselines.sh > "task_${index}.log"
  grep -F -- "--package ${packages[$index]} --language ${languages[$index]}" "$MOCK_CALLS" >/dev/null
done
test "$(grep -c 'baseline.pipeline' "$MOCK_CALLS")" -eq 6
# The real flock must reject a second writer for the same task output.
(
  exec 8>baseline/outputs/en/integration/.write.lock
  flock -n 8
  export SLURM_ARRAY_TASK_ID=0
  if bash scripts/run_baselines.sh > locked.log 2>&1; then
    echo 'FAIL: concurrent output writer was accepted' >&2
    exit 1
  fi
)
echo "PASS: one mocked submission, duplicate blocked, six task routes, concurrent writer blocked. Evidence: $TEST_ROOT"
