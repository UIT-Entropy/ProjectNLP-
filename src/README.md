# Python modules

Run commands from the repository root after loading `scripts/env.ps1` (PowerShell)
or `scripts/env.sh` (Bash). Imports keep their existing package names; `src` is
the source directory, not a new prefix for `python -m` commands.

## Current workflow

| Module | Responsibility |
|---|---|
| `src/data_curation/task_c_data.py` | Frozen data export, split manifest and train folds |
| `src/data_curation/rationale_protocol.py` | Label-blind generation packages and output validation |
| `src/bedrock_bench/task_c_prompt.py` | Four prompt baselines and context ablation |
| `src/baseline/metrics.py` | Shared scope/identity metrics |
| `scope_audit/` | OOF scope suspicion ranking; not automatic gold correction |

The [generation plan](../data/reasoning_data/plan.md) is the teammate handoff.
The [experiment protocol](../docs/EXPERIMENT_PROTOCOL.md) defines the next runs.
Joint student training and the full experiment runner remain planned.

## Historical experiments and supporting code

| Packages | Purpose |
|---|---|
| `baseline/`, `baseline_context/` | Ordinary and context graph pipelines; shared runtime/metrics |
| `api_teacher/`, `teacher_benchmark/`, other `bedrock_bench/` modules | Earlier teacher/API protocols |
| `scope_ensemble/` | Scope encoders and shared data/fold utilities |
| `scope_strategies/`, `scope_trials/`, `scope_fixes/` | Earlier scope training comparisons |
| Other `data_curation/` modules | Earlier guideline calibration and curated-data workflows |

These modules have shared imports, so their names are retained instead of being
renamed or copied into another legacy package. Original outputs and private audit
files stay at their old ignored paths. New source configs use `src/<package>/`.
Source hashes change after relocation: create fresh runs; do not rewrite old
manifests to bypass frozen-run checks. Keep an earlier checkout for old run resumes.
