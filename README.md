# ProjectNLP

## Repository structure

```text
data/
  raw_data/          Local source data and snapshot metadata
  reasoning_data/    Generation plan and local reasoning outputs
prompts/             Shared guidelines and prompt templates
data_curation/       Data preparation, split manifests and folds
bedrock_bench/       Prompt baseline experiments
baseline/            Graph baseline and shared evaluation
baseline_context/    Context graph baseline
api_teacher/         Teacher inference
teacher_benchmark/   Teacher evaluation
scope_audit/         Out-of-fold scope audit
scope_ensemble/      Scope model training and ensembling
scope_fixes/         Scope improvement experiments
scope_strategies/    Scope training strategies
scope_trials/        Scope experiment runner
scripts/             Run and submission scripts
docs/                Setup and run guides
```

Start with the [data layout](data/raw_data/README.md) and the [generation plan](data/reasoning_data/plan.md). Dataset files, generated outputs, and credentials are stored locally.
