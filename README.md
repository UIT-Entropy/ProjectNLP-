# ProjectNLP — StereoQueerEval Task C

Multilingual target classification for hateful YouTube comments in English, Italian and Dutch. The system predicts scope (`individual` or `group`) and a set of LGBTQIA+ identity labels from the video title, description and comment.

## Repository layout

| Module | Responsibility |
|---|---|
| [data/raw_data](data/raw_data/README.md) | Local dataset location, source and snapshot hashes |
| [data/reasoning_data](data/reasoning_data/plan.md) | Teacher generation plan and local JSONL intake |
| [prompts](prompts/README.md) | Task C guideline and generation prompts, graph templates and historical Bedrock prompts |
| [data_curation](data_curation/) | Reproduce dataset exports, split manifests and grouped training folds |
| [bedrock_bench](bedrock_bench/) | Prompt-only baseline rendering and Bedrock evaluation |
| [baseline](baseline/README.md) and [baseline_context](baseline_context/README.md) | Graph baselines and shared target evaluation |
| [scope_audit](scope_audit/README.md) | Grouped out-of-fold scope audit |
| [scope_ensemble](scope_ensemble/README.md), [scope_fixes](scope_fixes/), [scope_strategies](scope_strategies/), [scope_trials](scope_trials/) | Encoder training and scope experiments |
| [api_teacher](api_teacher/) and [teacher_benchmark](teacher_benchmark/) | Teacher inference and evaluation |
| [scripts](scripts/) and [docs](docs/) | HPC entry points and run guides |

## Rebuild the data exports

Place the nine authorized v8 TSVs in `data/raw_data/`, as described in its README. Run from the repository root:

```powershell
python -B -m data_curation.task_c_data
python -B -m data_curation.task_c_data --verify
```

This reproduces the existing internal split (2,544 train, 727 val, 662 test) and three grouped training folds with seed 42. The split manifest records source hashes and gold labels. The teacher input contains text and IDs only. Use train IDs for internal SFT, val for selection and the internal test for reporting. The organizers' official test is separate.

The older graph, scope and teacher commands still default to `archive/`. On a fresh clone, pass `data/raw_data` with the command's data option, or make a local `archive/` copy for legacy scripts that use that path. Include `prompts/` when syncing the code to HPC. See [HPC run guide](docs/README_HPC_RUN_GUIDE.md).

## Prompt-only baselines

Render any one of the four modes for the same validation ID:

```powershell
python -B -m bedrock_bench.task_c_prompt zero_direct training_EN_0781
python -B -m bedrock_bench.task_c_prompt few_direct training_EN_0781
python -B -m bedrock_bench.task_c_prompt zero_free training_EN_0781
python -B -m bedrock_bench.task_c_prompt zero_structured training_EN_0781
```

The few-shot prompt uses six fixed training examples balanced by language and scope. Run the same model and evaluation IDs in each condition. Compare direct and few-shot for the effect of demonstrations, and free versus structured for the effect of rationale format.

For student training data, follow the [generation plan](data/reasoning_data/plan.md). Dataset files, credentials, raw responses and per-sample results are stored locally and ignored by Git.
