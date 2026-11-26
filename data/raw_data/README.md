# Raw data

Place the nine authorized StereoQueerEval v8 TSVs here as `StereoQueerEval_{EN,IT,NL}_{train,val,test}.tsv`. See [snapshot_v8.json](snapshot_v8.json) for the source and SHA-256 hashes. This layout uses the project's v8 archive. The `test` filename refers to the internal project split.

From the project root, run:

```powershell
E:
cd E:\qwen_graph_builder
. .\scripts\env.ps1
python -B -m data_curation.task_c_data
python -B -m data_curation.task_c_data --verify
```

The module exports the text-only teacher input, split manifest and distribution to `runs/task_c_data_v2/`. The manifest records dataset hashes and grouped 3-fold assignments within train using seed 42.

Do not send the split manifest (it contains gold) to a generation session.
Use the [generation package workflow](../reasoning_data/plan.md); it defaults to
train and removes labels. Exact-overlap checks do not prove absence of near-
duplicates; folds balance language/scope, not every identity.
