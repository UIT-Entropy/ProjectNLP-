# Prompt templates

- `task_c/` contains the unchanged label guideline and versioned generation/benchmark templates. Current protocol: **v2**. Both free and structured use `rationale_content_v2.txt` for identical evidence and length requirements. The unversioned `generate_free.txt` / `generate_structured.txt` are historical v1. See the [generation plan](../data/reasoning_data/plan.md) and [experiment protocol](../docs/EXPERIMENT_PROTOCOL.md).
- `graph/` contains the two graph builders and their target prediction templates.
- `bedrock/` contains the Bedrock baseline templates by protocol version.
- `teacher/` contains the API and historical teacher benchmark templates.

Python modules load these files and add the current sample, output format and, for few-shot, labeled train examples. The graph and API templates substitute the shared label definitions at runtime.

`data_curation.rationale_protocol prepare` bundles a frozen prompt and label-blind
input; `validate` checks schema and exact quote occurrence, not semantics.
`bedrock_bench.task_c_prompt --protocol v2` renders four new offline baselines.
Older API runners retain their own protocol; they do not automatically use these
prompts. Reviewer output is a review artifact, never student gold.
