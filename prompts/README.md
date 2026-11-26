# Prompt templates

- `task_c/` contains the frozen Task C label guideline and the free and structured rationale generation instructions. See the [generation plan](../data/reasoning_data/plan.md).
- `graph/` contains the two graph builders and their target prediction templates.
- `bedrock/` contains the Bedrock baseline templates by protocol version.
- `teacher/` contains the API and historical teacher benchmark templates.

Python modules load these files and add the current sample, output format and, for few-shot, labeled train examples. The graph and API templates substitute the shared label definitions at runtime.
