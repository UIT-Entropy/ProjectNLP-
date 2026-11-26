# Task C rationale generation plan

## Input and model

Use the generated `runs/task_c_data_v2/teacher_input_all.json`. It contains 3,933 hateful examples in EN, IT and NL, each with an ID, title, description and comment. Distribute the file to authorized team members. Keep the split manifest and gold labels with the evaluation owner during generation.

Use GPT-6.2 Sol at Medium reasoning for both conditions if all team members have access. If the team chooses another teacher, use the same model and setting throughout both conditions and record the actual configuration. Record the date, interface, model name, effort and prompt revision with the returned files.

## Two independent runs

Copy the common [guideline](../../prompts/task_c/guideline_v1.txt) and the instructions for the chosen condition into a fresh Codex session. Point it at the entire input file. The session can process the file in chunks internally and save progress after each chunk.

| Condition | Instructions | Deliverable |
|---|---|---|
| Structured | [structured generation](../../prompts/task_c/generate_structured.txt) | `data/reasoning_data/structured.jsonl` |
| Free | [free generation](../../prompts/task_c/generate_free.txt) | `data/reasoning_data/free.jsonl` |

The optional free condition is needed for the structured-versus-free SFT ablation. Use a fresh session for each condition and the same input IDs. Resume by ID and return exactly one record per ID per condition.

## Intake and evaluation

1. Store the returned raw JSONL files in this directory. Check JSON validity, expected IDs, duplicate and missing IDs, scope, allowed identity codes and quoted evidence. Preserve the raw responses alongside any cleaned export.
2. Join by ID with the local split manifest after generation. Flag unsupported evidence, uncertain targets and conflicts with gold for blind review. Log decisions by ID and scope or identity.
3. For internal SFT, use only train IDs. Match the rationale ID set when comparing free and structured SFT. Use val to select configurations and the internal test for reporting. Keep teacher predictions on val/test as evaluation artifacts.
4. After freezing the internal results, use the eligible training data for the final SemEval model. Keep the organizers' official test outside rationale generation and training.
