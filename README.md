# ProjectNLP

## Repository structure

```text
data/
  raw_data/          Local source data and snapshot metadata
  reasoning_data/    Generation plan and local reasoning outputs
prompts/             Versioned guidelines and prompt templates
src/                 Python modules, grouped by workflow
scripts/             Run and submission scripts
docs/                Setup guides and experiment protocol
```

Start with the [data layout](data/raw_data/README.md) and the [generation plan](data/reasoning_data/plan.md). Dataset files, generated outputs, and credentials are stored locally.

The [experiment protocol](docs/EXPERIMENT_PROTOCOL.md) defines comparisons and
evaluation. The new generation workflow prepares and checks data offline; the
full training matrix is planned and is not launched by these commands.

## Run from the project root

PowerShell, once per terminal session:

```powershell
E:
cd E:\qwen_graph_builder
. .\scripts\env.ps1
python -B -m data_curation.task_c_data --verify
```

Linux/HPC, after activating the existing virtual environment:

```bash
cd /datastore/$USER/projects/qwen_graph_builder
source scripts/env.sh
```

These helpers set the Python source path; they do not install dependencies or
submit jobs. Module names and `python -m ...` commands stay the same. Slurm
scripts set the source path automatically. See the [module map](src/README.md)
for current workflows and historical experiments.

Local `runs/`, `results/`, `archive/` and ignored historical artifacts are not
part of the public source layout. Old runs retain their paths and fingerprints;
resume them only with their original code checkout, not this reorganized source.
