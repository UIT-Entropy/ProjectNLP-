#!/usr/bin/env bash
# Source from the repository root: source scripts/env.sh
project_source_path="$(cd "$(dirname "${BASH_SOURCE[0]}")/../src" && pwd)" || return 1
export PYTHONPATH="$project_source_path${PYTHONPATH:+:$PYTHONPATH}"
unset project_source_path
