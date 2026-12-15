#!/usr/bin/env bash
# Runs a Python script in the conda environment of this repository, whether it is activated or not. From the
# repository root, for example:
#     ./run.sh scripts/play_games.py --experimentation_configuration_file configurations/... --teams ...
# Every argument goes to python. The environment must exist on this computer under this name (see documentation/installation.md); the
# trainings' start_training.sh activate it themselves.
set -euo pipefail

ENVIRONMENT_NAME=Beyond_All_Reason_Reinforcement_Learning

if [[ "${CONDA_DEFAULT_ENV:-}" == "$ENVIRONMENT_NAME" ]]; then
    exec python "$@"
fi
if ! command -v conda > /dev/null; then
    echo "conda not found: install it and create the environment $ENVIRONMENT_NAME (see documentation/installation.md)" >&2
    exit 1
fi
if ! conda env list | grep -q -E "^$ENVIRONMENT_NAME[[:space:]]|/$ENVIRONMENT_NAME\$"; then
    echo "No conda environment named $ENVIRONMENT_NAME on this computer (see documentation/installation.md)" >&2
    exit 1
fi
# The activation, its variables (TORCH_DISABLE_NATIVE_JIT) included, then python.
eval "$(conda shell.bash hook)"
conda activate "$ENVIRONMENT_NAME"
exec python "$@"
