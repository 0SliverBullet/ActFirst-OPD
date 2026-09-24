#!/usr/bin/env bash
# Create a fresh environment; does not change an existing shared environment.
set -euo pipefail

RELEASE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_NAME=actfirst-opd
ENV_FILE=environment.yml
INSTALL_FLASH=1
while [[ $# -gt 0 ]]; do
  case "$1" in
    --locked) ENV_FILE=environment-lock.yml; shift ;;
    --name) ENV_NAME="${2:?--name requires an environment name}"; shift 2 ;;
    --skip-flash-attn) INSTALL_FLASH=0; shift ;;
    -h|--help)
      echo 'Usage: scripts/setup_environment.sh [--locked] [--name NAME] [--skip-flash-attn]'
      exit 0 ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done
command -v conda >/dev/null || { echo 'Install Miniconda/Miniforge and expose conda on PATH.' >&2; exit 1; }
cd "$RELEASE_ROOT"
conda env create --name "$ENV_NAME" --file "$ENV_FILE"
conda run --no-capture-output --name "$ENV_NAME" python -m pip install --no-deps -e "$RELEASE_ROOT/TCOD"
if [[ "$INSTALL_FLASH" == 1 ]]; then
  conda run --no-capture-output --name "$ENV_NAME" python -m pip install \
    flash-attn==2.8.1 --no-build-isolation
fi
# Print installed package versions.
CUDA_VISIBLE_DEVICES='' conda run --no-capture-output --name "$ENV_NAME" python -c \
  'import importlib.metadata as m; print("\n".join(f"{x}=={m.version(x)}" for x in ("torch", "ray", "vllm", "verl", "transformers", "alfworld", "scienceworld")))'
echo "Created environment: $ENV_NAME"
echo "Activate it with: conda activate $ENV_NAME"
