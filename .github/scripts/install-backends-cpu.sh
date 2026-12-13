#!/usr/bin/env bash
# Installs lazy with every backend package into .venv, with CPU-only PyTorch.
# The export drops the CUDA wheels that uv.lock pins for Linux, and the install
# takes PyTorch from its CPU index. With --upgrade, it first re-locks to the
# newest resolvable versions; the git packages stay at their pinned commits.
#
# The seldon extra conflicts with the kumo extra, and so with all, so the
# default installs every extra but seldon. With --seldon, it installs the
# seldon extra alone: Seldon's side of the conflict.
set -euo pipefail
extras=(--all-extras --no-extra seldon)
for arg in "$@"; do
  case "$arg" in
    --upgrade) uv lock --upgrade ;;
    --seldon) extras=(--extra seldon) ;;
    *) echo "unknown option: $arg" >&2; exit 2 ;;
  esac
done
uv export --locked "${extras[@]}" --group dev \
  --no-hashes --no-emit-project > requirements.txt
grep -vE '^(nvidia-|triton)' requirements.txt > requirements-cpu.txt
uv venv --python 3.12
uv pip install --torch-backend cpu -r requirements-cpu.txt -e .
