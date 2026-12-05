#!/bin/bash
# Runs under set -u: every declared input needs a ${VAR:-default} fallback if you read it here.
# The same script serves training and prediction: the SDK reads TAMARIND_MODE=predict and
# @tm.training_run then serves the model instead of training one.
set -euo pipefail

# The job's uid has no /etc/passwd entry, which kills `boltz predict` on import (see the Dockerfile).
# Re-asserted here so the fix survives a runner that replaces the image's environment; an existing value
# always wins.
export USER="${USER:-tamarind}" LOGNAME="${LOGNAME:-tamarind}" HOME="${HOME:-/tmp}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-/tmp/torchinductor}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/tmp/triton}"

cd /app
python train.py
