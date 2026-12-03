#!/usr/bin/env bash
# Source this file from setup and job scripts. Keep application writes in one root.
export KINESIS_ROOT=/scratch/aeon/kinesis
if [[ "$(realpath -m "$KINESIS_ROOT")" != "$KINESIS_ROOT" ]]; then
    echo 'Kinesis root must not resolve outside /scratch/aeon/kinesis.' >&2
    return 1
fi
umask 077
export XDG_CACHE_HOME="$KINESIS_ROOT/cache/xdg"
export XDG_CONFIG_HOME="$KINESIS_ROOT/config"
export XDG_DATA_HOME="$KINESIS_ROOT/state/data"
export XDG_STATE_HOME="$KINESIS_ROOT/state"
export TORCH_HOME="$KINESIS_ROOT/cache/torch"
export PIP_CACHE_DIR="$KINESIS_ROOT/cache/pip"
export CUDA_CACHE_PATH="$KINESIS_ROOT/cache/cuda"
export TRITON_CACHE_DIR="$KINESIS_ROOT/cache/triton"
export HF_HOME="$KINESIS_ROOT/cache/huggingface"
export MPLCONFIGDIR="$KINESIS_ROOT/cache/matplotlib"
export NUMBA_CACHE_DIR="$KINESIS_ROOT/cache/numba"
export YOLO_CONFIG_DIR="$KINESIS_ROOT/config/ultralytics"
export TMPDIR="$KINESIS_ROOT/tmp"
export TMP="$TMPDIR"
export TEMP="$TMPDIR"
export PYTHONPYCACHEPREFIX="$KINESIS_ROOT/cache/pycache"
export PYTHONNOUSERSITE=1
export PYTHONPATH="$KINESIS_ROOT/code"
mkdir -p "$KINESIS_ROOT"/{envs,runs,logs} "$XDG_CACHE_HOME" "$XDG_CONFIG_HOME" \
    "$XDG_DATA_HOME" "$TORCH_HOME" "$PIP_CACHE_DIR" "$CUDA_CACHE_PATH" \
    "$TRITON_CACHE_DIR" "$HF_HOME" "$MPLCONFIGDIR" "$NUMBA_CACHE_DIR" \
    "$YOLO_CONFIG_DIR" "$TMPDIR" "$PYTHONPYCACHEPREFIX"
