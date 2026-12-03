#!/usr/bin/env bash
set -euo pipefail
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$script_dir/environment.sh"
if [[ $# -lt 1 || $# -gt 4 ]]; then
    echo 'Usage: bash code/nibi/submit.sh ACCOUNT [baseline|adapted] [pilot|full] [dataset-vN; default dataset-v3]' >&2
    exit 2
fi
kinesis_account=$1
kinesis_experiment=${2:-baseline}
kinesis_phase=${3:-pilot}
kinesis_dataset=${4:-dataset-v3}
if [[ ! "$kinesis_dataset" =~ ^dataset-v[1-9][0-9]*$ ]]; then
    echo 'Expected a dataset version such as dataset-v3.' >&2
    exit 2
fi
case "$kinesis_experiment" in baseline|adapted) ;; *) exit 2;; esac
case "$kinesis_phase" in
    pilot) kinesis_walltime=00:30:00 ;;
    full) kinesis_walltime=02:00:00 ;;
    *) exit 2 ;;
esac
if [[ ! -f "$KINESIS_ROOT/envs/ready" ]]; then
    echo 'Run setup.sh successfully before submitting.' >&2
    exit 1
fi
if [[ ! -f "$KINESIS_ROOT/data/processed/$kinesis_dataset/metadata.json" ]]; then
    echo "Dataset not found: $KINESIS_ROOT/data/processed/$kinesis_dataset" >&2
    exit 1
fi
cd "$KINESIS_ROOT"
sbatch --account="$kinesis_account" --time="$kinesis_walltime" \
    --job-name="kinesis-${kinesis_experiment}-${kinesis_phase}-${kinesis_dataset}" \
    "$script_dir/train.sbatch" "$kinesis_experiment" "$kinesis_phase" "$kinesis_dataset"
