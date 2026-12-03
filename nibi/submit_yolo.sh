#!/usr/bin/env bash
set -euo pipefail
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$script_dir/environment.sh"
if [[ $# -lt 1 || $# -gt 2 ]]; then
    echo 'Usage: bash code/nibi/submit_yolo.sh ACCOUNT [dataset-v4]' >&2
    exit 2
fi
kinesis_account=$1
kinesis_dataset=${2:-dataset-v4}
[[ "$kinesis_dataset" =~ ^dataset-v[1-9][0-9]*$ ]] || exit 2
test -f "$KINESIS_ROOT/envs/yolo-ready"
test -f "$KINESIS_ROOT/data/processed/$kinesis_dataset/metadata.json"
cd "$KINESIS_ROOT"
sbatch --account="$kinesis_account" --job-name="kinesis-yolo26n-cls-full-${kinesis_dataset}" \
    "$script_dir/train_yolo.sbatch" "$kinesis_dataset"
