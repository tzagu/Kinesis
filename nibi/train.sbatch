#!/usr/bin/env bash
#SBATCH --job-name=kinesis-pilot
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3_1g.10gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --chdir=/scratch/aeon/kinesis/code
#SBATCH --output=/scratch/aeon/kinesis/logs/%x-%j.out
#SBATCH --error=/scratch/aeon/kinesis/logs/%x-%j.err

set -euo pipefail
source /scratch/aeon/kinesis/code/nibi/environment.sh
: "${SLURM_JOB_ID:?Submit this script with sbatch}"
test -f "$KINESIS_ROOT/envs/ready"
kinesis_dataset=${3:-dataset-v3}
if [[ ! "$kinesis_dataset" =~ ^dataset-v[1-9][0-9]*$ ]]; then
    echo 'Expected a dataset version such as dataset-v3.' >&2
    exit 2
fi
test -f "$KINESIS_ROOT/data/processed/$kinesis_dataset/metadata.json"
module purge
while IFS= read -r kinesis_module; do
    module load "$kinesis_module"
done < "$KINESIS_ROOT/envs/modules.txt"
# Reapply application paths in case a module changed them.
source /scratch/aeon/kinesis/code/nibi/environment.sh
source "$KINESIS_ROOT/envs/train/bin/activate"
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
cd "$KINESIS_ROOT/code"
kinesis_experiment=${1:-baseline}
kinesis_phase=${2:-pilot}
case "$kinesis_experiment" in baseline|adapted) ;; *) echo 'Expected baseline or adapted'; exit 2;; esac
case "$kinesis_phase" in
    pilot) kinesis_options=(--epochs 3 --limit-per-class 100) ;;
    full) kinesis_options=(--epochs 20) ;;
    *) echo 'Expected pilot or full'; exit 2 ;;
esac
kinesis_run="$KINESIS_ROOT/runs/${kinesis_experiment}-${kinesis_phase}-${kinesis_dataset}-${SLURM_JOB_ID}"
srun python -u -m experiments.train_resnet \
    --data-root "$KINESIS_ROOT/data" \
    --manifest-dir "$KINESIS_ROOT/data/processed/$kinesis_dataset" \
    --output "$kinesis_run" --experiment "$kinesis_experiment" \
    --device cuda --weights imagenet --batch-size 32 --workers 0 --threads 2 \
    "${kinesis_options[@]}"
