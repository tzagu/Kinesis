#!/usr/bin/env bash
#SBATCH --job-name=kinesis-yolo26n-cls
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3_1g.10gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --chdir=/scratch/aeon/kinesis/code
#SBATCH --output=/scratch/aeon/kinesis/logs/%x-%j.out
#SBATCH --error=/scratch/aeon/kinesis/logs/%x-%j.err
set -euo pipefail
source /scratch/aeon/kinesis/code/nibi/environment.sh
: "${SLURM_JOB_ID:?Submit using sbatch}"
test -f "$KINESIS_ROOT/envs/yolo-ready"
test -s "$KINESIS_ROOT/envs/yolo-modules.txt"
module purge
while IFS= read -r kinesis_module; do module load "$kinesis_module"; done < "$KINESIS_ROOT/envs/yolo-modules.txt"
kinesis_module_pythonpath=${PYTHONPATH:-}
source /scratch/aeon/kinesis/code/nibi/environment.sh
# environment.sh resets PYTHONPATH to the project; retain the module's cv2 path.
export PYTHONPATH="$KINESIS_ROOT/code${kinesis_module_pythonpath:+:$kinesis_module_pythonpath}"
source "$KINESIS_ROOT/envs/yolo/bin/activate"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 YOLO_OFFLINE=true YOLO_AUTOINSTALL=false
cd "$KINESIS_ROOT/code"
kinesis_dataset=${1:-dataset-v4}
[[ "$kinesis_dataset" =~ ^dataset-v[1-9][0-9]*$ ]] || exit 2
kinesis_run="$KINESIS_ROOT/runs/yolo26n-cls-full-${kinesis_dataset}-${SLURM_JOB_ID}"
kinesis_common=(--data-root "$KINESIS_ROOT/data" --manifest-dir "$KINESIS_ROOT/data/processed/$kinesis_dataset"
    --experiment adapted --architecture yolo26n-cls --weights imagenet --device cuda --workers 0 --threads 2
    --pretrained-file "$KINESIS_ROOT/data/processed/yolo_runtime/weights/yolo26n-cls.pt")
# Fail fast on the allocated GPU; these pilot weights are never used by the full run.
srun python -u -m experiments.train_resnet "${kinesis_common[@]}" \
    --output "${kinesis_run}-smoke" --epochs 1 --limit-per-class 2 --batch-size 8
srun python -u -m experiments.train_resnet "${kinesis_common[@]}" \
    --output "$kinesis_run" --epochs 20 --batch-size 32
# Explicit post-training test evaluation of the validation-selected checkpoint.
srun python -u -m experiments.evaluate_comparison --checkpoint "$kinesis_run/best.pt" \
    --data-root "$KINESIS_ROOT/data" --manifest-dir "$KINESIS_ROOT/data/processed/$kinesis_dataset" \
    --output "$kinesis_run/evaluation" --device cuda --split test --threads 2
cp "$KINESIS_ROOT/envs/yolo-requirements.lock.txt" "$kinesis_run/environment.lock.txt"
cp "$KINESIS_ROOT/envs/yolo-modules.txt" "$kinesis_run/modules.txt"
