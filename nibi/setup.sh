#!/usr/bin/env bash
set -euo pipefail
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$script_dir/environment.sh"
if [[ -z "${LOADEDMODULES:-}" ]]; then
    echo 'Load the Alliance software environment and a supported Python module first.' >&2
    echo 'Inspect availability with: module spider python' >&2
    exit 1
fi
if [[ -e "$KINESIS_ROOT/envs/train" ]]; then
    echo 'Environment already exists; refusing to overwrite it.' >&2
    exit 1
fi
IFS=: read -r -a kinesis_modules <<< "$LOADEDMODULES"
printf '%s\n' "${kinesis_modules[@]}" > "$KINESIS_ROOT/envs/modules.txt"
python -m venv "$KINESIS_ROOT/envs/train"
source "$KINESIS_ROOT/envs/train/bin/activate"
python -m pip install --no-index -r "$KINESIS_ROOT/code/requirements-training.txt"
python - <<'PY'
import torch, torchvision
from torchvision.models import ResNet18_Weights
if torch.version.cuda is None:
    raise SystemExit('This environment has CPU-only PyTorch; select Alliance CUDA wheels before submitting.')
print('Torch:', torch.__version__, 'Torchvision:', torchvision.__version__, 'CUDA build:', torch.version.cuda)
# Fetch the small pretrained checkpoint once on the login node; training uses this cache.
torch.hub.load_state_dict_from_url(ResNet18_Weights.IMAGENET1K_V1.url, check_hash=True)
PY
python -m pip freeze > "$KINESIS_ROOT/envs/requirements.lock.txt"
touch "$KINESIS_ROOT/envs/ready"
echo "Environment ready under $KINESIS_ROOT/envs/train"
