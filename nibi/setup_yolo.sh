#!/usr/bin/env bash
# AI assistance: developed with OpenAI Codex; isolated YOLO comparison setup.
set -euo pipefail
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$script_dir/environment.sh"
test -f "$KINESIS_ROOT/envs/ready"
module purge
while IFS= read -r kinesis_module; do module load "$kinesis_module"; done < "$KINESIS_ROOT/envs/modules.txt"
# Alliance supplies cv2 through modules; its dummy pip wheel intentionally fails
# when the module is absent. Load it before activating either virtual environment.
module load "${KINESIS_OPENCV_MODULE:-opencv}"
kinesis_module_pythonpath=${PYTHONPATH:-}
source "$script_dir/environment.sh"
export PYTHONPATH="$KINESIS_ROOT/code${kinesis_module_pythonpath:+:$kinesis_module_pythonpath}"
source "$KINESIS_ROOT/envs/train/bin/activate"
kinesis_yolo_env="$KINESIS_ROOT/envs/yolo"
if [[ ! -d "$kinesis_yolo_env" ]]; then python -m venv "$kinesis_yolo_env"; fi
python - <<'PY'
import importlib.metadata as metadata
import os, site, sys
from pathlib import Path
import cv2
print('OpenCV module ready:', cv2.__version__, cv2.__file__, flush=True)
root = Path(os.environ['KINESIS_ROOT'])
packages = root / 'envs/yolo/lib' / f'python{sys.version_info.major}.{sys.version_info.minor}' / 'site-packages'
(packages / 'kinesis_base_environment.pth').write_text('\n'.join(site.getsitepackages()) + '\n')
# Expose the working CUDA packages read-only; pip installs additions in envs/yolo.
constraints = []
for name in ('torch', 'torchvision', 'numpy', 'Pillow', 'matplotlib', 'opencv-python'):
    try: constraints.append(f'{name}=={metadata.version(name)}')
    except metadata.PackageNotFoundError: pass
(root / 'envs/yolo-base-constraints.txt').write_text('\n'.join(constraints) + '\n')
PY
echo 'Installing YOLO dependencies (prebuilt Polars wheels only; no Rust compilation).'
"$kinesis_yolo_env/bin/python" -m pip install --index-url https://pypi.org/simple \
    --only-binary=polars,polars-runtime-32 \
    -c "$KINESIS_ROOT/envs/yolo-base-constraints.txt" -r "$KINESIS_ROOT/code/requirements-yolo.txt"
cd "$KINESIS_ROOT/code"
echo 'Checking YOLO imports and pretrained weights on CPU before GPU submission.'
"$kinesis_yolo_env/bin/python" - <<'PY'
import os
from pathlib import Path
import torch
import cv2
from src.models.yolo import build_model
torch.set_num_threads(2)
if torch.version.cuda is None:
    raise SystemExit('CPU-only Torch detected; refusing GPU submission')
model = build_model(True, Path(os.environ['KINESIS_ROOT']) / 'data/processed/yolo_runtime/weights/yolo26n-cls.pt').eval()
with torch.inference_mode():
    output = model(torch.zeros(2, 3, 224, 224))
assert output.shape == (2, 7) and torch.isfinite(output).all()
print('YOLO ready. OpenCV:', cv2.__version__, 'Torch:', torch.__version__, 'CUDA build:', torch.version.cuda,
      'Parameters:', sum(p.numel() for p in model.parameters()))
PY
"$kinesis_yolo_env/bin/python" -m pip freeze > "$KINESIS_ROOT/envs/yolo-requirements.lock.txt"
# Save the complete resolved module set, including OpenCV's Python bindings, so
# the batch job uses the same versions. Keep the ResNet module record unchanged.
IFS=: read -r -a kinesis_yolo_modules <<< "${LOADEDMODULES:?No loaded module record}"
printf '%s\n' "${kinesis_yolo_modules[@]}" > "$KINESIS_ROOT/envs/yolo-modules.txt"
touch "$KINESIS_ROOT/envs/yolo-ready"
