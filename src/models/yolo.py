"""YOLO26n classification adapter for the controlled Kinesis comparison.

AI assistance: developed with OpenAI Codex; see docs/report_handoff for provenance.
Architecture and pretrained weights are from Ultralytics (AGPL-3.0).
"""

import copy
import hashlib
import os
from pathlib import Path

import torch
from torchvision import transforms

from src.config import CLASSES
from src.data.dataset import GestureDataset, image_transform
from src.models.resnet import PREPROCESSING as RESNET_PREPROCESSING

VERSION = '8.4.226'
ARCHITECTURE = 'yolo26n-cls'
WEIGHTS_URL = 'https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n-cls.pt'
WEIGHTS_SHA256 = '0dd6f8dbc448870ac98a3cbb7156f923f7ce21fed3755d4019169ffffd279e81'
PREPROCESSING = dict(RESNET_PREPROCESSING, mean=[0.0] * 3, std=[1.0] * 3)


def configure_runtime():
    # No network lookups, package installs, telemetry, or files outside our root.
    root = Path(os.environ.get('KINESIS_ROOT', Path(__file__).resolve().parents[2] / 'data/processed/yolo_runtime'))
    os.environ.setdefault('YOLO_CONFIG_DIR', str(root / 'config/ultralytics'))
    os.environ.setdefault('MPLCONFIGDIR', str(root / 'cache/matplotlib'))
    os.environ['YOLO_AUTOINSTALL'] = 'false'
    os.environ['YOLO_OFFLINE'] = 'true'
    os.environ['YOLO_VERBOSE'] = 'false'
    Path(os.environ['YOLO_CONFIG_DIR']).mkdir(parents=True, exist_ok=True)
    Path(os.environ['MPLCONFIGDIR']).mkdir(parents=True, exist_ok=True)


class YoloGestureDataset(GestureDataset):
    def __init__(self, data_root, rows, training=False):
        super().__init__(data_root, rows, training)
        operations = image_transform(training).transforms
        if not isinstance(operations[-1], transforms.Normalize):
            raise ValueError('Expected the shared transform to end in ImageNet normalization')
        # Ultralytics classification pretraining expects RGB floats in [0, 1].
        # Retain identical geometry, padding, flips, and colour jitter to ResNet.
        self.transform = transforms.Compose(operations[:-1])


class YoloClassifier(torch.nn.Module):
    def __init__(self, model_yaml=None):
        super().__init__()
        configure_runtime()
        import ultralytics
        from ultralytics.nn.tasks import ClassificationModel
        if ultralytics.__version__ != VERSION:
            raise ValueError(f'This experiment requires ultralytics=={VERSION}')
        self.network = ClassificationModel(copy.deepcopy(model_yaml) if model_yaml else 'yolo26n-cls.yaml',
                                           nc=len(CLASSES), verbose=False)
        self.network.names = dict(enumerate(CLASSES))
        self.network.model[-1].export = False

    def forward(self, images):
        output = self.network(images)
        # Native evaluation returns (probabilities, logits); CE needs raw logits.
        return output[1] if isinstance(output, tuple) else output


def build_model(pretrained=True, pretrained_file=None, model_yaml=None):
    model = YoloClassifier(model_yaml)
    if pretrained:
        path = Path(pretrained_file) if pretrained_file else Path('data/processed/yolo_runtime/weights/yolo26n-cls.pt')
        if hashlib.sha256(path.read_bytes()).hexdigest() != WEIGHTS_SHA256:
            raise ValueError('Pretrained YOLO weights do not match the pinned official asset')
        # The legacy official asset contains a module. Only this exact verified
        # asset is unpickled; all our experiment checkpoints use weights_only=True.
        source = torch.load(path, map_location='cpu', weights_only=False)
        network = source.get('ema') or source['model']
        state = network.float().state_dict()
        target = model.network.state_dict()
        transferred = {k: v for k, v in state.items() if k in target and v.shape == target[k].shape}
        missing, unexpected = model.network.load_state_dict(transferred, strict=False)
        expected = {f'model.{len(model.network.model)-1}.linear.weight',
                    f'model.{len(model.network.model)-1}.linear.bias'}
        if set(missing) != expected or unexpected:
            raise ValueError(f'Unexpected pretrained transfer mismatch: {missing}, {unexpected}')
    # The official asset is frozen for inference. The newly built model is fully fine-tuned.
    for parameter in model.parameters():
        parameter.requires_grad_(True)
    return model


def load_model(path, device):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    if checkpoint.get('architecture') != ARCHITECTURE:
        raise ValueError('Checkpoint is not the expected YOLO classifier')
    if checkpoint.get('classes') != list(CLASSES):
        raise ValueError('Checkpoint class order does not match this application')
    if checkpoint.get('preprocessing') != PREPROCESSING:
        raise ValueError('Checkpoint requires different image preprocessing')
    model = build_model(False, model_yaml=checkpoint['model_yaml'])
    model.load_state_dict(checkpoint['model_state'], strict=True)
    return model.to(device).eval(), checkpoint
