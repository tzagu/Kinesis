import torch
from torchvision.models import ResNet18_Weights, resnet18

from src.config import CLASSES, IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD

PREPROCESSING = {
    "resize": "letterbox", "size": IMAGE_SIZE, "fill": [124, 116, 104],
    "mean": list(IMAGENET_MEAN), "std": list(IMAGENET_STD),
}


def build_model(pretrained=True):
    weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = resnet18(weights=weights)
    model.fc = torch.nn.Linear(model.fc.in_features, len(CLASSES))
    return model


def load_model(path, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("classes") != list(CLASSES):
        raise ValueError("Checkpoint class order does not match this application")
    if checkpoint.get("preprocessing") != PREPROCESSING:
        raise ValueError("Checkpoint requires different image preprocessing")
    model = build_model(pretrained=False)
    model.load_state_dict(checkpoint["model_state"])
    return model.to(device).eval(), checkpoint
