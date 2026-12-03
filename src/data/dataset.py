"""One preprocessing implementation for training, evaluation and inference."""

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset
from torchvision import transforms

from src.config import CLASSES, IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD
from src.data.manifest import contained_path
from src.models.resnet import PREPROCESSING


class Letterbox:
    def __call__(self, image):
        return ImageOps.pad(image, (IMAGE_SIZE, IMAGE_SIZE),
                            method=Image.Resampling.BILINEAR,
                            color=tuple(PREPROCESSING["fill"]), centering=(0.5, 0.5))


def image_transform(training=False):
    operations = [Letterbox()]
    if training:
        operations += [transforms.RandomHorizontalFlip(),
                       transforms.ColorJitter(brightness=0.15, contrast=0.15)]
    # No crop or rotation: preserve fingertips and the hand-to-face relation.
    return transforms.Compose(operations + [transforms.ToTensor(),
                              transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])


def load_rows(manifest_dir, source, split, limit_per_class=0):
    manifest_dir = Path(manifest_dir)
    metadata = json.loads((manifest_dir / "metadata.json").read_text())
    if metadata["classes"] != list(CLASSES):
        raise ValueError("Manifest class order does not match this application")
    name = f"{source}_{split}.csv"
    path = manifest_dir / name
    if hashlib.sha256(path.read_bytes()).hexdigest() != metadata["sha256"][name]:
        raise ValueError(f"Manifest changed after preparation: {path}")
    with path.open(newline="") as file:
        rows = list(csv.DictReader(file))
    selected, counts = [], Counter()
    for row in rows:
        if row["source"] != source or row["split"] != split:
            raise ValueError(f"Wrong source/split in {path}")
        if int(row["class_id"]) != CLASSES.index(row["label"]):
            raise ValueError(f"Wrong class ID in {path}")
        if not limit_per_class or counts[row["label"]] < limit_per_class:
            selected.append(row)
            counts[row["label"]] += 1
    if not selected:
        raise ValueError(f"Empty manifest: {path}")
    return selected


class GestureDataset(Dataset):
    def __init__(self, data_root, rows, training=False):
        self.data_root = Path(data_root).resolve()
        self.rows = rows
        self.transform = image_transform(training)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        path = contained_path(self.data_root, row["image_path"])
        with Image.open(path) as image:
            image = ImageOps.exif_transpose(image).convert("RGB")
            tensor = self.transform(image)
        return tensor, int(row["class_id"])


def sample_weights(rows, custom_fraction):
    """Equal class mass; custom fraction within classes with custom examples."""
    if not 0 <= custom_fraction < 1:
        raise ValueError("custom_fraction must be in [0, 1)")
    counts = Counter((row["source"], row["label"]) for row in rows)
    if any(counts[("hagrid", label)] == 0 for label in CLASSES):
        raise ValueError("Public training must cover every class")
    weights = []
    for row in rows:
        custom_share = custom_fraction if counts[("custom", row["label"])] else 0
        share = custom_share if row["source"] == "custom" else 1 - custom_share
        weights.append(share / len(CLASSES) / counts[(row["source"], row["label"])])
    return torch.tensor(weights, dtype=torch.double)
