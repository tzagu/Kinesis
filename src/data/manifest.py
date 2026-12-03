"""Read-only image verification and portable CSV manifests."""

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

from PIL import Image, ImageOps

from src.config import CLASSES

FIELDS = (
    "image_path", "label", "class_id", "source", "participant_id", "session_id",
    "original_label", "sha256", "width", "height", "split",
)
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def contained_path(root, relative):
    root = Path(root).resolve()
    path = (root / relative).resolve()
    if Path(relative).is_absolute() or not path.is_relative_to(root):
        raise ValueError(f"Path is outside the data root: {relative}")
    return path


def inspect_image(path):
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image)
        image.load()
        width, height = image.size
    return width, height, hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path, rows, fields=FIELDS):
    with Path(path).open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: row.get(key, "") for key in fields} for row in rows)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def audit_custom(data_root):
    """Missing captures are curated removals, never restored or relabelled."""
    data_root = Path(data_root).resolve()
    root = data_root / "custom"
    manifests = sorted(root.rglob("manifest.csv"))
    if not manifests:
        raise ValueError(f"No capture manifests found under {root}")
    seen, rows, excluded, issues = set(), [], [], []
    required = {"image_path", "label", "participant_id", "session_id", "width", "height"}
    for manifest in manifests:
        with manifest.open(newline="", encoding="utf-8") as file:
            reader = csv.DictReader(file)
            if not required.issubset(reader.fieldnames or []):
                raise ValueError(f"Missing required columns: {manifest}")
            for line, record in enumerate(reader, 2):
                try:
                    path = contained_path(root, record["image_path"])
                    if path in seen:
                        raise ValueError("duplicate manifest reference")
                    seen.add(path)
                    label = record["label"]
                    if label not in CLASSES:
                        raise ValueError(f"unknown class {label!r}")
                    relative = path.relative_to(root)
                    expected = (record["participant_id"], record["session_id"], label)
                    if len(relative.parts) != 4 or relative.parts[:3] != expected:
                        raise ValueError("participant, session or label disagrees with path")
                    if path.parent.parent != manifest.parent:
                        raise ValueError("capture belongs to a different session manifest")
                    if not path.is_file():
                        excluded.append({"image_path": "custom/" + relative.as_posix(),
                                         "reason": "curated_removal"})
                        continue
                    width, height, digest = inspect_image(path)
                    if (width, height) != (int(record["width"]), int(record["height"])):
                        raise ValueError("dimensions disagree with capture manifest")
                    rows.append({
                        "image_path": path.relative_to(data_root).as_posix(),
                        "label": label, "class_id": CLASSES.index(label),
                        "source": "custom", "participant_id": record["participant_id"],
                        "session_id": record["session_id"], "original_label": label,
                        "sha256": digest, "width": width, "height": height,
                    })
                except (ValueError, OSError, KeyError, TypeError) as error:
                    issues.append(f"{manifest.relative_to(data_root)}:{line}: {error}")
    disk_images = {p.resolve() for p in root.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES}
    issues.extend(f"Image has no manifest entry: {p.relative_to(data_root)}"
                  for p in sorted(disk_images - seen))
    return rows, excluded, issues


def summarize(rows):
    counts = Counter(row["label"] for row in rows)
    return {"images": len(rows), "classes": {label: counts[label] for label in CLASSES},
            "participants": len({row["participant_id"] for row in rows}),
            "sessions": len({(r["participant_id"], r["session_id"]) for r in rows})}
