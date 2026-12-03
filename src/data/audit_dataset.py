import json
from pathlib import Path
from collections import Counter

ROOT = Path("data/raw/hagrid-sample-30k-384p")

IMAGE_ROOT = ROOT / "hagrid_30k"
ANNOTATION_ROOT = ROOT / "ann_train_val"

all_users = set()
all_labels = Counter()

print(
    f"{'Class':<20}"
    f"{'Images':>8}"
    f"{'Matched':>9}"
    f"{'Users':>8}"
    f"{'Multi':>8}"
    f"{'Conflict':>10}"
    f"{'No ID':>8}"
)

print("-" * 71)

for folder in sorted(IMAGE_ROOT.iterdir()):

    if not folder.is_dir():
        continue

    label = folder.name.removeprefix("train_val_")

    with open(ANNOTATION_ROOT / f"{label}.json") as f:
        annotations = json.load(f)

    images = sorted(
        p for p in folder.iterdir()
        if p.suffix.lower() in {
            ".jpg", ".jpeg", ".png"
        }
    )

    users = set()
    matched = 0
    multi = 0
    conflicts = 0
    missing_id = 0

    for path in images:

        record = annotations.get(
            path.stem,
            annotations.get(path.name)
        )

        if record is None:
            continue

        matched += 1

        labels = record.get("labels", [])
        user = record.get("user_id")

        all_labels.update(labels)

        if user:
            users.add(user)
            all_users.add(user)
        else:
            missing_id += 1

        if len(labels) > 1:
            multi += 1

        active_labels = set(labels) - {"no_gesture"}

        if active_labels != {label}:
            conflicts += 1

    print(
        f"{label:<20}"
        f"{len(images):>8}"
        f"{matched:>9}"
        f"{len(users):>8}"
        f"{multi:>8}"
        f"{conflicts:>10}"
        f"{missing_id:>8}"
    )

print("-" * 71)

print("Unique participants:", len(all_users))

print("\nActual annotation label frequencies:")

for label, count in all_labels.most_common():
    print(f"{label:<20} {count:>8}")
