from pathlib import Path
import random

import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path(
    "data/raw/hagrid-sample-30k-384p/hagrid_30k"
)

OUTPUT = Path("results/dataset_audit")
OUTPUT.mkdir(parents=True, exist_ok=True)

SAMPLES_PER_CLASS = 8
SEED = 42

rng = random.Random(SEED)

folders = sorted(
    p for p in ROOT.iterdir() if p.is_dir()
)

for folder in folders:
    label = folder.name.removeprefix("train_val_")

    images = sorted(
        p for p in folder.iterdir()
        if p.suffix.lower() in {
            ".jpg", ".jpeg", ".png"
        }
    )

    if not images:
        continue

    samples = rng.sample(
        images,
        min(SAMPLES_PER_CLASS, len(images))
    )

    fig, axes = plt.subplots(
        2, 4, figsize=(16, 8)
    )

    fig.suptitle(
        f"{label} | {len(images)} images",
        fontsize=18
    )

    for ax in axes.flat:
        ax.axis("off")

    for ax, path in zip(axes.flat, samples):
        with Image.open(path) as image:
            ax.imshow(image.convert("RGB"))

        ax.set_title(
            path.stem[:8], fontsize=9
        )

    plt.tight_layout()

    destination = OUTPUT / f"{label}.jpg"

    fig.savefig(
        destination,
        dpi=120,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Saved: {destination}")

print("Visual inspection complete.")
