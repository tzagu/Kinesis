"""Build an immutable, verified dataset version without copying images."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from src.config import CLASSES, HAGRID_MAPPING
from src.data.manifest import (
    IMAGE_SUFFIXES, audit_custom, inspect_image, summarize, write_csv, write_json,
)


def public_split(participant, seed):
    # Hashing the participant makes assignments independent of file ordering/counts.
    value = int(hashlib.sha256(f"{seed}:hagrid:{participant}".encode()).hexdigest()[:16], 16)
    fraction = value / 2**64
    return "train" if fraction < 0.70 else "val" if fraction < 0.85 else "test"


def read_hagrid(data_root):
    root = data_root / "raw/hagrid-sample-30k-384p"
    rows, excluded = [], []
    folders = sorted((root / "hagrid_30k").glob("train_val_*"))
    if not folders:
        raise ValueError("HaGRID image directories not found")
    for folder in folders:
        original = folder.name.removeprefix("train_val_")
        annotations = json.loads((root / "ann_train_val" / f"{original}.json").read_text())
        for path in sorted(folder.iterdir()):
            if path.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            relative = path.relative_to(data_root).as_posix()
            record = annotations.get(path.stem, annotations.get(path.name))
            reason = None
            if record is None:
                reason = "missing_annotation"
            elif not record.get("user_id"):
                reason = "missing_participant"
            elif set(record.get("labels", [])) - {"no_gesture"} != {original}:
                # A secondary no_gesture hand does NOT make a command image idle.
                reason = "conflicting_annotation"
            if reason:
                excluded.append({"image_path": relative, "reason": reason})
                continue
            try:
                width, height, digest = inspect_image(path)
            except (OSError, ValueError) as error:
                raise ValueError(f"Unreadable public image: {relative}: {error}") from error
            label = HAGRID_MAPPING.get(original, "idle")
            rows.append({"image_path": relative, "label": label,
                         "class_id": CLASSES.index(label), "source": "hagrid",
                         "participant_id": str(record["user_id"]), "session_id": "",
                         "original_label": original, "sha256": digest,
                         "width": width, "height": height})
        print(f"Verified HaGRID {original}", flush=True)
    return rows, excluded


def assign_custom_splits(rows, validation_session, test_session):
    if validation_session == test_session:
        raise ValueError("Validation and test sessions must be different")
    sessions = {f"{r['participant_id']}/{r['session_id']}" for r in rows}
    if not {validation_session, test_session}.issubset(sessions):
        raise ValueError("Requested validation/test session does not exist")
    for row in rows:
        session = f"{row['participant_id']}/{row['session_id']}"
        row["split"] = ("test" if session == test_session else
                        "val" if session == validation_session else "train")
    if not any(r["split"] == "train" for r in rows):
        raise ValueError("Custom split has no training images")


def validate_splits(rows, custom_group_field="session_id"):
    groups, hashes, paths = defaultdict(set), defaultdict(set), set()
    for row in rows:
        if row["image_path"] in paths:
            raise ValueError("Duplicate image path in unified manifest")
        paths.add(row["image_path"])
        custom_group = row.get(custom_group_field) if row["source"] == "custom" else ""
        if row["source"] == "custom" and not custom_group:
            raise ValueError(f"Missing custom grouping field: {custom_group_field}")
        group = (row["source"], row["participant_id"], custom_group)
        groups[group].add(row["split"])
        hashes[row["sha256"]].add(row["split"])
    if any(len(splits) > 1 for splits in groups.values()):
        raise ValueError("Participant/session leakage between splits")
    if any(len(splits) > 1 for splits in hashes.values()):
        raise ValueError("Identical image bytes occur in multiple splits")
    for source in ("hagrid", "custom"):
        for split in ("train", "val", "test"):
            labels = {r["label"] for r in rows if r["source"] == source and r["split"] == split}
            if not labels:
                raise ValueError(f"Empty {source} {split} split")
            if (source == "hagrid" or split != "train") and labels != set(CLASSES):
                raise ValueError(f"{source} {split} lacks classes: {set(CLASSES) - labels}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/dataset-v1"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--custom-val-session", required=True, help="participant/session")
    parser.add_argument("--custom-test-session", required=True, help="participant/session")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists; choose a new version directory")
    custom, excluded, issues = audit_custom(args.data_root)
    if issues:
        raise ValueError("Custom audit failed:\n" + "\n".join(issues[:20]))
    assign_custom_splits(custom, args.custom_val_session, args.custom_test_session)
    public, public_excluded = read_hagrid(args.data_root.resolve())
    for row in public:
        row["split"] = public_split(row["participant_id"], args.seed)
    rows = sorted(public + custom, key=lambda r: r["image_path"])
    validate_splits(rows)
    excluded += public_excluded
    args.output.mkdir(parents=True)
    write_csv(args.output / "manifest.csv", rows)
    write_csv(args.output / "excluded.csv", excluded, ("image_path", "reason"))
    summaries = {}
    for source in ("hagrid", "custom"):
        summaries[source] = {}
        for split in ("train", "val", "test"):
            selected = [r for r in rows if r["source"] == source and r["split"] == split]
            write_csv(args.output / f"{source}_{split}.csv", selected)
            summaries[source][split] = summarize(selected)
    checksums = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                 for p in sorted(args.output.glob("*.csv"))}
    metadata = {
        "schema_version": 1, "classes": CLASSES, "hagrid_mapping": HAGRID_MAPPING,
        "unsupported_public_gestures": "idle", "seed": args.seed,
        "public_split": "sha256 participant hash: 70% train / 15% val / 15% test",
        "custom_validation_session": args.custom_val_session,
        "custom_test_session": args.custom_test_session,
        "custom_split": "whole sessions; same participant may occur in different splits",
        "summary": summaries, "excluded": dict(Counter(r["reason"] for r in excluded)),
        "sha256": checksums,
        "limitations": [
            "Custom data is one participant; session results do not establish unseen-person generalization.",
            "Custom training session has no unmute images; public training still covers unmute.",
            "Public idle means unsupported gestures, not necessarily no-hand frames.",
            "No-gesture hand annotations accompanying commands are not standalone idle images.",
        ],
    }
    write_json(args.output / "metadata.json", metadata)
    print(json.dumps(summaries, indent=2))
    print(f"Dataset written to {args.output}; original images and manifests unchanged.")


if __name__ == "__main__":
    main()
