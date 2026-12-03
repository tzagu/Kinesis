"""Derive a mixed-session custom split while freezing the public dataset."""

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from src.config import CLASSES, HAGRID_MAPPING
from src.data.manifest import FIELDS, audit_custom, contained_path, summarize, write_csv, write_json
from src.data.prepare_dataset import validate_splits

SPLITS = ("train", "val", "test")
RATIOS = (0.70, 0.15, 0.15)
GROUP_FIELDS = FIELDS + ("split_group",)
SIMILARITY = {"max_seconds": 3.0, "dhash_bits": 256, "max_hamming_distance": 6,
              "thumbnail_size": [128, 96], "max_mean_pixel_difference": 4.0,
              "max_95th_percentile_pixel_difference": 16.0}


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def capture_times(data_root, rows):
    wanted = {row["image_path"] for row in rows}
    times = {}
    for path in sorted((data_root / "custom").rglob("manifest.csv")):
        for record in read_csv(path):
            name = "custom/" + record["image_path"]
            if name in wanted:
                timestamp = datetime.fromisoformat(record["timestamp_utc"])
                if timestamp.tzinfo is None:
                    raise ValueError(f"Capture timestamp must include timezone: {name}")
                times[name] = timestamp
    if times.keys() != wanted:
        raise ValueError("Missing timestamps for retained custom images")
    return times


def group_captures(data_root, rows, times):
    """Keep exact duplicates and visually similar captures within 3 seconds together.

    The visual thresholds are a conservative heuristic, not a guarantee that all
    correlated images are detected. Background/session overlap remains intentional.
    """
    parents = list(range(len(rows)))
    fingerprints, decoded, sessions, edges = [], {}, defaultdict(list), []

    def find(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    def join(a, b, reason):
        if rows[a]["label"] != rows[b]["label"]:
            raise ValueError("Visually duplicate captures have conflicting gesture labels")
        parents[find(b)] = find(a)
        edges.append({"first": rows[a]["image_path"], "second": rows[b]["image_path"],
                      "reason": reason})

    for i, row in enumerate(rows):
        with Image.open(contained_path(data_root, row["image_path"])) as image:
            image = ImageOps.exif_transpose(image).convert("RGB")
            pixel_hash = (image.size, hashlib.sha256(image.tobytes()).hexdigest())
            thumbnail = np.asarray(image.resize(tuple(SIMILARITY["thumbnail_size"]),
                                   Image.Resampling.BILINEAR), dtype=np.int16)
            gray = np.asarray(image.convert("L").resize((17, 16), Image.Resampling.BILINEAR))
            dhash = gray[:, 1:] > gray[:, :-1]
        fingerprints.append((thumbnail, dhash))
        if pixel_hash in decoded:
            join(decoded[pixel_hash], i, "identical_decoded_pixels")
        else:
            decoded[pixel_hash] = i
        sessions[(row["participant_id"], row["session_id"])].append(i)
    for indices in sessions.values():
        indices.sort(key=lambda i: (times[rows[i]["image_path"]], rows[i]["image_path"]))
        for position, i in enumerate(indices):
            for j in indices[position + 1:]:
                gap = (times[rows[j]["image_path"]] - times[rows[i]["image_path"]]).total_seconds()
                if gap > SIMILARITY["max_seconds"]:
                    break
                first, first_hash = fingerprints[i]
                second, second_hash = fingerprints[j]
                if np.count_nonzero(first_hash != second_hash) > SIMILARITY["max_hamming_distance"]:
                    continue
                difference = np.abs(first - second)
                if (difference.mean() <= SIMILARITY["max_mean_pixel_difference"] and
                        np.percentile(difference, 95) <= SIMILARITY["max_95th_percentile_pixel_difference"]):
                    join(i, j, "similar_nearby_capture")
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[find(i)].append(row)
    for members in groups.values():
        name = "capture-" + hashlib.sha256("\n".join(sorted(
            row["image_path"] for row in members)).encode()).hexdigest()[:20]
        for row in members:
            row["split_group"] = name
    return edges


def target_counts(total):
    raw = [total * ratio for ratio in RATIOS]
    counts = [math.floor(value) for value in raw]
    for index in sorted(range(3), key=lambda i: (-(raw[i] - counts[i]), i))[:total - sum(counts)]:
        counts[index] += 1
    return tuple(counts)


def allocate_groups(groups, seed):
    """Find the closest 70/15/15 allocation without splitting capture groups."""
    if len(groups) < 3:
        raise ValueError("Need at least three independent capture groups per class/session")
    ordered = sorted(groups, key=lambda key: hashlib.sha256(f"{seed}:{key}".encode()).digest())
    total = sum(groups.values())
    target_train, target_val, target_test = target_counts(total)
    largest = max(groups.values())
    val_limit, test_limit = min(total, target_val + largest), min(total, target_test + largest)
    # State holds the selected validation/test counts and the group assignments.
    states = {(0, 0): ()}
    for group in ordered:
        size = groups[group]
        updated = {}
        for (val, test), choices in states.items():
            for split, next_val, next_test in (("train", val, test),
                                                ("val", val + size, test),
                                                ("test", val, test + size)):
                if next_val <= val_limit and next_test <= test_limit:
                    updated.setdefault((next_val, next_test), choices + (split,))
        states = updated
    feasible = [(val, test) for val, test in states if val and test and total - val - test > 0]
    if not feasible:
        raise ValueError("Cannot allocate capture groups to three nonempty splits")
    val, test = min(feasible, key=lambda pair: (
        (total - sum(pair) - target_train)**2 + (pair[0] - target_val)**2 + (pair[1] - target_test)**2,
        pair))
    return dict(zip(ordered, states[(val, test)]))


def assign_mixed_splits(rows, seed):
    strata, group_strata = defaultdict(dict), defaultdict(set)
    for row in rows:
        stratum = (row["participant_id"], row["session_id"], row["label"])
        group = row["split_group"]
        strata[stratum][group] = strata[stratum].get(group, 0) + 1
        group_strata[group].add(stratum)
    if any(len(values) != 1 for values in group_strata.values()):
        raise ValueError("A duplicate group crosses sessions/classes; review it before stratifying")
    assignment = {}
    for stratum, groups in sorted(strata.items()):
        assignment.update(allocate_groups(groups, f"{seed}:{stratum}"))
    for row in rows:
        row["split"] = assignment[row["split_group"]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--base", type=Path, default=Path("data/processed/dataset-v2"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/dataset-v3"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists; choose a new version directory")
    metadata = json.loads((args.base / "metadata.json").read_text())
    if metadata["classes"] != list(CLASSES) or metadata["hagrid_mapping"] != HAGRID_MAPPING:
        raise ValueError("Base dataset does not use the current gesture mapping/class order")
    for name, expected in metadata["sha256"].items():
        if hashlib.sha256((args.base / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Base dataset checksum mismatch: {name}")
    original = read_csv(args.base / "manifest.csv")
    validate_splits(original)
    public = [row for row in original if row["source"] == "hagrid"]
    expected_custom = {row["image_path"]: row for row in original if row["source"] == "custom"}
    custom, removed, issues = audit_custom(args.data_root)
    if issues:
        raise ValueError("Custom audit failed: " + "; ".join(issues[:20]))
    if {row["image_path"] for row in custom} != expected_custom.keys():
        raise ValueError("Custom image inventory changed from the base dataset")
    for row in custom:
        for key, value in row.items():
            if str(value) != expected_custom[row["image_path"]][key]:
                raise ValueError(f"Custom data changed: {row['image_path']} ({key})")
    expected_removed = {row["image_path"] for row in read_csv(args.base / "excluded.csv")
                        if row["reason"] == "curated_removal"}
    if {row["image_path"] for row in removed} != expected_removed:
        raise ValueError("Curated-removal inventory changed from the base dataset")
    custom.sort(key=lambda row: row["image_path"])
    times = capture_times(args.data_root, custom)
    edges = group_captures(args.data_root, custom, times)
    assign_mixed_splits(custom, args.seed)
    rows = sorted(public + custom, key=lambda row: row["image_path"])
    validate_splits(rows, custom_group_field="split_group")
    for split in SPLITS:
        if {row["label"] for row in custom if row["split"] == split} != set(CLASSES):
            raise ValueError(f"Custom {split} must contain all seven classes")

    args.output.mkdir(parents=True)
    write_csv(args.output / "manifest.csv", rows, GROUP_FIELDS)
    (args.output / "excluded.csv").write_bytes((args.base / "excluded.csv").read_bytes())
    for split in SPLITS:
        name = f"hagrid_{split}.csv"
        (args.output / name).write_bytes((args.base / name).read_bytes())
        write_csv(args.output / f"custom_{split}.csv",
                  [row for row in custom if row["split"] == split], GROUP_FIELDS)
        write_csv(args.output / f"combined_{split}.csv",
                  [row for row in rows if row["split"] == split], GROUP_FIELDS)
    write_csv(args.output / "custom_group_members.csv", [dict(
        row, timestamp_utc=times[row["image_path"]].isoformat()) for row in custom],
        ("image_path", "participant_id", "session_id", "label", "timestamp_utc", "split_group", "split"))
    write_csv(args.output / "custom_group_edges.csv", edges, ("first", "second", "reason"))
    metadata.pop("custom_validation_session", None)
    metadata.pop("custom_test_session", None)
    metadata.update({
        "schema_version": 2, "custom_split_seed": args.seed,
        "parent_manifest_sha256": hashlib.sha256((args.base / "manifest.csv").read_bytes()).hexdigest(),
        "parent_dataset": args.base.name,
        "custom_split": "mixed sessions; capture groups stratified by participant/session/class; target 70/15/15",
        "custom_split_ratios": dict(zip(SPLITS, RATIOS)),
        "capture_grouping": dict(SIMILARITY, exact_duplicates="decoded RGB pixels",
                                 groups=len({row["split_group"] for row in custom}),
                                 edges_by_reason=dict(Counter(edge["reason"] for edge in edges))),
        "custom_session_counts": {session: dict(Counter(row["split"] for row in custom
                                  if row["session_id"] == session))
                                  for session in sorted({row["session_id"] for row in custom})},
        "summary": {source: {split: summarize([row for row in rows if row["split"] == split
                    and (source == "combined" or row["source"] == source)]) for split in SPLITS}
                    for source in ("hagrid", "custom", "combined")},
        "sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                   for path in sorted(args.output.glob("*.csv"))},
        "limitations": [
            "Custom data is one participant and mixed sessions: evaluation concerns familiar recording conditions, not unseen people/sessions.",
            "Temporal/perceptual grouping reduces near-duplicate overlap but does not remove all within-session correlation.",
            "Partitions reuse images from earlier experiments; train new models from ImageNet, not old gesture checkpoints.",
            "Revised test images include frames used in earlier training/validation; this is a new partition, not a fresh external blind test.",
            "Public idle means unsupported gestures, not necessarily no-hand frames.",
            "No-gesture hand annotations accompanying commands are not standalone idle images.",
        ],
    })
    write_json(args.output / "metadata.json", metadata)
    print(json.dumps({"custom": metadata["summary"]["custom"],
                      "sessions": metadata["custom_session_counts"],
                      "grouping": metadata["capture_grouping"]}, indent=2))
    print(f"Dataset written to {args.output}; public split files are byte-for-byte unchanged.")


if __name__ == "__main__":
    main()
