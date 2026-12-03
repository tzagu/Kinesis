import copy
import hashlib
import tempfile
import unittest
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

from PIL import Image, PngImagePlugin

from src.config import CLASSES
from src.data.prepare_dataset import validate_splits
from src.data.prepare_mixed_dataset import assign_mixed_splits, group_captures
from src.models.metrics import classification_metrics, combine_metrics


def custom_rows():
    rows = []
    for session in ("S1", "S2"):
        for label in CLASSES:
            for index in range(10):
                name = f"{session}/{label}/{index}"
                rows.append(dict(image_path=name, sha256=name, participant_id="P1",
                                 session_id=session, label=label, source="custom",
                                 split_group=f"{session}/{label}/group-{max(index, 1)}"))
    return rows


class MixedSplitTests(unittest.TestCase):
    def test_stratification_keeps_all_images_groups_and_session_class_coverage(self):
        rows = custom_rows()
        original = copy.deepcopy(rows)
        assign_mixed_splits(rows, 42)
        counts, groups = defaultdict(Counter), defaultdict(set)
        for row, before in zip(rows, original):
            self.assertEqual({k: v for k, v in row.items() if k != "split"}, before)
            counts[(row["session_id"], row["label"])][row["split"]] += 1
            groups[row["split_group"]].add(row["split"])
        self.assertTrue(all(len(splits) == 1 for splits in groups.values()))
        self.assertTrue(all(count == {"train": 7, "val": 2, "test": 1} for count in counts.values()))

    def test_assignment_is_reproducible_independent_of_manifest_order(self):
        first = custom_rows()
        second = list(reversed(copy.deepcopy(first)))
        assign_mixed_splits(first, 42)
        assign_mixed_splits(second, 42)
        self.assertEqual({r["image_path"]: r["split"] for r in first},
                         {r["image_path"]: r["split"] for r in second})

    def test_group_validation_allows_mixed_sessions_but_rejects_capture_leakage(self):
        rows = custom_rows()
        assign_mixed_splits(rows, 42)
        for split in ("train", "val", "test"):
            for label in CLASSES:
                name = f"public/{split}/{label}"
                rows.append(dict(image_path=name, sha256=name, participant_id=split,
                                 session_id="", label=label, source="hagrid", split=split))
        validate_splits(rows, custom_group_field="split_group")
        with self.assertRaisesRegex(ValueError, "Participant/session leakage"):
            validate_splits(rows)
        leaked = copy.deepcopy(rows)
        leaked[1]["split"] = "test" if leaked[0]["split"] != "test" else "train"
        with self.assertRaisesRegex(ValueError, "Participant/session leakage"):
            validate_splits(leaked, custom_group_field="split_group")
        missing = copy.deepcopy(rows)
        del missing[0]["split_group"]
        with self.assertRaisesRegex(ValueError, "Missing custom grouping field"):
            validate_splits(missing, custom_group_field="split_group")
        public_leak = copy.deepcopy(rows)
        public_leak[-1]["participant_id"] = "train"
        with self.assertRaisesRegex(ValueError, "Participant/session leakage"):
            validate_splits(public_leak, custom_group_field="split_group")

    def test_duplicate_pixels_and_similar_consecutive_frames_stay_together(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            original = Image.new("RGB", (32, 32), (100, 100, 100))
            original.save(root / "a.png")
            metadata = PngImagePlugin.PngInfo()
            metadata.add_text("capture", "same pixels, different encoding metadata")
            original.save(root / "duplicate.png", pnginfo=metadata)
            Image.new("RGB", (32, 32), (101, 101, 101)).save(root / "near.png")
            Image.new("RGB", (32, 32), (220, 20, 30)).save(root / "different.png")
            self.assertNotEqual((root / "a.png").read_bytes(), (root / "duplicate.png").read_bytes())
            rows, times = [], {}
            start = datetime(2026, 1, 1, tzinfo=timezone.utc)
            for name, seconds in (("a.png", 0), ("near.png", 1.5),
                                  ("different.png", 3), ("duplicate.png", 30)):
                rows.append(dict(image_path=name, participant_id="P1", session_id="S1",
                                 label="play", sha256=hashlib.sha256((root / name).read_bytes()).hexdigest()))
                times[name] = start + timedelta(seconds=seconds)
            edges = group_captures(root, rows, times)
            assigned = {row["image_path"]: row["split_group"] for row in rows}
            self.assertEqual(assigned["a.png"], assigned["near.png"])
            self.assertEqual(assigned["a.png"], assigned["duplicate.png"])
            self.assertNotEqual(assigned["a.png"], assigned["different.png"])
            self.assertEqual({edge["reason"] for edge in edges},
                             {"identical_decoded_pixels", "similar_nearby_capture"})


class CombinedMetricTests(unittest.TestCase):
    def test_pooling_uses_confusion_counts_and_image_weighted_loss(self):
        public = [[0] * 7 for _ in range(7)]
        custom = [[0] * 7 for _ in range(7)]
        public[0][0], public[0][1], custom[1][1] = 9, 1, 2
        first, second = classification_metrics(public), classification_metrics(custom)
        first["loss"], second["loss"] = 1.0, 4.0
        result = combine_metrics([first, second])
        self.assertEqual(result["images"], 12)
        self.assertAlmostEqual(result["accuracy"], 11 / 12)
        self.assertAlmostEqual(result["macro_f1"], (18 / 19 + 4 / 5) / 7)
        self.assertAlmostEqual(result["loss"], 1.5)
        self.assertNotAlmostEqual(result["macro_f1"], (first["macro_f1"] + second["macro_f1"]) / 2)


if __name__ == "__main__":
    unittest.main()
