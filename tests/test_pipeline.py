import csv
import json
import tempfile
import unittest
from collections import defaultdict
from pathlib import Path

from PIL import Image

from src.config import CLASSES
from src.data.manifest import audit_custom, contained_path
from src.data.prepare_dataset import assign_custom_splits, public_split, read_hagrid, validate_splits


class DataIntegrityTests(unittest.TestCase):
    def test_public_previous_matches_custom_index_finger_gesture(self):
        with tempfile.TemporaryDirectory() as directory:
            data_root = Path(directory)
            root = data_root / "raw/hagrid-sample-30k-384p"
            annotations = root / "ann_train_val"
            annotations.mkdir(parents=True)
            for gesture in ("one", "dislike"):
                folder = root / "hagrid_30k" / f"train_val_{gesture}"
                folder.mkdir(parents=True)
                Image.new("RGB", (20, 10)).save(folder / "sample.jpg")
                (annotations / f"{gesture}.json").write_text(json.dumps({
                    "sample": {"user_id": "P1", "labels": [gesture, "no_gesture"]},
                }))
            rows, excluded = read_hagrid(data_root)
            self.assertEqual(excluded, [])
            self.assertEqual({row["original_label"]: (row["label"], row["class_id"])
                              for row in rows},
                             {"one": ("previous", CLASSES.index("previous")),
                              "dislike": ("idle", CLASSES.index("idle"))})

    def test_curated_removal_keeps_original_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            data_root = Path(directory)
            session = data_root / "custom/P1/S1"
            (session / "idle").mkdir(parents=True)
            Image.new("RGB", (20, 10)).save(session / "idle/keep.jpg")
            manifest = session / "manifest.csv"
            with manifest.open("w", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=["image_path", "label", "participant_id",
                                                          "session_id", "width", "height"])
                writer.writeheader()
                for name in ("keep", "removed"):
                    writer.writerow(dict(image_path=f"P1/S1/idle/{name}.jpg", label="idle",
                                         participant_id="P1", session_id="S1", width=20, height=10))
            before = manifest.read_bytes()
            rows, excluded, issues = audit_custom(data_root)
            self.assertEqual(len(rows), 1)
            self.assertEqual(excluded[0]["reason"], "curated_removal")
            self.assertEqual(issues, [])
            self.assertEqual(manifest.read_bytes(), before)

    def test_paths_cannot_escape_data_root(self):
        with self.assertRaises(ValueError):
            contained_path("data", "../outside.jpg")

    def test_participant_hash_is_stable_and_populates_all_splits(self):
        first = {str(i): public_split(str(i), 42) for i in range(200)}
        second = {str(i): public_split(str(i), 42) for i in reversed(range(200))}
        self.assertEqual(first, second)
        self.assertEqual(set(first.values()), {"train", "val", "test"})

    def test_session_split_never_scatters_frames(self):
        rows = [{"participant_id": "P1", "session_id": session}
                for session in ("S1", "S2", "S3") for _ in range(3)]
        assign_custom_splits(rows, "P1/S2", "P1/S3")
        for session, split in (("S1", "train"), ("S2", "val"), ("S3", "test")):
            self.assertEqual({r["split"] for r in rows if r["session_id"] == session}, {split})

    def test_cross_split_duplicate_image_is_rejected(self):
        rows = [dict(image_path="one", source="hagrid", participant_id="P1", session_id="",
                     split="train", sha256="same", label="play"),
                dict(image_path="two", source="hagrid", participant_id="P2", session_id="",
                     split="test", sha256="same", label="play")]
        with self.assertRaisesRegex(ValueError, "Identical image"):
            validate_splits(rows)

    def test_participant_leakage_is_rejected(self):
        rows = [dict(image_path="one", source="hagrid", participant_id="P1", session_id="",
                     split="train", sha256="one", label="play"),
                dict(image_path="two", source="hagrid", participant_id="P1", session_id="",
                     split="test", sha256="two", label="play")]
        with self.assertRaisesRegex(ValueError, "Participant/session leakage"):
            validate_splits(rows)


class ModelInputTests(unittest.TestCase):
    def test_letterbox_preserves_entire_wide_image(self):
        from src.data.dataset import Letterbox
        image = Image.new("RGB", (640, 480), "red")
        result = Letterbox()(image)
        self.assertEqual(result.size, (224, 224))
        self.assertEqual(result.getpixel((0, 112)), (255, 0, 0))
        self.assertEqual(result.getpixel((223, 112)), (255, 0, 0))
        self.assertNotEqual(result.getpixel((112, 0)), (255, 0, 0))

    def test_balancing_preserves_class_mass_with_missing_custom_class(self):
        from src.data.dataset import sample_weights
        rows = [{"source": "hagrid", "label": label} for label in CLASSES for _ in range(3)]
        rows += [{"source": "custom", "label": label} for label in CLASSES if label != "unmute"]
        weights = sample_weights(rows, 0.2)
        class_mass, source_class_mass = defaultdict(float), defaultdict(float)
        for row, weight in zip(rows, weights.tolist()):
            class_mass[row["label"]] += weight
            source_class_mass[(row["source"], row["label"])] += weight
        self.assertAlmostEqual(sum(weights).item(), 1.0)
        for label in CLASSES:
            self.assertAlmostEqual(class_mass[label], 1 / 7)
        self.assertAlmostEqual(source_class_mass[("hagrid", "unmute")], 1 / 7)
        self.assertAlmostEqual(source_class_mass[("custom", "play")], 0.2 / 7)

    def test_checkpoint_class_order_is_enforced(self):
        import torch
        from src.models.resnet import load_model
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "wrong.pt"
            torch.save({"classes": list(reversed(CLASSES))}, path)
            with self.assertRaisesRegex(ValueError, "class order"):
                load_model(path, torch.device("cpu"))


if __name__ == "__main__":
    unittest.main()
