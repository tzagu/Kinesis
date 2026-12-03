"""Comparison invariants; optional dependency is isolated from the VLC environment."""
import importlib.util
import tempfile
import unittest
from pathlib import Path

import torch
from PIL import Image

from src.config import CLASSES, IMAGENET_MEAN, IMAGENET_STD
from src.data.dataset import image_transform
from experiments.evaluate_comparison import metrics_from_predictions


class ComparisonMetricTests(unittest.TestCase):
    def test_predictions_use_application_class_order(self):
        rows = [dict(label=c, predicted=c) for c in reversed(CLASSES)]
        rows.append(dict(label='previous', predicted='play'))
        result = metrics_from_predictions(rows)
        self.assertEqual(result['images'], 8)
        self.assertEqual(result['accuracy'], 7 / 8)
        self.assertEqual(result['confusion_matrix'][CLASSES.index('previous')][CLASSES.index('play')], 1)
        self.assertEqual(result['per_class']['previous']['recall'], 0.5)


@unittest.skipUnless(importlib.util.find_spec('ultralytics'), 'requires isolated YOLO environment')
class YoloAdapterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_input_matches_resnet_geometry_without_imagenet_normalization(self):
        from src.models.yolo import YoloGestureDataset
        image = Image.new('RGB', (640, 480), (20, 110, 220))
        yolo = YoloGestureDataset('data', []).transform(image)
        resnet = image_transform()(image)
        reconstructed = resnet * torch.tensor(IMAGENET_STD)[:, None, None] + torch.tensor(IMAGENET_MEAN)[:, None, None]
        torch.testing.assert_close(yolo, reconstructed)
        self.assertEqual(yolo.shape, (3, 224, 224))
        self.assertGreaterEqual(yolo.min().item(), 0)
        self.assertLessEqual(yolo.max().item(), 1)

    def test_logits_and_backward_in_both_modes(self):
        from src.models.yolo import build_model
        model = build_model(False)
        inputs = torch.rand(2, 3, 224, 224)
        model.train()
        logits = model(inputs)
        torch.nn.functional.cross_entropy(logits, torch.tensor([0, 6])).backward()
        self.assertTrue(all(p.requires_grad for p in model.parameters()))
        self.assertIsNotNone(model.network.model[0].conv.weight.grad)
        self.assertIsNotNone(model.network.model[-1].linear.weight.grad)
        model.eval()
        with torch.inference_mode():
            probabilities, native_logits = model.network(inputs)
            torch.testing.assert_close(model(inputs), native_logits)
            torch.testing.assert_close(model(inputs).softmax(1), probabilities)

    def test_checkpoint_roundtrip_is_weights_only_and_preserves_predictions(self):
        from src.models.yolo import ARCHITECTURE, PREPROCESSING, build_model, load_model
        model = build_model(False).eval()
        inputs = torch.rand(2, 3, 224, 224)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'best.pt'
            torch.save(dict(architecture=ARCHITECTURE, classes=list(CLASSES), preprocessing=PREPROCESSING,
                            model_yaml=model.network.yaml, model_state=model.state_dict()), path)
            loaded, _ = load_model(path, torch.device('cpu'))
            with torch.inference_mode():
                torch.testing.assert_close(model(inputs), loaded(inputs), rtol=0, atol=0)

    def test_unverified_pretrained_file_is_rejected(self):
        from src.models.yolo import build_model
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'unknown.pt'
            path.write_bytes(b'not-the-official-asset')
            with self.assertRaisesRegex(ValueError, 'pinned official asset'):
                build_model(True, path)


if __name__ == '__main__':
    unittest.main()
