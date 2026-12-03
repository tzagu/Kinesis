import unittest

import cv2
import numpy as np
import torch
from PIL import Image

from src.config import CLASSES
from src.data.dataset import image_transform
from src.inference.webcam import frame_tensor, predict_frame


class InferenceTests(unittest.TestCase):
    def test_camera_bgr_path_exactly_matches_training_rgb_preprocessing(self):
        rgb = np.zeros((60, 100, 3), dtype=np.uint8)
        rgb[:, :40] = (240, 30, 10)
        rgb[:, 40:] = (5, 50, 210)
        rgb[:15, 30:60] = (90, 200, 50)
        transform = image_transform(training=False)
        camera = frame_tensor(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), transform)
        training = transform(Image.fromarray(rgb)).unsqueeze(0)
        self.assertTrue(torch.equal(camera, training))

    def test_prediction_preserves_checkpoint_class_order(self):
        class FixedModel(torch.nn.Module):
            def forward(self, batch):
                result = torch.zeros((len(batch), len(CLASSES)))
                result[:, CLASSES.index("previous")] = 6
                return result

        probabilities = predict_frame(FixedModel(), np.zeros((48, 64, 3), dtype=np.uint8),
                                      image_transform(training=False))
        self.assertEqual(CLASSES[int(np.argmax(probabilities))], "previous")
        self.assertAlmostEqual(float(probabilities.sum()), 1.0, places=6)


if __name__ == "__main__":
    unittest.main()
