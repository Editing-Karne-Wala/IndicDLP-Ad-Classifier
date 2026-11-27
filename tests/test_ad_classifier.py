"""
Automated verification tests for the Ad Classifier codebase:
- 224x224 aspect-ratio letterbox padding on tall, wide, and square crops
- Dataset loading on dataset/samples/
- Loading saved LeNet-5 and ResNet-18 checkpoints + running batch evaluation
- OpenCV typographic & border edge feature helpers
"""

import sys
import unittest
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from ad_dataset import AspectRatioPad, HistoricalAdDataset
from layout_and_features import compute_boundary_insulation, compute_typographic_entropy
from models_benchmark import ModifiedLeNet5, build_resnet18


class TestAdClassifierPipeline(unittest.TestCase):
    def test_aspect_ratio_pad_preserves_shape(self):
        pad = AspectRatioPad(target_size=(224, 224), fill=255)
        for w, h in [(600, 100), (100, 800), (300, 300), (45, 70)]:
            img = Image.new("RGB", (w, h), color=(120, 120, 120))
            out = pad(img)
            self.assertEqual(out.size, (224, 224))
            self.assertEqual(out.mode, "RGB")
            # Tall boxes must be padded symmetrically on left/right edges rather than stretched sideways.
            if h > w:
                left_px = out.getpixel((0, 112))
                right_px = out.getpixel((223, 112))
                center_px = out.getpixel((112, 112))
                self.assertEqual(left_px, right_px)
                self.assertNotEqual(left_px, center_px)

    def test_sample_dataset_and_checkpoints_eval(self):
        ds = HistoricalAdDataset(root_dir=REPO_ROOT / "dataset", split="samples")
        self.assertEqual(len(ds), 30, "Expected 15 ad + 15 non_ad sample crops in dataset/samples/")

        loader = DataLoader(ds, batch_size=10, shuffle=False, num_workers=0)
        batch_x, batch_y = next(iter(loader))
        self.assertEqual(tuple(batch_x.shape), (10, 3, 224, 224))

        for name, model in [
            ("lenet", ModifiedLeNet5(num_classes=2)),
            ("resnet18", build_resnet18(num_classes=2, pretrained=False)),
        ]:
            ckpt = REPO_ROOT / "checkpoints" / f"hardened_best_{name}.pt"
            self.assertTrue(ckpt.exists(), f"Missing checkpoint: {ckpt}")
            model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
            model.eval()
            with torch.no_grad():
                logits = model(batch_x)
                probs = torch.softmax(logits, dim=1)[:, 1]
            self.assertEqual(tuple(logits.shape), (10, 2))
            self.assertTrue(torch.all((probs >= 0.0) & (probs <= 1.0)).item())

    def test_feature_helpers(self):
        canvas = np.full((300, 300), 255, dtype=np.uint8)
        # Draw a solid dark rectangle border around a box.
        canvas[50:250, 50:250] = 255
        canvas[50:54, 50:250] = 0
        canvas[246:250, 50:250] = 0
        canvas[50:250, 50:54] = 0
        canvas[50:250, 246:250] = 0

        gamma = compute_boundary_insulation(canvas, (52, 52, 248, 248))
        self.assertGreater(gamma, 0.7)

        typo = compute_typographic_entropy(canvas[50:250, 50:250])
        self.assertIn("char_count", typo)
        self.assertIn("char_density", typo)
        self.assertIn("run_entropy", typo)


if __name__ == "__main__":
    unittest.main(verbosity=2)
