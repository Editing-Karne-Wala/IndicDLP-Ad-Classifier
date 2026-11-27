"""
PyTorch dataset and preprocessing for historical newspaper ad vs. non-ad crops.
Uses aspect-ratio preserving padding to 224x224 so text strokes don't get stretched.
"""

from pathlib import Path
from PIL import Image, ImageOps
from torch.utils.data import Dataset
import torchvision.transforms as T


class AspectRatioPad:
    """Scale longest side to target_size and pad with white paper background."""

    def __init__(self, target_size=(224, 224), fill=255):
        self.target_size = target_size
        self.fill = fill

    def __call__(self, img: Image.Image) -> Image.Image:
        img = img.convert("RGB")
        # Resize first, then center on a 224x224 canvas so tall columns don't squash sideways.
        img.thumbnail(self.target_size, Image.Resampling.BICUBIC)
        delta_w = self.target_size[0] - img.size[0]
        delta_h = self.target_size[1] - img.size[1]
        padding = (
            delta_w // 2,
            delta_h // 2,
            delta_w - (delta_w // 2),
            delta_h - (delta_h // 2),
        )
        return ImageOps.expand(img, padding, fill=self.fill)


def get_transforms(split="train"):
    """Build standard preprocessing and light print-scan augmentations."""
    steps = [AspectRatioPad(target_size=(224, 224), fill=255)]

    if split == "train":
        # Light flip, small tilt, and brightness/contrast jitter for faded newspaper scans.
        steps.extend([
            T.RandomHorizontalFlip(p=0.5),
            T.RandomRotation(degrees=(-3, 3), fill=255),
            T.ColorJitter(brightness=0.15, contrast=0.15),
        ])

    steps.extend([
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    return T.Compose(steps)


class HistoricalAdDataset(Dataset):
    """Loads cropped ad/non_ad images from train/val/test split folders (0 = non_ad, 1 = ad)."""

    def __init__(self, root_dir, split="train"):
        self.split_dir = Path(root_dir) / split
        self.transform = get_transforms(split)
        self.samples = []

        for label_name, label_idx in [("non_ad", 0), ("ad", 1)]:
            cls_dir = self.split_dir / label_name
            if cls_dir.exists():
                for p in cls_dir.glob("*.*"):
                    if p.suffix.lower() in {".png", ".jpg", ".jpeg"}:
                        self.samples.append((str(p), label_idx))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        with Image.open(path) as img:
            tensor = self.transform(img)
        return tensor, label
