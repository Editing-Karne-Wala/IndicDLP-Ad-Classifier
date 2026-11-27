"""
YOLOv10x layout proposal loader and OpenCV text/border feature helpers.
Used by both the crop mining pipeline and real-world broadsheet inference.
"""

from __future__ import annotations
import math
import os
from functools import lru_cache
from pathlib import Path
import cv2
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent


def resolve_weights_path(filename: str = "md2_PT_indicdlp_FT.pt") -> Path:
    """Look for IndicDLP layout weights in env var, local weights/, or sibling repo."""
    candidates = []
    if os.environ.get("INDICDLP_WEIGHTS_DIR"):
        candidates.append(Path(os.environ["INDICDLP_WEIGHTS_DIR"]) / filename)
    candidates.append(REPO_ROOT / "weights" / filename)
    candidates.append(REPO_ROOT.parent / "IndicDLP-Live-Layout-Studio" / "weights" / filename)

    for cand in candidates:
        if cand.exists():
            return cand

    raise FileNotFoundError(
        f"Layout model weights '{filename}' not found. Download md2_PT_indicdlp_FT.pt into "
        f"'{REPO_ROOT / 'weights'}' or set INDICDLP_WEIGHTS_DIR."
    )


@lru_cache(maxsize=2)
def load_yolo_layout_model(weights_name: str = "md2_PT_indicdlp_FT.pt"):
    """Load and cache the IndicDLP YOLOv10x layout detector."""
    from ultralytics import YOLO
    weights_path = resolve_weights_path(weights_name)
    return YOLO(str(weights_path))


def predict_layout_regions(
    image: Image.Image,
    conf: float = 0.18,
    iou: float = 0.45,
    imgsz: int = 1024,
    device: str = "cpu",
    weights_name: str = "md2_PT_indicdlp_FT.pt",
) -> list[dict]:
    """Run one YOLO layout pass and return boxes with class names and confidence."""
    model = load_yolo_layout_model(weights_name)
    bgr = np.ascontiguousarray(np.array(image.convert("RGB"))[:, :, ::-1])
    res = list(
        model.predict(
            bgr,
            imgsz=imgsz,
            conf=conf,
            iou=iou,
            device=0 if str(device).startswith("cuda") else "cpu",
            verbose=False,
        )
    )[0]
    names = res.names
    return [
        {
            "box": (x1, y1, x2, y2),
            "conf": float(c),
            "cls": int(k),
            "label": names[int(k)],
        }
        for (x1, y1, x2, y2), c, k in zip(
            res.boxes.xyxy.tolist(), res.boxes.conf.tolist(), res.boxes.cls.tolist()
        )
    ]


def compute_typographic_entropy(crop_gray: np.ndarray) -> dict:
    """Count character-like connected components and horizontal ink run-length entropy."""
    h, w = crop_gray.shape
    total_area = float(h * w) + 1e-6

    blurred = cv2.GaussianBlur(crop_gray, (3, 3), 0)
    _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)

    char_candidates = 0
    char_area_accum = 0
    for i in range(1, num_labels):
        _, _, comp_w, comp_h, area = stats[i]
        aspect = comp_w / float(comp_h + 1e-4)
        rel_h = comp_h / float(h + 1e-4)
        fill_factor = area / float(comp_w * comp_h + 1e-4)

        # Keep components that look like actual printed glyphs rather than speckles or solid bars.
        if 0.15 <= aspect <= 4.0 and 0.015 <= rel_h <= 0.40 and 0.12 <= fill_factor <= 0.88 and area > 12:
            char_candidates += 1
            char_area_accum += area

    char_density = char_area_accum / total_area

    run_lengths = []
    step_y = max(1, h // 40)
    for y in range(0, h, step_y):
        row = binary[y, :]
        diffs = np.diff(np.concatenate(([0], row, [0])))
        starts = np.where(diffs == 255)[0]
        ends = np.where(diffs == -255)[0]
        run_lengths.extend(ends - starts)

    if run_lengths:
        counts, _ = np.histogram(run_lengths, bins=min(30, len(set(run_lengths))))
        probs = counts / float(np.sum(counts) + 1e-6)
        shannon_entropy = -sum(p * math.log2(p) for p in probs if p > 0)
    else:
        shannon_entropy = 0.0

    return {
        "char_count": char_candidates,
        "char_density": float(char_density),
        "run_entropy": float(shannon_entropy),
    }


def compute_boundary_insulation(full_gray: np.ndarray, box: list | tuple) -> float:
    """Estimate how strongly a box is enclosed by border lines along its four edges."""
    img_h, img_w = full_gray.shape
    x1, y1, x2, y2 = [int(v) for v in box]

    pad = 4
    x1, y1 = max(pad, x1), max(pad, y1)
    x2, y2 = min(img_w - pad, x2), min(img_h - pad, y2)

    if (x2 - x1) < 10 or (y2 - y1) < 10:
        return 0.0

    sobelx = cv2.Sobel(full_gray, cv2.CV_32F, 1, 0, ksize=3)
    sobely = cv2.Sobel(full_gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(sobelx**2 + sobely**2)

    top_strip = mag[max(0, y1 - pad):min(img_h, y1 + pad), x1:x2]
    bot_strip = mag[max(0, y2 - pad):min(img_h, y2 + pad), x1:x2]
    left_strip = mag[y1:y2, max(0, x1 - pad):min(img_w, x1 + pad)]
    right_strip = mag[y1:y2, max(0, x2 - pad):min(img_w, x2 + pad)]

    thresh = 40.0
    scores = []
    for strip in (top_strip, bot_strip, left_strip, right_strip):
        if strip.size > 0:
            axis = 0 if strip.shape[0] < strip.shape[1] else 1
            scores.append(float(np.mean(np.max(strip, axis=axis) > thresh)))
        else:
            scores.append(0.0)

    return float(np.clip(np.mean(scores), 0.0, 1.0))
