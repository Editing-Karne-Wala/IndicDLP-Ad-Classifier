"""
Offline crop mining script for harvesting ads and hard-negative editorial boxes
from raw newspaper scans (no external OCR API calls needed).

Original runs processed batch_2 through batch_8 (700 scans total):
  Source: C:\\Users\\shiny\\Downloads\\Newspaper_Scans\\Extracted\\Further_Extractions
  Output: C:\\Users\\shiny\\Desktop\\Detected_Advertisements_700
"""

from __future__ import annotations
import argparse
import json
import sys
import time
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
import torch
import torchvision.transforms as transforms

SRC_DIR = Path(__file__).resolve().parent
REPO_ROOT = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from ad_dataset import AspectRatioPad
from layout_and_features import (
    compute_boundary_insulation,
    compute_typographic_entropy,
    load_yolo_layout_model,
    predict_layout_regions,
)
from models_benchmark import ModifiedLeNet5, build_resnet18

crop_transform = transforms.Compose([
    AspectRatioPad(target_size=(224, 224), fill=255),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def load_seed_classifiers(device: str, ckpt_dir: Path):
    """Load the initial baseline checkpoints used to mine harder samples."""
    lenet = ModifiedLeNet5(num_classes=2).to(device)
    lenet_path = ckpt_dir / "best_lenet.pt"
    if not lenet_path.exists():
        lenet_path = ckpt_dir / "hardened_best_lenet.pt"
    if lenet_path.exists():
        lenet.load_state_dict(torch.load(lenet_path, map_location=device, weights_only=False))
    lenet.eval()

    resnet = build_resnet18(num_classes=2, pretrained=False).to(device)
    resnet_path = ckpt_dir / "best_resnet18.pt"
    if not resnet_path.exists():
        resnet_path = ckpt_dir / "hardened_best_resnet18.pt"
    if resnet_path.exists():
        resnet.load_state_dict(torch.load(resnet_path, map_location=device, weights_only=False))
    resnet.eval()

    return lenet, resnet


def process_batch(batch_name: str, scan_dir: Path, output_base: Path, ckpt_dir: Path, device: str = "cuda:0"):
    print(f"\nMining batch '{batch_name}' from {scan_dir}", flush=True)

    batch_output = output_base / batch_name
    ad_crops_dir = batch_output / "ad_crops"
    hard_neg_boxed_dir = batch_output / "hard_negative_boxed_news"
    hard_neg_aspect_dir = batch_output / "hard_negative_aspect_ratio"
    hard_neg_tables_dir = batch_output / "hard_negative_tables"
    all_non_ads_dir = batch_output / "non_ad_crops"
    metadata_path = batch_output / "batch_mining_metadata.json"

    for d in (ad_crops_dir, hard_neg_boxed_dir, hard_neg_aspect_dir, hard_neg_tables_dir, all_non_ads_dir):
        d.mkdir(parents=True, exist_ok=True)

    load_yolo_layout_model()
    lenet, resnet = load_seed_classifiers(device, ckpt_dir)

    image_files = sorted(f for f in scan_dir.iterdir() if f.suffix.lower() in {".jpg", ".jpeg", ".png", ".tif"})
    print(f"Found {len(image_files)} pages in {batch_name}.", flush=True)

    batch_manifest = []
    total_ads_found = 0
    total_hard_negatives = 0
    start_batch_time = time.time()

    for p_idx, img_p in enumerate(image_files, 1):
        t0 = time.time()
        orig_img = Image.open(img_p).convert("RGB")
        w_orig, h_orig = orig_img.size
        full_gray = cv2.cvtColor(np.array(orig_img), cv2.COLOR_RGB2GRAY)

        raw_dets = predict_layout_regions(orig_img, conf=0.18, iou=0.45, imgsz=1024, device=device)

        page_records = []
        page_tensors = []
        page_crops = []
        page_meta = []

        for d in raw_dets:
            lbl = d["label"].lower()
            x1, y1, x2, y2 = [int(round(v)) for v in d["box"]]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w_orig, x2), min(h_orig, y2)
            bw, bh = x2 - x1, y2 - y1
            if bw < 15 or bh < 15:
                continue

            crop_rgb = orig_img.crop((x1, y1, x2, y2))
            crop_gray = full_gray[y1:y2, x1:x2]

            typo_info = compute_typographic_entropy(crop_gray)
            shannon_h = typo_info.get("run_entropy", 0.0)
            perplexity = round(float(2.0 ** shannon_h), 3) if shannon_h > 0 else 1.0
            char_count = typo_info.get("char_count", 0)
            gamma = compute_boundary_insulation(full_gray, (x1, y1, x2, y2))

            page_tensors.append(crop_transform(crop_rgb))
            page_crops.append(crop_rgb)
            page_meta.append({
                "box": [x1, y1, x2, y2],
                "label": lbl,
                "bw": bw,
                "bh": bh,
                "aspect_ratio": round(bw / float(bh + 1e-4), 3),
                "rel_area": round((bw * bh) / float(w_orig * h_orig), 4),
                "shannon_H": round(shannon_h, 4),
                "perplexity": perplexity,
                "gamma": round(gamma, 4),
                "char_count": char_count,
            })

        if page_tensors:
            batch_tensor = torch.stack(page_tensors).to(device)
            with torch.no_grad():
                resnet_probs = torch.softmax(resnet(batch_tensor), dim=1)[:, 1].cpu().numpy()
                lenet_probs = torch.softmax(lenet(batch_tensor), dim=1)[:, 1].cpu().numpy()
        else:
            resnet_probs, lenet_probs = [], []

        page_ad_count = 0
        page_hn_count = 0

        for i, meta in enumerate(page_meta):
            r_prob = float(resnet_probs[i])
            l_prob = float(lenet_probs[i])
            lbl = meta["label"]
            x1, y1, _, _ = meta["box"]
            bw, bh = meta["bw"], meta["bh"]
            gamma = meta["gamma"]
            perp = meta["perplexity"]
            crop_img = page_crops[i]
            crop_id = f"{batch_name}_P{p_idx:03d}_R{i:03d}_x{x1}_y{y1}"

            is_ad = (
                (r_prob >= 0.70)
                or (gamma >= 0.50 and perp >= 1.70 and r_prob >= 0.35)
                or (lbl in {"advertisement", "figure"} and r_prob >= 0.45)
            )
            # Top 5.5% is the Jugantar running header strip, never an ad.
            if y1 < (h_orig * 0.055):
                is_ad = False

            if is_ad:
                save_fn = f"Ad_{crop_id}.png"
                crop_img.save(ad_crops_dir / save_fn)
                meta["class"] = "ad"
                meta["saved_file"] = str(ad_crops_dir / save_fn)
                page_ad_count += 1
                total_ads_found += 1
            else:
                saved_as_hn = False
                # Boxed news bulletins have strong borders, which is what used to cause false alarms.
                if gamma >= 0.35 and r_prob < 0.70:
                    crop_img.save(hard_neg_boxed_dir / f"HN_BoxedNews_{crop_id}.png")
                    meta["class"] = "hard_negative_boxed_news"
                    saved_as_hn = True
                # Skinny single-column articles get squashed by 224x224 letterboxing, so keep them too.
                elif (bh / float(bw + 1e-4) >= 4.5 or bw / float(bh + 1e-4) >= 4.5) and (bw * bh > 5000):
                    crop_img.save(hard_neg_aspect_dir / f"HN_ExtremeAspect_{crop_id}.png")
                    meta["class"] = "hard_negative_aspect_ratio"
                    saved_as_hn = True
                elif lbl in {"table", "table-of-contents", "index"} or (
                    meta["char_count"] > 30 and perp > 2.0 and gamma < 0.3
                ):
                    crop_img.save(hard_neg_tables_dir / f"HN_TableScore_{crop_id}.png")
                    meta["class"] = "hard_negative_tables"
                    saved_as_hn = True
                else:
                    crop_img.save(all_non_ads_dir / f"NonAd_{lbl}_{crop_id}.png")
                    meta["class"] = "non_ad"

                if saved_as_hn:
                    page_hn_count += 1
                    total_hard_negatives += 1

            meta["resnet_p"] = round(r_prob, 4)
            meta["lenet_p"] = round(l_prob, 4)
            page_records.append(meta)

        elapsed = time.time() - t0
        print(
            f"[{p_idx:03d}/{len(image_files):03d}] {img_p.name} ({elapsed:.1f}s) -> "
            f"{len(raw_dets)} regions | {page_ad_count} ads | {page_hn_count} hard negatives",
            flush=True,
        )

        batch_manifest.append({
            "page_index": p_idx,
            "filename": img_p.name,
            "regions_total": len(raw_dets),
            "ads_found": page_ad_count,
            "hard_negatives": page_hn_count,
            "regions": page_records,
        })

    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(batch_manifest, f, indent=2)

    mins = (time.time() - start_batch_time) / 60.0
    print(f"Finished {batch_name} in {mins:.2f} min -> ads: {total_ads_found}, hard_neg: {total_hard_negatives}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Mine ad and hard-negative crops from newspaper scan batches.")
    parser.add_argument("--scans-root", type=str, required=True, help="Root folder containing batch subdirectories.")
    parser.add_argument("--batches", nargs="+", default=["batch_2", "batch_3", "batch_4", "batch_5", "batch_6", "batch_7", "batch_8"])
    parser.add_argument("--output-base", type=str, required=True, help="Destination root folder for mined crops.")
    parser.add_argument("--checkpoints-dir", type=str, default=str(REPO_ROOT / "checkpoints"))
    args = parser.parse_args()

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    for b in args.batches:
        b_dir = Path(args.scans_root) / b
        if b_dir.exists():
            process_batch(b, b_dir, Path(args.output_base), Path(args.checkpoints_dir), device=device)
        else:
            print(f"Skipping missing folder: {b_dir}", flush=True)
