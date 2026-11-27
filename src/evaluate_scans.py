"""
Real-world broadsheet ad detector combining YOLOv10x region proposals,
structural editorial guards, and batched ResNet-18 classification.

Draws green boxes around predicted ads and blue/amber boxes around protected
editorial text and portraits so you can visually verify page outputs.
"""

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
from models_benchmark import build_resnet18

# Structural YOLO classes that belong strictly to news/page layout and shouldn't go to the ad classifier.
EDITORIAL_LABELS = {
    "headline", "title", "flag", "header", "sub-title", "sub-headline",
    "heading", "section-title", "sub-section-title", "subsub-headline",
    "dateline", "folio", "table-of-contents", "index",
    "caption", "figure-caption", "table-caption", "author",
}

eval_transform = transforms.Compose([
    AspectRatioPad(target_size=(224, 224), fill=255),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def evaluate_folder(
    input_dir: Path,
    annotated_dir: Path,
    metrics_json_path: Path,
    checkpoint_path: Path,
    crops_dir: Path | None = None,
    dataset_name: str | None = None,
):
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    use_cuda = device.startswith("cuda")
    name = dataset_name or input_dir.name

    annotated_dir.mkdir(parents=True, exist_ok=True)
    metrics_json_path.parent.mkdir(parents=True, exist_ok=True)
    if crops_dir is not None:
        crops_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading YOLOv10x and {checkpoint_path.name} on {device}...", flush=True)
    load_yolo_layout_model()
    resnet = build_resnet18(num_classes=2, pretrained=False).to(device)
    resnet.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=True))
    resnet.eval()

    image_files = sorted(f for f in input_dir.iterdir() if f.suffix.lower() in {".jpg", ".jpeg", ".png"})
    print(f"Running detector on {len(image_files)} scans in '{input_dir}'...", flush=True)

    summary_results = []
    total_start = time.time()

    for p_idx, img_p in enumerate(image_files, 1):
        t0 = time.time()
        orig_img = Image.open(img_p).convert("RGB")
        w_orig, h_orig = orig_img.size
        full_np = np.array(orig_img)
        full_gray = cv2.cvtColor(full_np, cv2.COLOR_RGB2GRAY)
        annotated_cv = cv2.cvtColor(full_np, cv2.COLOR_RGB2BGR)

        is_front_page = "page_001" in img_p.name.lower()
        # Slightly lower YOLO conf (0.15) so small classified boxes in ad-heavy pages aren't skipped.
        raw_dets = predict_layout_regions(orig_img, conf=0.15, iou=0.40, imgsz=1024, device=device)

        candidate_tensors, candidate_meta, candidate_crops, editorial_regions = [], [], [], []
        caption_boxes = [
            d["box"] for d in raw_dets if d["label"].lower() in {"caption", "figure-caption", "table-caption"}
        ]

        for d in raw_dets:
            lbl = d["label"].lower()
            x1, y1, x2, y2 = [int(round(v)) for v in d["box"]]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w_orig, x2), min(h_orig, y2)
            bw, bh = x2 - x1, y2 - y1
            if bw < 15 or bh < 15:
                continue

            box = [x1, y1, x2, y2]

            if lbl in EDITORIAL_LABELS:
                editorial_regions.append({"box": box, "label": lbl, "reason": "editorial_grammar"})
                continue

            # Front pages have the Jugantar banner and lead headlines in the top ~18%,
            # while inner pages just have a thin running date/page header (~5.5%).
            if is_front_page and y1 < h_orig * 0.18:
                editorial_regions.append({"box": box, "label": lbl, "reason": "masthead_protection_zone"})
                continue
            if y1 < h_orig * 0.055:
                editorial_regions.append({"box": box, "label": lbl, "reason": "running_header_zone"})
                continue

            # Protect news photos/portraits that have a caption right next to them or sit in top news without borders.
            if lbl == "figure":
                has_caption = False
                for cx1, cy1, cx2, cy2 in caption_boxes:
                    if (0 <= cy1 - y2 <= 65 or 0 <= y1 - cy2 <= 65) and (min(x2, cx2) - max(x1, cx1) > 20):
                        has_caption = True
                        break
                gamma_fig = compute_boundary_insulation(full_gray, (x1, y1, x2, y2))
                if has_caption or (y1 < h_orig * 0.40 and gamma_fig < 0.35):
                    editorial_regions.append({"box": box, "label": lbl, "reason": "news_portrait"})
                    continue

            crop = orig_img.crop((x1, y1, x2, y2))
            crop_gray = full_gray[y1:y2, x1:x2]
            typo = compute_typographic_entropy(crop_gray)
            gamma = compute_boundary_insulation(full_gray, (x1, y1, x2, y2))

            candidate_tensors.append(eval_transform(crop))
            candidate_crops.append(crop)
            candidate_meta.append({
                "box": box,
                "bw": bw,
                "bh": bh,
                "yolo_label": lbl,
                "gamma": gamma,
                "typo_density": typo.get("char_density", 0.0),
                "char_count": typo.get("char_count", 0),
                "shannon_H": typo.get("run_entropy", 0.0),
            })

        if candidate_tensors:
            batch_tensor = torch.stack(candidate_tensors).to(device)
            with torch.no_grad():
                with torch.amp.autocast("cuda", enabled=use_cuda):
                    logits = resnet(batch_tensor)
                    probs = torch.softmax(logits, dim=1)[:, 1].cpu().tolist()
        else:
            probs = []

        page_ads, page_news = [], []
        for idx, meta in enumerate(candidate_meta):
            x1, y1, x2, y2 = meta["box"]
            prob = float(probs[idx])
            crop = candidate_crops[idx]
            lbl = meta["yolo_label"]
            char_cnt = meta["char_count"]
            bw, bh = meta["bw"], meta["bh"]
            area = bw * bh

            # Guard against long vertical news columns getting squashed by 224x224 padding,
            # and skip tiny 1-2 line news fillers unless YOLO already tagged them as advertisement.
            is_tall_news_col = (lbl in {"paragraph", "bodytext", "ordered-list", "unordered-list", "sidebar"}) and (
                bw < 300 and bh > 450
            )
            is_tiny_filler = (lbl != "advertisement") and (bh < 60 or area < 14000)

            if is_tall_news_col or is_tiny_filler:
                is_ad = False
            elif lbl in {"figure", "image"}:
                # Posters/illustrated ads usually have ad copy inside; plain editorial photos don't.
                is_ad = char_cnt >= 10 and prob >= 0.85
            elif lbl in {"paragraph", "bodytext", "ordered-list", "unordered-list"}:
                # Paragraphs need a high threshold so normal news columns don't get dropped.
                is_ad = prob >= 0.88
            else:
                is_ad = (prob >= 0.70) or (lbl == "advertisement" and prob >= 0.30)

            meta["ad_probability"] = round(prob, 4)

            if is_ad:
                page_ads.append(meta)
                if crops_dir is not None:
                    crop.save(crops_dir / f"{name}_P{p_idx:02d}_Ad{len(page_ads):02d}_{img_p.stem}_x{x1}_y{y1}.png")
                cv2.rectangle(annotated_cv, (x1, y1), (x2, y2), (0, 220, 50), 3)
                cv2.putText(
                    annotated_cv,
                    f"AD ({prob*100:.0f}%)",
                    (x1 + 4, max(22, y1 + 18)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 220, 50),
                    2,
                    cv2.LINE_AA,
                )
            else:
                page_news.append(meta)
                cv2.rectangle(annotated_cv, (x1, y1), (x2, y2), (230, 80, 20), 1)

        for ed in editorial_regions:
            ex1, ey1, ex2, ey2 = ed["box"]
            cv2.rectangle(annotated_cv, (ex1, ey1), (ex2, ey2), (255, 180, 0), 1)

        annotated_save_path = annotated_dir / f"Annotated_{img_p.name}"
        cv2.imwrite(str(annotated_save_path), annotated_cv)

        elapsed = time.time() - t0
        print(
            f"[{p_idx:02d}/{len(image_files):02d}] {img_p.name} ({elapsed:.2f}s) -> "
            f"{len(page_ads)} Ads | {len(page_news) + len(editorial_regions)} Protected News",
            flush=True,
        )

        summary_results.append({
            "page_index": p_idx,
            "filename": img_p.name,
            "total_regions": len(raw_dets),
            "verified_ads": len(page_ads),
            "protected_news": len(page_news) + len(editorial_regions),
            "editorial_shielded": len(editorial_regions),
            "annotated_scan_path": str(annotated_save_path),
            "ads": page_ads,
        })

    total_time = time.time() - total_start
    total_ads = sum(r["verified_ads"] for r in summary_results)
    total_news = sum(r["protected_news"] for r in summary_results)

    with open(metrics_json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "dataset": name,
                "total_pages": len(image_files),
                "execution_time_sec": round(total_time, 2),
                "total_ads_verified": total_ads,
                "total_news_protected": total_news,
                "pages": summary_results,
            },
            f,
            indent=2,
        )

    print(
        f"\nCompleted '{name}' in {total_time:.2f}s ({total_time/max(1, len(image_files)):.2f}s/page) -> "
        f"{total_ads} ads, {total_news} protected editorial regions",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Ad Detector on real newspaper scan batches.")
    parser.add_argument("--input-dir", type=str, required=True, help="Folder of raw .jpg/.png broadsheet scans.")
    parser.add_argument("--output-dir", type=str, default=str(REPO_ROOT / "results" / "annotated_scans" / "custom"))
    parser.add_argument("--metrics-out", type=str, default=None)
    parser.add_argument("--crops-dir", type=str, default=None, help="Optional folder to save cropped ad PNGs.")
    parser.add_argument("--checkpoint", type=str, default=str(REPO_ROOT / "checkpoints" / "hardened_best_resnet18.pt"))
    parser.add_argument("--dataset-name", type=str, default=None)
    args = parser.parse_args()

    inp = Path(args.input_dir)
    name = args.dataset_name or inp.name
    metrics_path = Path(args.metrics_out) if args.metrics_out else (REPO_ROOT / "results" / "metrics" / f"precision_real_world_{name}.json")
    crops_path = Path(args.crops_dir) if args.crops_dir else None

    evaluate_folder(
        input_dir=inp,
        annotated_dir=Path(args.output_dir),
        metrics_json_path=metrics_path,
        checkpoint_path=Path(args.checkpoint),
        crops_dir=crops_path,
        dataset_name=name,
    )
