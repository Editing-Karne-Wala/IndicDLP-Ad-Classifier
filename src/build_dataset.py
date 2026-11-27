"""
Stratified 80/10/10 dataset compiler that merges mined 700-scan crops
with the initial 100-scan benchmark dataset.

Original source paths used during creation:
  Mined 700-scan crops: C:\\Users\\shiny\\Desktop\\Detected_Advertisements_700
  Previous crops:       C:\\Users\\shiny\\Desktop\\Ad_Dataset
  Output dataset:       C:\\Users\\shiny\\Desktop\\Hardened_Ad_Dataset
"""

import argparse
import json
import random
import shutil
from pathlib import Path

RANDOM_SEED = 42
TRAIN_RATIO = 0.80
VAL_RATIO = 0.10
TEST_RATIO = 0.10


def compile_dataset(source_700_dir: Path, prev_dataset_dir: Path | None, output_dir: Path, seed: int = RANDOM_SEED):
    random.seed(seed)

    for split in ("train", "val", "test"):
        for cls in ("ad", "non_ad"):
            (output_dir / split / cls).mkdir(parents=True, exist_ok=True)

    ad_files = []
    non_ad_files = []

    print(f"Scanning mined crops under {source_700_dir}...", flush=True)
    for batch_dir in sorted(source_700_dir.iterdir()):
        if not batch_dir.is_dir():
            continue

        for f in (batch_dir / "ad_crops").glob("*.png") if (batch_dir / "ad_crops").exists() else []:
            ad_files.append((f, f"700_{batch_dir.name}_{f.name}"))

        for prefix, sub in [
            ("HN_Boxed", "hard_negative_boxed_news"),
            ("HN_Aspect", "hard_negative_aspect_ratio"),
            ("700_StdNonAd", "non_ad_crops"),
        ]:
            sub_dir = batch_dir / sub
            if sub_dir.exists():
                for f in sub_dir.glob("*.png"):
                    non_ad_files.append((f, f"{prefix}_{batch_dir.name}_{f.name}"))

    # Merge the initial 8,236-crop benchmark split so we don't lose earlier labeled samples.
    if prev_dataset_dir and prev_dataset_dir.exists():
        print(f"Merging previous dataset from {prev_dataset_dir}...", flush=True)
        for split in ("train", "val", "test"):
            for cls_name, target_list in [("ad", ad_files), ("non_ad", non_ad_files)]:
                cls_dir = prev_dataset_dir / split / cls_name
                if cls_dir.exists():
                    for f in cls_dir.glob("*.png"):
                        target_list.append((f, f"prev_{split}_{f.name}"))

    random.shuffle(ad_files)
    random.shuffle(non_ad_files)

    manifest = {
        "dataset_name": output_dir.name,
        "random_seed": seed,
        "split_ratios": {"train": TRAIN_RATIO, "val": VAL_RATIO, "test": TEST_RATIO},
        "counts": {
            "total_samples": len(ad_files) + len(non_ad_files),
            "total_ads": len(ad_files),
            "total_non_ads": len(non_ad_files),
            "train": {"ad": 0, "non_ad": 0, "total": 0},
            "val": {"ad": 0, "non_ad": 0, "total": 0},
            "test": {"ad": 0, "non_ad": 0, "total": 0},
        },
    }

    def split_and_copy(file_list, class_label):
        n = len(file_list)
        n_train = int(n * TRAIN_RATIO)
        n_val = int(n * VAL_RATIO)
        slices = [
            ("train", file_list[:n_train]),
            ("val", file_list[n_train : n_train + n_val]),
            ("test", file_list[n_train + n_val :]),
        ]
        for split_name, items in slices:
            target_dir = output_dir / split_name / class_label
            print(f"Copying {len(items)} {class_label} samples to {split_name}/...", flush=True)
            for src_path, unique_name in items:
                dst_path = target_dir / unique_name
                if not dst_path.exists():
                    shutil.copy2(src_path, dst_path)
            manifest["counts"][split_name][class_label] = len(items)
            manifest["counts"][split_name]["total"] += len(items)

    split_and_copy(ad_files, "ad")
    split_and_copy(non_ad_files, "non_ad")

    manifest_path = output_dir / "dataset_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(f"Done. Saved manifest to {manifest_path}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compile stratified train/val/test Ad dataset.")
    parser.add_argument("--source-700", type=str, required=True, help="Folder containing mined batch_2..batch_8 crops.")
    parser.add_argument("--prev-dataset", type=str, default=None, help="Optional initial Ad_Dataset folder to merge.")
    parser.add_argument("--output-dir", type=str, required=True, help="Target stratified dataset folder.")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    args = parser.parse_args()

    prev = Path(args.prev_dataset) if args.prev_dataset else None
    compile_dataset(Path(args.source_700), prev, Path(args.output_dir), seed=args.seed)
