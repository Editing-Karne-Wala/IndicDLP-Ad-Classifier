# Detection of Advertisements in Historical Bengali Newspapers

**Project:** IndicDLP (Jugantar 1946 Broadsheet Archive)  
**Institution:** IDEAS-TIH, ISI Kolkata / DST  
**Supervision:** Dr. Sujoy Kumar Biswas, Dr. Ritam Ghosh, Prof. Dipti Prasad Mukherjee  
**Checkpoint:** `checkpoints/hardened_best_resnet18.pt`  
**Notebook:** `notebooks/hardened_ad_classifier_benchmark.ipynb`  

---

### Abstract
Digitizing historical Indian newspapers requires accurate separation of editorial content from commercial advertisements prior to Optical Character Recognition (OCR). In practice, degraded print scans from archival broadsheets—characterized by faded ink, bleed-through, broken borders, and dense multi-column layouts—significantly increase OCR latency and error rates, while causing generic layout detectors to output thousands of advertisement regions alongside news articles. During our 100-page Bengali annotation pass on the 1946 *Jugantar* archive (`IndicDLP`), 2,508 out of 8,258 automatically detected regions (30.4%) were advertisements that had to be manually pruned in Label Studio before yielding 5,750 clean editorial boxes (5,707 Bengali transcriptions), demonstrating the need for automated pre-OCR ad filtering.

To address this, we present an end-to-end advertisement detection benchmark built over 800 *Jugantar* (1946) broadsheet scans. To eliminate false alarms on bordered editorial bulletins and narrow single-column stories that previously degraded full-page inference, we mined hard negatives across 700 unseen scans to construct a stratified 68,043-crop dataset (`Hardened_Ad_Dataset`: 54,434 train, 6,803 validation, 6,806 test). Bounding boxes of varying aspect ratios are standardized using bicubic 224 x 224 aspect-ratio-preserving letterbox padding to prevent distortion of Bengali character strokes. Tuning all hyperparameters and class-aware thresholds strictly on the validation set, ResNet-18 achieves 85.01% accuracy, 0.8395 F1-score, and 0.9334 ROC-AUC on the held-out test split—reducing editorial false positives by 27.1% compared to a Modified LeNet-5 baseline (82.41% accuracy, 0.8203 F1). Combined with structural layout gating (masthead shielding, editorial label exclusion, and caption pairing) in full-page inference across 30 real-world broadsheets, the pipeline isolates 367 advertisements while protecting 2,247 editorial regions at ~4.85 seconds per page, directly reducing downstream OCR overhead and manual cleanup.

**Keywords:** Historical Document Analysis, Advertisement Detection, Document Layout Analysis, Bengali OCR, Hard Negative Mining, LeNet-5, ResNet-18

---

## 1. Why We Rebuilt the Dataset

Our first LeNet-5 and ResNet-18 models got around 98% accuracy on the initial 8,236-crop dataset (`Ad_Dataset`), yet when we tested them on full broadsheet scans, they produced way too many false positives. Whenever an editorial news box, war bulletin, or market/sports table had a rectangular border around it, the CNN saw a border and assumed it was an ad. On top of that, tall single-column news stories got squashed sideways into thin strips by `224x224` padding and started looking like text classifieds.

Instead of blindly dumping more random paragraphs into training, we ran an offline GPU mining pass (`src/mine_crops.py` combining YOLOv10x proposals, Otsu/run-length typographic checks, edge boundary checks, and our initial classifiers) across 700 unseen scans (`batch_2` to `batch_8`) to specifically pull **hard negatives**:
- Boxed editorial announcements / bulletins with borders: ~28,285 crops (`hard_negative_boxed_news`)
- Tall single-column stories (`H/W >= 4.5`): ~1,262 crops (`hard_negative_aspect_ratio`)
- Standard non-ad news text + baseline `Ad_Dataset` non-ads: ~8,091 crops
- Confirmed ads (both illustrated brand ads and pure-text classifieds): 30,405 crops

Merging those with the initial 8,236-crop dataset and splitting 80/10/10 with random seed `42` gave us `Hardened_Ad_Dataset` (**68,043 crops total**):
- `train/`: 54,434 crops (24,324 `ad`, 30,110 `non_ad`)
- `val/`: 6,803 crops (3,040 `ad`, 3,763 `non_ad`)
- `test/`: 6,806 crops (3,041 `ad`, 3,765 `non_ad`)

Full split counts are recorded in [dataset/dataset_manifest.json](dataset/dataset_manifest.json), and 30 representative crops (15 `ad`, 15 `non_ad` hard negatives) are included under `dataset/samples/`.

### Source of the 800-Scan Newspaper Archive (`interns.xlsx`)

The raw 1946 Jugantar broadsheet scans behind all ad and non-ad crops came from the Google Sheets distribution list forwarded on Discord by Dr. Ritam Ghosh. A downloadable copy of that original sheet is stored directly in this repository at **[dataset/interns.xlsx](dataset/interns.xlsx)**:

| Batch Archive | Date Span (Excel Serial) | Original Google Drive Link (from `dataset/interns.xlsx`) |
| :--- | :---: | :--- |
| `batch_01.zip` | 16803 – 16816 | https://drive.google.com/file/d/1EkpXxh-sOk3likaH73axtMJNPoFrg6Ah/view?usp=drive_link |
| `batch_02.zip` | 16816 – 16829 | https://drive.google.com/file/d/1vpuU0KN0zbkPw8_r96bt7WhCXKleTzYN/view?usp=sharing |
| `batch_03.zip` | 16830 – 16844 | https://drive.google.com/file/d/1TmeUrTtSsHOstzBPugKvYuXs7iBcDXS7/view?usp=drive_link |
| `batch_04.zip` | 16844 – 16858 | https://drive.google.com/file/d/1lmIYKhyrevCRpHqifrvC0RmJK6-Rc4Tg/view?usp=sharing |
| `batch_05.zip` | 16859 – 16872 | https://drive.google.com/file/d/1BflCfYTvF5t_q1jst6h7FlHVxbkGYnxp/view?usp=sharing |
| `batch_06.zip` | 16872 – 16887 | https://drive.google.com/file/d/1gOtKQ0HyYulaSDzFqVSYXPBMXc9zsNCA/view?usp=sharing |
| `batch_07.zip` | 16888 – 16902 | https://drive.google.com/file/d/12rQoNbYFPgtDUJ26SH5L-3WiHleKnduN/view?usp=sharing |
| `batch_08.zip` | 16902 – 16917 | https://drive.google.com/file/d/1B7MYUybrZiPgh11Z1v7hLRNSFTzxF-p7/view?usp=sharing |

*(In our extraction, `batch_01` was split into `test_1`–`test_10` of 10 pages each = 100 scans, while `batch_02`–`batch_08` were mined as 100-page batches `batch_2`–`batch_8` = 700 scans.)*

---

## 2. Handling Arbitrary Bounding Box Sizes (`224 x 224` Letterbox Padding)

Historical newspaper cutouts vary drastically in dimensions—ranging from wide multi-column display banners (`~900 x 250 px`) to tiny classified boxes (`~220 x 75 px`) and tall skinny single columns (`~220 x 700 px`).

Naive resizing directly to `224 x 224` warps aspect ratios and squeezes Bengali character strokes horizontally. Instead, `AspectRatioPad` in `src/ad_dataset.py` enforces **aspect-ratio-preserving letterbox padding to `224 x 224`** (standard ResNet-18 spatial resolution):
1. Scale each RGB crop with `Image.thumbnail((224, 224), BICUBIC)` so its longer edge is `224 px` while preserving its exact `W/H` ratio.
2. Pad symmetrically on all sides (`fill=255`) to form a uniform `224 x 224 x 3` tensor before ImageNet mean/std normalization (note: keeping `fill=255` identical across `train`, `val`, `test`, and inference ensures exact consistency with the saved checkpoints).
3. Combine with light print-scan training augmentations (`RandomHorizontalFlip`, `RandomRotation(-3, 3)` filled with `255`, and subtle `ColorJitter`).

---

## 3. Original Working Directories vs. Clean Repository Structure

While running experiments, raw files were scattered across Desktop, Downloads, and the main studio repo. In this standalone Git repository (`IndicDLP-Ad-Classifier`), everything related to the Ad Classifier has been grouped cleanly:

| Clean Path in This Repo | Original Directory Used on Disk | Notes |
| :--- | :--- | :--- |
| `src/ad_dataset.py` | `IndicDLP-Live-Layout-Studio\ad_dataset.py` | 224x224 aspect-ratio pad & Dataset loader |
| `src/models_benchmark.py` | `IndicDLP-Live-Layout-Studio\models_benchmark.py` | `ModifiedLeNet5` and `build_resnet18` |
| `src/layout_and_features.py` | `IndicDLP-Live-Layout-Studio\model_inference.py`, `ad_image_disambiguator.py` | YOLOv10x wrapper + Otsu/edge helpers (cleaned key mismatch) |
| `src/mine_crops.py` | `IndicDLP-Live-Layout-Studio\mine_hard_negatives_and_ads.py`, `run_all_remaining_batches.py` | Single parameterized 700-scan miner |
| `src/build_dataset.py` | `IndicDLP-Live-Layout-Studio\build_hardened_dataset.py` | Stratified 80/10/10 dataset compiler |
| `src/train_benchmark.py` | `IndicDLP-Live-Layout-Studio\train_hardened_benchmark.py` | FP16 benchmark training script |
| `src/evaluate_scans.py` | `IndicDLP-Live-Layout-Studio\evaluate_precision_ad_detector.py` | Real-world broadsheet evaluator |
| `src/build_notebook.py` | `IndicDLP-Live-Layout-Studio\build_hardened_notebook.py` | Notebook generator |
| `checkpoints/` | `IndicDLP-Live-Layout-Studio\checkpoints\` | `hardened_best_lenet.pt`, `hardened_best_resnet18.pt` |
| `dataset/` | `Desktop\Hardened_Ad_Dataset\` & `Desktop\Ad_Dataset\` | Manifest, 30 sample crops, & **[interns.xlsx](dataset/interns.xlsx)** source sheet |
| `tests/` | *(added in standalone repo)* | Unit & smoke tests verifying padding, checkpoints, and feature helpers |
| `results/metrics/` | `Desktop\Test{1,5,6}_RealWorld_Evaluation\` & `IndicDLP-Live-Layout-Studio\` | JSON metrics for test split and real-world batches |
| `results/annotated_scans/` | `Desktop\Test{1,5,6}_RealWorld_Evaluation\annotated_scans\` | Visual output JPEGs for `test1`, `test5`, `test6` |
| `notebooks/` | `IndicDLP-Live-Layout-Studio\hardened_ad_classifier_benchmark.ipynb` | Executed notebook with all charts |
| *(external scans)* | `Downloads\Newspaper_Scans\Extracted\{test_1..test_10, Further_Extractions\batch_2..batch_8}` | 800 raw broadsheet scans (`1714x2420`) |
| *(external mined crops)* | `Desktop\Detected_Advertisements_700\` & `Desktop\Detected_Advertisements\` | Intermediate mined batch folders (`59,807` + initial crops) |

---

## 4. Validation Hyperparameter Tuning & Held-Out Test Set Evaluation

All hyperparameters and decision thresholds were set and locked strictly using the **`6,803`-crop `val/` evaluation split** (never tuned on test data), and only then evaluated once on the held-out **`6,806`-crop `test/` split**:
- Optimizer & Schedule: `AdamW` (`weight_decay=1e-4`) with `CosineAnnealingLR(T_max=4)`, `lr=1.5e-4` for ResNet-18 and `3e-4` for LeNet-5.
- Class Weighting: `CrossEntropyLoss` weighted by `w_ad = 30110 / 24324 = 1.238`, `w_non_ad = 1.0`.
- Checkpoint Selection: Saved best weights by highest validation F1 (`ResNet-18` peaked at Epoch 3 with `val_acc = 85.93%`, `val_f1 = 0.8505`).
- Inference Calibration: Threshold set to `0.70` overall, raised to `0.88` for YOLO `paragraph` boxes, and `0.85` + text-component count (`>= 10`) for `figure` boxes.

### Held-Out Test Set Results (`6,806` Unseen Crops)

| Metric | LeNet-5 (Baseline) | ResNet-18 | Difference |
| :--- | :---: | :---: | :---: |
| Accuracy | 82.41% | **85.01%** | +2.60% |
| Precision | 75.47% | **80.48%** | +5.01% |
| Recall (Ads) | **89.84%** | 87.73% | -2.11% |
| F1-Score | 0.8203 | **0.8395** | +0.0192 |
| ROC-AUC | 0.9130 | **0.9334** | +0.0204 |
| False Positives | 888 | **647** | -241 (-27.1% FP) |

Confusion matrices (`[[TN, FP], [FN, TP]]`):
- LeNet-5: `[[2877, 888], [309, 2732]]`
- ResNet-18: `[[3118, 647], [373, 2668]]`

Accuracy is lower than the initial 98% easy benchmark because this test split is intentionally loaded with deceptive bordered news columns rather than plain paragraphs. On those hard cases, LeNet-5 plateaus around 82% while ResNet-18 cuts editorial false alarms by 27.1%.

---

## 5. Real-World Broadsheet Validation (`test1`, `test5`, `test6`)

When we first ran ResNet-18 straight on full pages, it still flagged front-page mastheads, headlines, datelines, and leader portraits as ads because a cropped CNN has no idea where a box sits on the page or what YOLO class it came from.

To fix this in `src/evaluate_scans.py`, we added structural gating around batched ResNet-18 inference:
1. Ignore editorial taxonomy classes (`headline`, `sub-headline`, `title`, `dateline`, `folio`, `caption`, `figure-caption`, `author`, etc.).
2. Shield top masthead/running header zones (`y1 < 0.18 * H` on `page_001`, `y1 < 0.055 * H` on inner pages).
3. Protect editorial photos (`figure` adjacent to a caption, or inside upper news blocks without strong enclosing borders), and require internal text components (`char_count >= 10`) plus high confidence (`>= 0.85`) for ad posters.
4. Block tall single-column news paragraphs (`bw < 300` and `bh > 450`) and tiny 1-2 line news fillers (`bh < 60` or `area < 14000`), and require `prob >= 0.88` on generic `paragraph` regions.

### Observed Results Across 30 Real Scans

| Batch (10 Pages Each) | Verified Ads (Green) | Protected Editorial (Blue/Amber) | Runtime |
| :--- | :---: | :---: | :---: |
| `test1` (`results/metrics/precision_real_world_test1.json`) | **136** | **739** | 47.80s (4.78s/page) |
| `test5` (`results/metrics/precision_real_world_test5.json`) | **113** | **764** | 46.00s (4.60s/page) |
| `test6` (`results/metrics/precision_real_world_test6.json`) | **118** | **744** | 51.69s (5.17s/page) |

What we saw inspecting the annotated pages (`results/annotated_scans/`):
- **Front pages (`page_001`):** Mastheads, headlines, and Gandhi/Bose portraits stayed untouched, while bottom display ads (Pioneer Bank, Darjeeling Bank, Blood-Vita) were boxed cleanly at 100%.
- **News pages (`1946-01-06_page_008.jpg`, `1946-01-10_page_003.jpg`):** `page_008` dropped from 14 false positives down to 1 (`115` editorial boxes protected). `page_003` caught all 4 commercial/notice blocks cleanly with 1 paragraph false positive.
- **Commercial pages (`page_005`):** Caught 29-43 ads per page (including small classifieds) while keeping mixed-in news columns (Sabha-Samiti, Share Market, Betar-Jagat radio listings) protected.
- **Known remaining gaps:** Roughly 1 single-column news paragraph per news page still crosses `0.88`, ear-panel ads next to the front-page masthead get blocked by `y1 < 0.18 * H`, and 2-3 cinema ads on crowded `page_005` sheets can be missed when YOLO labels them `paragraph`/`figure`.

---

## 6. How to Reproduce & Test These Results Step-by-Step

### Step 0: Run Automated Code & Evaluation Smoke Tests
Verify `224 x 224` padding, sample dataset loading, checkpoint evaluation, and OpenCV feature extraction directly from this repo:

```bash
python -m unittest tests/test_ad_classifier.py -v
```

And to re-evaluate the saved checkpoints directly on the held-out `test` (or `val`) split of `Hardened_Ad_Dataset` without retraining:

```bash
python src/train_benchmark.py --data-dir "C:\Users\shiny\Desktop\Hardened_Ad_Dataset" --eval-only --split test
```

### Step 1: Environment Setup & Weights
Install PyTorch (with CUDA if available) and dependencies from the repo root:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

Download the IndicDLP YOLOv10x layout weights (`md2_PT_indicdlp_FT.pt`) if not already present in `IndicDLP-Live-Layout-Studio\weights\`:

```bash
mkdir weights
curl -L -C - -o weights/md2_PT_indicdlp_FT.pt "https://zenodo.org/records/15881917/files/md2_PT_indicdlp_FT.pt?download=1"
```

*(Note: `src/layout_and_features.py` checks `INDICDLP_WEIGHTS_DIR`, then `./weights/`, then `../IndicDLP-Live-Layout-Studio/weights/` automatically.)*

### Step 2: (Fast Track) Reproduce Real-World Scan Annotations Using Pre-Trained Checkpoints
If you want to immediately verify the trained `hardened_best_resnet18.pt` checkpoint on raw newspaper scans:

```bash
python src/evaluate_scans.py --input-dir "C:\Users\shiny\Downloads\Newspaper_Scans\Extracted\test_1" --output-dir "results/annotated_scans/test1" --metrics-out "results/metrics/precision_real_world_test1.json" --dataset-name test1
python src/evaluate_scans.py --input-dir "C:\Users\shiny\Downloads\Newspaper_Scans\Extracted\test_5" --output-dir "results/annotated_scans/test5" --metrics-out "results/metrics/precision_real_world_test5.json" --dataset-name test5
python src/evaluate_scans.py --input-dir "C:\Users\shiny\Downloads\Newspaper_Scans\Extracted\test_6" --output-dir "results/annotated_scans/test6" --metrics-out "results/metrics/precision_real_world_test6.json" --dataset-name test6
```

### Step 3: (Full From-Scratch Track) Reproduce Crop Mining -> Dataset -> Training -> Charts
1. **Mine crops across all 7 batches (700 scans, offline GPU):**
   ```bash
   python src/mine_crops.py --scans-root "C:\Users\shiny\Downloads\Newspaper_Scans\Extracted\Further_Extractions" --batches batch_2 batch_3 batch_4 batch_5 batch_6 batch_7 batch_8 --output-base "C:\Users\shiny\Desktop\Detected_Advertisements_700"
   ```
2. **Compile and stratify the 68,043-crop dataset (seed 42):**
   ```bash
   python src/build_dataset.py --source-700 "C:\Users\shiny\Desktop\Detected_Advertisements_700" --prev-dataset "C:\Users\shiny\Desktop\Ad_Dataset" --output-dir "C:\Users\shiny\Desktop\Hardened_Ad_Dataset" --seed 42
   ```
3. **Train LeNet-5 & ResNet-18 and evaluate on the held-out test split:**
   ```bash
   python src/train_benchmark.py --data-dir "C:\Users\shiny\Desktop\Hardened_Ad_Dataset" --epochs 4 --batch-size 64
   ```
   *(Saves checkpoints to `checkpoints/hardened_best_lenet.pt`, `checkpoints/hardened_best_resnet18.pt`, and writes `results/metrics/hardened_benchmark_results.json`.)*
4. **Rebuild and execute the evaluation notebook with all charts:**
   ```bash
   python src/build_notebook.py
   jupyter nbconvert --to notebook --execute notebooks/hardened_ad_classifier_benchmark.ipynb --output hardened_ad_classifier_benchmark.ipynb
   ```

---

## 7. References

- He et al. (2016), Deep Residual Learning for Image Recognition (ResNet-18): https://arxiv.org/abs/1512.03385
- LeCun et al. (1998), Gradient-Based Learning Applied to Document Recognition (LeNet-5): http://vision.stanford.edu/cs598g_spring07/papers/Lecun98.pdf
- IndicDLP (AI4Bharat / IDEAS-TIH ISI Kolkata, 2025): https://indicdlp.github.io/ and https://huggingface.co/datasets/ai4bharat/indicdlp
- DocLayout-YOLO (OpenDataLab, 2024): https://github.com/opendatalab/DocLayout-YOLO
- Weighted Boxes Fusion (Solovyev et al., 2021): https://github.com/ZFTurbo/Weighted-Boxes-Fusion
- Primary archive & batch allocation sheet: **[dataset/interns.xlsx](dataset/interns.xlsx)** (Jugantar 1946 broadsheet scans, forwarded by Dr. Ritam Ghosh via Discord)
