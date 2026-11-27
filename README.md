# IndicDLP Ad Classifier

Standalone repository for the historical Bengali newspaper advertisement classifier (Jugantar 1946 archive), built as part of the IndicDLP document layout pipeline.

The goal here was to stop our CNN classifier from mistaking boxed news articles, war bulletins, and tall single-column stories for advertisements, while still catching both illustrated brand ads and dense pure-text classifieds.

---

## Repository Layout (And Original Source Directories)

All files from our rough working folders were organized into clean directories here:

| Clean Directory Here | What It Contains | Original Directory Used During Development |
| :--- | :--- | :--- |
| `src/` | Dataset loader, models, crop miner, dataset builder, training script, scan evaluator, notebook builder | `C:\Users\shiny\Documents\IndicDLP-Live-Layout-Studio\` |
| `checkpoints/` | Trained `hardened_best_resnet18.pt` and `hardened_best_lenet.pt` | `C:\Users\shiny\Documents\IndicDLP-Live-Layout-Studio\checkpoints\` |
| `dataset/` | `dataset_manifest.json` (68,043 split counts), **[interns.xlsx](dataset/interns.xlsx)** (source Google Drive links), + 30 sample crops | `C:\Users\shiny\Desktop\Hardened_Ad_Dataset\`, `Ad_Dataset\`, & `Documents\interns.xlsx` |
| `tests/` | `test_ad_classifier.py` (unit tests for `224x224` padding, sample dataset, checkpoints, feature helpers) | *(added in standalone repo)* |
| `results/metrics/` | Benchmark JSON (`hardened_benchmark_results.json`) & real-world batch JSONs (`test1`, `test5`, `test6`) | `IndicDLP-Live-Layout-Studio\` & `Desktop\Test{1,5,6}_RealWorld_Evaluation\` |
| `results/annotated_scans/` | Output broadsheet JPEGs with Green (Ad) and Blue/Amber (Editorial) boxes for `test1`, `test5`, `test6` | `C:\Users\shiny\Desktop\Test{1,5,6}_RealWorld_Evaluation\annotated_scans\` |
| `notebooks/` | Pre-rendered evaluation & plotting notebook (`hardened_ad_classifier_benchmark.ipynb`) | `C:\Users\shiny\Documents\IndicDLP-Live-Layout-Studio\hardened_ad_classifier_benchmark.ipynb` |
| `REPORT.md` | Full experiment report, metrics, limitations, and exact reproduction steps | `C:\Users\shiny\Desktop\TASK_2C_HARDENED_BENCHMARK_REPORT.md` |

External data / weights intentionally not duplicated in full inside Git due to size:
- Full 700 mined batch folders (`59,807` raw crops): `C:\Users\shiny\Desktop\Detected_Advertisements_700`
- Full stratified 68,043-crop image dataset (`4.0 GB`): `C:\Users\shiny\Desktop\Hardened_Ad_Dataset`
- Raw 800 newspaper scans (`test_1`–`test_10` and `batch_2`–`batch_8`): `C:\Users\shiny\Downloads\Newspaper_Scans\Extracted`
- IndicDLP YOLOv10x layout weights (`md2_PT_indicdlp_FT.pt`, 61 MB): `C:\Users\shiny\Documents\IndicDLP-Live-Layout-Studio\weights\md2_PT_indicdlp_FT.pt`

---

## Quick Setup & Reproduction

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

If you are running YOLOv10x layout detection on raw scans, download `md2_PT_indicdlp_FT.pt` into `weights/` (or set `INDICDLP_WEIGHTS_DIR`):

```bash
mkdir -p weights
curl -L -C - -o weights/md2_PT_indicdlp_FT.pt "https://zenodo.org/records/15881917/files/md2_PT_indicdlp_FT.pt?download=1"
```

### Run Unit Tests & Evaluate Saved Checkpoints

```bash
python -m unittest tests/test_ad_classifier.py -v
python src/train_benchmark.py --data-dir "C:\Users\shiny\Desktop\Hardened_Ad_Dataset" --eval-only --split test
```

### Run on a Folder of Newspaper Scans (Uses Existing Checkpoints)

```bash
python src/evaluate_scans.py --input-dir "path/to/scans" --output-dir "results/advertisement_scans/custom"
```

### Full Reproduction (Mining -> Dataset -> Training -> Notebook)

See **[REPORT.md](REPORT.md)** for the step-by-step commands and original data paths to reproduce all 68,043 crops, metrics, and charts from scratch.
