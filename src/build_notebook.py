"""
Generates notebooks/hardened_ad_classifier_benchmark.ipynb using repo-relative paths
so everything renders cleanly inside this repository.
"""

import json
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent
REPO_ROOT = SRC_DIR.parent
NOTEBOOK_PATH = REPO_ROOT / "notebooks" / "hardened_ad_classifier_benchmark.ipynb"


def build_notebook():
    cells = []

    def md(text):
        cells.append({
            "cell_type": "markdown",
            "metadata": {},
            "source": [line + "\n" for line in text.strip().split("\n")],
        })

    def code(text):
        cells.append({
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [line + "\n" for line in text.strip().split("\n")],
        })

    md(
        "# IndicDLP Ad Classifier: Benchmark & Real-World Evaluation\n"
        "Comparing **ModifiedLeNet5 (Baseline)** vs. **ResNet-18** on **68,043** historical newspaper crops "
        "(`Hardened_Ad_Dataset`), followed by end-to-end validation on full Jugantar broadsheet scans (`test1`, `test5`, `test6`)."
    )

    code(
        "import json\n"
        "import sys\n"
        "from pathlib import Path\n"
        "import cv2\n"
        "import numpy as np\n"
        "import matplotlib.pyplot as plt\n"
        "import seaborn as sns\n"
        "import torch\n\n"
        "sns.set_theme(style='whitegrid', palette='muted')\n"
        "plt.rcParams['figure.dpi'] = 120\n\n"
        "REPO_ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\n"
        "SRC_DIR = REPO_ROOT / 'src'\n"
        "if str(SRC_DIR) not in sys.path:\n"
        "    sys.path.insert(0, str(SRC_DIR))\n\n"
        "print('Repo Root:', REPO_ROOT)\n"
        "print('PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available())"
    )

    md(
        "## 1. Held-Out Test Metrics (6,806 Crops)\n"
        "Loaded from `results/metrics/hardened_benchmark_results.json`."
    )

    code(
        "with open(REPO_ROOT / 'results' / 'metrics' / 'hardened_benchmark_results.json', 'r', encoding='utf-8') as f:\n"
        "    results = json.load(f)\n\n"
        "lenet_res = results['lenet']['test_metrics']\n"
        "resnet_res = results['resnet18']['test_metrics']\n\n"
        "print('Metric             LeNet-5      ResNet-18')\n"
        "print('-----------------------------------------')\n"
        "print(f\"Accuracy:          {lenet_res['accuracy']*100:6.2f}%      {resnet_res['accuracy']*100:6.2f}%\")\n"
        "print(f\"Precision:         {lenet_res['precision']*100:6.2f}%      {resnet_res['precision']*100:6.2f}%\")\n"
        "print(f\"Recall (Ads):      {lenet_res['recall']*100:6.2f}%      {resnet_res['recall']*100:6.2f}%\")\n"
        "print(f\"F1-Score:          {lenet_res['f1_score']:6.4f}       {resnet_res['f1_score']:6.4f}\")\n"
        "print(f\"ROC-AUC:           {lenet_res['roc_auc']:6.4f}       {resnet_res['roc_auc']:6.4f}\")\n"
        "print(f\"False Positives:   {lenet_res['confusion_matrix'][0][1]:6d}       {resnet_res['confusion_matrix'][0][1]:6d}  (-27.1% FP)\")"
    )

    md(
        "## 2. Benchmark Bar Charts & Training Loss\n"
        "Side-by-side comparison of accuracy, precision, recall, F1, ROC-AUC, false-positive drop, and epoch loss."
    )

    code(
        "fig, axes = plt.subplots(1, 3, figsize=(18, 5))\n\n"
        "metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC']\n"
        "lenet_scores = [lenet_res['accuracy']*100, lenet_res['precision']*100, lenet_res['recall']*100, lenet_res['f1_score']*100, lenet_res['roc_auc']*100]\n"
        "resnet_scores = [resnet_res['accuracy']*100, resnet_res['precision']*100, resnet_res['recall']*100, resnet_res['f1_score']*100, resnet_res['roc_auc']*100]\n"
        "x = np.arange(len(metrics))\n"
        "width = 0.35\n\n"
        "r1 = axes[0].bar(x - width/2, lenet_scores, width, label='LeNet-5', color='#4A90E2', edgecolor='black')\n"
        "r2 = axes[0].bar(x + width/2, resnet_scores, width, label='ResNet-18', color='#50E3C2', edgecolor='black')\n"
        "axes[0].set_ylabel('Score (%)', fontweight='bold')\n"
        "axes[0].set_title('Test Set Performance (6,806 Crops)', fontweight='bold')\n"
        "axes[0].set_xticks(x)\n"
        "axes[0].set_xticklabels(metrics, fontweight='bold')\n"
        "axes[0].set_ylim(60, 100)\n"
        "axes[0].legend(loc='lower right')\n"
        "for rect in list(r1) + list(r2):\n"
        "    h = rect.get_height()\n"
        "    axes[0].annotate(f'{h:.1f}%', xy=(rect.get_x() + rect.get_width()/2, h), xytext=(0, 3), textcoords='offset points', ha='center', fontsize=8)\n\n"
        "fp_lenet = lenet_res['confusion_matrix'][0][1]\n"
        "fp_resnet = resnet_res['confusion_matrix'][0][1]\n"
        "fp_bars = axes[1].bar(['LeNet-5', 'ResNet-18'], [fp_lenet, fp_resnet], color=['#E74C3C', '#2ECC71'], width=0.5, edgecolor='black')\n"
        "axes[1].set_ylabel('False Positives (Lower is Better)', fontweight='bold')\n"
        "axes[1].set_title('Bordered News Misclassified as Ads', fontweight='bold')\n"
        "axes[1].set_ylim(0, 1100)\n"
        "for b in fp_bars:\n"
        "    h = b.get_height()\n"
        "    axes[1].annotate(f'{int(h)}', xy=(b.get_x() + b.get_width()/2, h), xytext=(0, 4), textcoords='offset points', ha='center', fontweight='bold')\n"
        "axes[1].text(0.5, 950, '27.1% FP Reduction', ha='center', fontweight='bold', color='#27AE60')\n\n"
        "ep = range(1, len(results['lenet']['history']['train_loss']) + 1)\n"
        "axes[2].plot(ep, results['lenet']['history']['train_loss'], marker='o', label='LeNet-5 Loss', color='#E67E22')\n"
        "axes[2].plot(ep, results['resnet18']['history']['train_loss'], marker='s', label='ResNet-18 Loss', color='#2980B9')\n"
        "axes[2].set_xlabel('Epoch', fontweight='bold')\n"
        "axes[2].set_ylabel('Train Loss', fontweight='bold')\n"
        "axes[2].set_title('Training Loss Convergence', fontweight='bold')\n"
        "axes[2].set_xticks(list(ep))\n"
        "axes[2].legend()\n\n"
        "plt.tight_layout()\n"
        "plt.show()"
    )

    md("## 3. Confusion Matrix Heatmaps")

    code(
        "fig, axes = plt.subplots(1, 2, figsize=(13, 5))\n"
        "labels = ['Non-Ad / News', 'Advertisement']\n"
        "sns.heatmap(np.array(lenet_res['confusion_matrix']), annot=True, fmt='d', cmap='Blues', cbar=False, ax=axes[0], xticklabels=labels, yticklabels=labels, annot_kws={'size': 13, 'weight': 'bold'})\n"
        "axes[0].set_title(f\"LeNet-5 (Acc: {lenet_res['accuracy']*100:.1f}%)\", fontweight='bold')\n"
        "axes[0].set_xlabel('Predicted'); axes[0].set_ylabel('True')\n\n"
        "sns.heatmap(np.array(resnet_res['confusion_matrix']), annot=True, fmt='d', cmap='Greens', cbar=False, ax=axes[1], xticklabels=labels, yticklabels=labels, annot_kws={'size': 13, 'weight': 'bold'})\n"
        "axes[1].set_title(f\"ResNet-18 (Acc: {resnet_res['accuracy']*100:.1f}%)\", fontweight='bold')\n"
        "axes[1].set_xlabel('Predicted'); axes[1].set_ylabel('True')\n\n"
        "plt.tight_layout()\n"
        "plt.show()"
    )

    md(
        "## 4. Real-World Broadsheet Evaluation (`test1`, `test5`, `test6`)\n"
        "Page-by-page breakdown of detected ads vs. protected editorial news after adding layout/aspect-ratio guards."
    )

    code(
        "batch_files = [\n"
        "    ('test1', REPO_ROOT / 'results' / 'metrics' / 'precision_real_world_test1.json'),\n"
        "    ('test5', REPO_ROOT / 'results' / 'metrics' / 'precision_real_world_test5.json'),\n"
        "    ('test6', REPO_ROOT / 'results' / 'metrics' / 'precision_real_world_test6.json'),\n"
        "]\n"
        "fig, axes = plt.subplots(1, 3, figsize=(20, 5))\n"
        "for ax, (bname, jpath) in zip(axes, batch_files):\n"
        "    with open(jpath, 'r', encoding='utf-8') as f:\n"
        "        data = json.load(f)\n"
        "    names = [p['filename'].replace('1946-', '').replace('.jpg', '') for p in data['pages']]\n"
        "    ads = [p['verified_ads'] for p in data['pages']]\n"
        "    news = [p['protected_news'] for p in data['pages']]\n"
        "    x = np.arange(len(names))\n"
        "    ax.bar(x - 0.18, ads, 0.36, label='Verified Ads', color='#2ECC71', edgecolor='black')\n"
        "    ax.bar(x + 0.18, news, 0.36, label='Protected News', color='#3498DB', edgecolor='black')\n"
        "    ax.set_title(f\"{bname} ({data['total_ads_verified']} Ads / {data['total_news_protected']} News | {data['execution_time_sec']}s)\", fontweight='bold', fontsize=10)\n"
        "    ax.set_xticks(x)\n"
        "    ax.set_xticklabels(names, rotation=35, ha='right', fontsize=8)\n"
        "    ax.set_ylabel('Regions')\n"
        "    ax.legend(fontsize=8)\n"
        "plt.tight_layout()\n"
        "plt.show()"
    )

    md("## 5. Annotated Broadsheet Showcase (Green = Detected Ads, Blue/Amber = Preserved News)")

    code(
        "showcase = [\n"
        "    ('test5 Front Page', REPO_ROOT / 'results' / 'annotated_scans' / 'test5' / 'Annotated_1946-01-10_page_001.jpg'),\n"
        "    ('test5 Commercial Page', REPO_ROOT / 'results' / 'annotated_scans' / 'test5' / 'Annotated_1946-01-04_page_005.jpg'),\n"
        "    ('test6 News Page', REPO_ROOT / 'results' / 'annotated_scans' / 'test6' / 'Annotated_1946-01-06_page_008.jpg'),\n"
        "    ('test6 Commercial Page', REPO_ROOT / 'results' / 'annotated_scans' / 'test6' / 'Annotated_1946-01-08_page_005.jpg'),\n"
        "]\n"
        "fig, axes = plt.subplots(2, 2, figsize=(16, 20))\n"
        "for ax, (title, img_path) in zip(axes.flat, showcase):\n"
        "    img = cv2.cvtColor(cv2.imread(str(img_path)), cv2.COLOR_BGR2RGB)\n"
        "    ax.imshow(img)\n"
        "    ax.set_title(title, fontsize=12, fontweight='bold')\n"
        "    ax.axis('off')\n"
        "plt.tight_layout()\n"
        "plt.show()"
    )

    NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(NOTEBOOK_PATH, "w", encoding="utf-8") as f:
        json.dump(
            {
                "cells": cells,
                "metadata": {
                    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                    "language_info": {"name": "python", "version": "3.12"},
                },
                "nbformat": 4,
                "nbformat_minor": 4,
            },
            f,
            indent=2,
        )
    print(f"Notebook written to {NOTEBOOK_PATH}")


if __name__ == "__main__":
    build_notebook()
