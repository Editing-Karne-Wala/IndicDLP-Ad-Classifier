"""
Training and benchmark script for ModifiedLeNet5 vs. ResNet-18 on Hardened_Ad_Dataset.
Tunes checkpoint selection on val/ (best F1) and evaluates once on held-out test/.
"""

import argparse
import json
import sys
import time
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support, roc_auc_score

SRC_DIR = Path(__file__).resolve().parent
REPO_ROOT = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from ad_dataset import HistoricalAdDataset
from models_benchmark import ModifiedLeNet5, build_resnet18


def evaluate(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0.0
    all_preds, all_targets, all_probs = [], [], []
    use_cuda = str(device).startswith("cuda")

    with torch.no_grad():
        for inputs, targets in dataloader:
            inputs, targets = inputs.to(device), targets.to(device)
            with torch.amp.autocast("cuda", enabled=use_cuda):
                outputs = model(inputs)
                loss = criterion(outputs, targets)

            total_loss += loss.item() * inputs.size(0)
            probs = torch.softmax(outputs, dim=1)[:, 1]
            preds = torch.argmax(outputs, dim=1)

            all_probs.extend(probs.cpu().tolist())
            all_preds.extend(preds.cpu().tolist())
            all_targets.extend(targets.cpu().tolist())

    avg_loss = total_loss / len(dataloader.dataset)
    acc = accuracy_score(all_targets, all_preds)
    precision, recall, f1, _ = precision_recall_fscore_support(all_targets, all_preds, average="binary", zero_division=0)
    try:
        auc = roc_auc_score(all_targets, all_probs)
    except Exception:
        auc = 0.0
    cm = confusion_matrix(all_targets, all_preds).tolist()

    return {
        "loss": avg_loss,
        "accuracy": acc,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "roc_auc": auc,
        "confusion_matrix": cm,
    }


def train_one_model(model_name: str, data_dir: Path, ckpt_dir: Path, epochs: int = 4, batch_size: int = 64, lr: float = 1.5e-4):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    use_cuda = device.type == "cuda"
    print(f"\nTraining {model_name.upper()} on {device} (batch_size={batch_size}, epochs={epochs})", flush=True)

    train_ds = HistoricalAdDataset(root_dir=data_dir, split="train")
    val_ds = HistoricalAdDataset(root_dir=data_dir, split="val")
    test_ds = HistoricalAdDataset(root_dir=data_dir, split="test")

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=use_cuda)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=use_cuda)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=use_cuda)

    # Weight the loss inversely to class frequency so class balance stays even.
    num_ads = sum(1 for _, t in train_ds.samples if t == 1)
    num_non_ads = len(train_ds) - num_ads
    weights = torch.tensor([1.0, float(num_non_ads) / float(max(1, num_ads))], dtype=torch.float).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)

    if model_name.lower() == "lenet":
        model = ModifiedLeNet5(num_classes=2).to(device)
    else:
        model = build_resnet18(num_classes=2, pretrained=True).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = ckpt_dir / f"hardened_best_{model_name.lower()}.pt"
    best_val_f1 = 0.0
    history = {"train_loss": [], "val_loss": [], "val_acc": [], "val_f1": []}

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        train_loss = 0.0

        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()

            with torch.amp.autocast("cuda", enabled=use_cuda):
                outputs = model(inputs)
                loss = criterion(outputs, targets)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            train_loss += loss.item() * inputs.size(0)

        scheduler.step()
        train_avg_loss = train_loss / len(train_ds)
        val_metrics = evaluate(model, val_loader, criterion, device)
        elapsed = time.time() - t0

        history["train_loss"].append(train_avg_loss)
        history["val_loss"].append(val_metrics["loss"])
        history["val_acc"].append(val_metrics["accuracy"])
        history["val_f1"].append(val_metrics["f1_score"])

        print(
            f"Epoch [{epoch:02d}/{epochs:02d}] ({elapsed:.1f}s) | "
            f"Train Loss: {train_avg_loss:.4f} | Val Loss: {val_metrics['loss']:.4f} | "
            f"Val Acc: {val_metrics['accuracy']*100:.2f}% | Val F1: {val_metrics['f1_score']:.4f} | "
            f"Val Rec: {val_metrics['recall']*100:.2f}%",
            flush=True,
        )

        if val_metrics["f1_score"] > best_val_f1:
            best_val_f1 = val_metrics["f1_score"]
            torch.save(model.state_dict(), checkpoint_path)
            print(f"  Saved best checkpoint -> {checkpoint_path.name} (Val F1: {best_val_f1:.4f})", flush=True)

    # Evaluate the best validation checkpoint once on the unseen test split.
    model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=True))
    test_metrics = evaluate(model, test_loader, criterion, device)
    print(
        f"Test [{model_name.upper()}]: Acc={test_metrics['accuracy']*100:.2f}% | "
        f"P={test_metrics['precision']*100:.2f}% | R={test_metrics['recall']*100:.2f}% | "
        f"F1={test_metrics['f1_score']:.4f} | AUC={test_metrics['roc_auc']:.4f} | CM={test_metrics['confusion_matrix']}",
        flush=True,
    )

    return {
        "model": model_name,
        "checkpoint": str(checkpoint_path),
        "history": history,
        "test_metrics": test_metrics,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark LeNet-5 and ResNet-18 on Hardened_Ad_Dataset.")
    parser.add_argument("--data-dir", type=str, default=r"C:\Users\shiny\Desktop\Hardened_Ad_Dataset")
    parser.add_argument("--checkpoints-dir", type=str, default=str(REPO_ROOT / "checkpoints"))
    parser.add_argument("--out-json", type=str, default=str(REPO_ROOT / "results" / "metrics" / "hardened_benchmark_results.json"))
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--eval-only", action="store_true", help="Skip training and evaluate saved checkpoints on --split.")
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"])
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    ckpt_dir = Path(args.checkpoints_dir)

    if args.eval_only:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        use_cuda = device.type == "cuda"
        ds = HistoricalAdDataset(root_dir=data_dir, split=args.split)
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=use_cuda)
        criterion = nn.CrossEntropyLoss()
        eval_results = {}
        for name, model in [
            ("lenet", ModifiedLeNet5(num_classes=2)),
            ("resnet18", build_resnet18(num_classes=2, pretrained=False)),
        ]:
            ckpt = ckpt_dir / f"hardened_best_{name}.pt"
            model = model.to(device)
            model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
            metrics = evaluate(model, loader, criterion, device)
            eval_results[name] = metrics
            print(
                f"Eval ({args.split}) [{name.upper()}]: Acc={metrics['accuracy']*100:.2f}% | "
                f"P={metrics['precision']*100:.2f}% | R={metrics['recall']*100:.2f}% | "
                f"F1={metrics['f1_score']:.4f} | AUC={metrics['roc_auc']:.4f} | CM={metrics['confusion_matrix']}",
                flush=True,
            )
    else:
        results = {
            "lenet": train_one_model("lenet", data_dir, ckpt_dir, epochs=args.epochs, batch_size=args.batch_size, lr=3e-4),
            "resnet18": train_one_model("resnet18", data_dir, ckpt_dir, epochs=args.epochs, batch_size=args.batch_size, lr=1.5e-4),
        }

        out_path = Path(args.out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(f"\nBenchmark results saved -> {out_path}", flush=True)
