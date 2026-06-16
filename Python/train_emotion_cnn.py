import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import torch
from sklearn.metrics import classification_report, confusion_matrix
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import DATASET_DIR, MODEL_DIR, REPORT_DIR, ensure_output_dirs
from data_utils import (
    EmotionImageDataset,
    choose_device,
    class_weights,
    load_dataset_splits,
    set_seed,
)
from model import build_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a CNN for facial-expression recognition.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DATASET_DIR / "fer2013_imagefolder",
        help="Image-folder dataset. Expected train/val/test/class_name/*.png or class_name/*.png.",
    )
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--image-size", type=int, default=48)
    parser.add_argument("--val-split", type=float, default=0.15)
    parser.add_argument("--test-split", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--model-name", default="emotion_cnn.pth")
    return parser.parse_args()


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer = None,
) -> Tuple[float, float]:
    is_train = optimizer is not None
    model.train(is_train)
    total_loss = 0.0
    total_correct = 0
    total_count = 0

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for images, targets in tqdm(loader, leave=False):
            images = images.to(device)
            targets = targets.to(device)

            if is_train:
                optimizer.zero_grad(set_to_none=True)

            logits = model(images)
            loss = criterion(logits, targets)

            if is_train:
                loss.backward()
                optimizer.step()

            batch_size = targets.size(0)
            total_loss += loss.item() * batch_size
            total_correct += (logits.argmax(dim=1) == targets).sum().item()
            total_count += batch_size

    return total_loss / max(total_count, 1), total_correct / max(total_count, 1)


def evaluate_predictions(model: nn.Module, loader: DataLoader, device: torch.device) -> Tuple[List[int], List[int]]:
    model.eval()
    y_true: List[int] = []
    y_pred: List[int] = []
    with torch.no_grad():
        for images, targets in loader:
            images = images.to(device)
            logits = model(images)
            y_true.extend(targets.numpy().tolist())
            y_pred.extend(logits.argmax(dim=1).cpu().numpy().tolist())
    return y_true, y_pred


def save_history_plot(history: Dict[str, List[float]], out_path: Path) -> None:
    epochs = range(1, len(history["train_loss"]) + 1)
    plt.figure(figsize=(9, 4))
    plt.subplot(1, 2, 1)
    plt.plot(epochs, history["train_loss"], label="train")
    plt.plot(epochs, history["val_loss"], label="val")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(epochs, history["train_acc"], label="train")
    plt.plot(epochs, history["val_acc"], label="val")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()


def main() -> None:
    args = parse_args()
    ensure_output_dirs()
    set_seed(args.seed)

    train_samples, val_samples, test_samples, class_names = load_dataset_splits(
        args.data_dir,
        val_split=args.val_split,
        test_split=args.test_split,
        seed=args.seed,
    )
    if not train_samples:
        raise ValueError(f"No training images found under {args.data_dir}")

    class_to_idx = {name: index for index, name in enumerate(class_names)}
    train_dataset = EmotionImageDataset(train_samples, class_to_idx, args.image_size, train=True)
    val_dataset = EmotionImageDataset(val_samples, class_to_idx, args.image_size, train=False)
    test_dataset = EmotionImageDataset(test_samples, class_to_idx, args.image_size, train=False)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )

    device = choose_device()
    model = build_model(num_classes=len(class_names)).to(device)
    weights = class_weights(train_samples, class_to_idx).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", patience=3, factor=0.5)

    best_val_acc = -1.0
    best_path = MODEL_DIR / args.model_name
    history: Dict[str, List[float]] = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

    print(f"Device: {device}")
    print(f"Classes: {class_names}")
    print(f"Train/val/test: {len(train_samples)}/{len(val_samples)}/{len(test_samples)}")
    print(f"Train class counts: {dict(Counter(label for _, label in train_samples))}")

    for epoch in range(1, args.epochs + 1):
        print(f"\nEpoch {epoch}/{args.epochs}")
        train_loss, train_acc = run_epoch(model, train_loader, criterion, device, optimizer)
        if val_loader:
            val_loss, val_acc = run_epoch(model, val_loader, criterion, device)
        else:
            val_loss, val_acc = train_loss, train_acc

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        scheduler.step(val_acc)

        print(f"train loss={train_loss:.4f} acc={train_acc:.4f}")
        print(f"val   loss={val_loss:.4f} acc={val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            checkpoint = {
                "model_state": model.state_dict(),
                "class_names": class_names,
                "image_size": args.image_size,
                "best_val_acc": best_val_acc,
                "epoch": epoch,
                "architecture": "EmotionCNN",
            }
            torch.save(checkpoint, best_path)
            print(f"Saved best model to {best_path}")

    save_history_plot(history, REPORT_DIR / "training_history.png")

    report = {
        "data_dir": str(args.data_dir),
        "class_names": class_names,
        "train_count": len(train_samples),
        "val_count": len(val_samples),
        "test_count": len(test_samples),
        "best_val_acc": best_val_acc,
        "history": history,
    }

    if test_loader and best_path.exists():
        checkpoint = torch.load(best_path, map_location=device)
        model.load_state_dict(checkpoint["model_state"])
        y_true, y_pred = evaluate_predictions(model, test_loader, device)
        report["test_classification_report"] = classification_report(
            y_true,
            y_pred,
            target_names=class_names,
            output_dict=True,
            zero_division=0,
        )
        report["test_confusion_matrix"] = confusion_matrix(y_true, y_pred).tolist()
        print("\nTest classification report:")
        print(classification_report(y_true, y_pred, target_names=class_names, zero_division=0))

    report_path = REPORT_DIR / "training_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nTraining report saved to {report_path}")
    print(f"Best model saved to {best_path}")


if __name__ == "__main__":
    main()
