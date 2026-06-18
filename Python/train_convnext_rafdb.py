import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import balanced_accuracy_score, classification_report, confusion_matrix, f1_score
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets, transforms
from tqdm import tqdm

from config import DATASET_DIR, DEFAULT_STRONG_MODEL_PATH, MODEL_INPUT_SIZE, REPORT_DIR, ensure_output_dirs
from data_utils import choose_device, set_seed
from model import build_image_model, freeze_backbone, unfreeze_all


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune ConvNeXt models on RAF-DB.")
    parser.add_argument("--data-dir", type=Path, default=DATASET_DIR / "rafdb")
    parser.add_argument("--architecture", choices=("convnext_tiny", "convnext_small"), default="convnext_small")
    parser.add_argument("--epochs-head", type=int, default=5, help="Epochs for classifier-head warmup.")
    parser.add_argument("--epochs-finetune", type=int, default=25, help="Epochs for full-model fine-tuning.")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr-head", type=float, default=1e-3)
    parser.add_argument("--lr-finetune", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--focal-gamma", type=float, default=0.0, help="Use focal loss when > 0.")
    parser.add_argument("--weighted-sampler", action="store_true", help="Sample classes uniformly during training.")
    parser.add_argument("--no-class-weights", action="store_true", help="Disable class weights in the loss.")
    parser.add_argument(
        "--class-weight-power",
        type=float,
        default=1.0,
        help="Class weight strength. 1.0=inverse frequency, 0.5=sqrt inverse frequency, 0.0=equal weights.",
    )
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument(
        "--augment-strength",
        choices=("standard", "light", "none"),
        default="standard",
        help="Training augmentation strength.",
    )
    parser.add_argument("--no-heavy-augment", action="store_true", help="Alias for --augment-strength light.")
    parser.add_argument("--image-size", type=int, default=MODEL_INPUT_SIZE)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--model-out", type=Path, default=DEFAULT_STRONG_MODEL_PATH)
    parser.add_argument("--report-prefix", type=str, default="convnext_small_val_acc")
    parser.add_argument(
        "--save-metric",
        choices=("val_acc", "val_macro_f1", "val_balanced_acc"),
        default="val_acc",
        help="Metric used to keep the best checkpoint.",
    )
    parser.add_argument("--mixup-alpha", type=float, default=0.0, help="Enable MixUp when > 0.")
    parser.add_argument("--cutmix-alpha", type=float, default=0.0, help="Enable CutMix when > 0.")
    parser.add_argument("--mix-prob", type=float, default=0.5, help="Probability of applying MixUp/CutMix per batch.")
    return parser.parse_args()


def build_transforms(image_size: int, augment_strength: str):
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    if augment_strength == "standard":
        train_steps = [
            transforms.Resize((image_size + 32, image_size + 32)),
            transforms.RandomResizedCrop(image_size, scale=(0.78, 1.0), ratio=(0.9, 1.1)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.ColorJitter(brightness=0.20, contrast=0.20, saturation=0.10),
            transforms.ToTensor(),
            normalize,
            transforms.RandomErasing(p=0.15, scale=(0.02, 0.08), ratio=(0.3, 3.3)),
        ]
    elif augment_strength == "light":
        train_steps = [
            transforms.Resize((image_size + 16, image_size + 16)),
            transforms.RandomResizedCrop(image_size, scale=(0.90, 1.0), ratio=(0.95, 1.05)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=5),
            transforms.ColorJitter(brightness=0.08, contrast=0.08, saturation=0.05),
            transforms.ToTensor(),
            normalize,
        ]
    elif augment_strength == "none":
        train_steps = [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            normalize,
        ]
    else:
        raise ValueError(f"Unsupported augment strength: {augment_strength}")

    train_transform = transforms.Compose(train_steps)
    eval_transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            normalize,
        ]
    )
    return train_transform, eval_transform


def class_weight_from_dataset(dataset: datasets.ImageFolder, power: float = 1.0) -> torch.Tensor:
    counts = Counter(target for _, target in dataset.samples)
    total = sum(counts.values())
    num_classes = len(dataset.classes)
    if power <= 0:
        return torch.ones(num_classes, dtype=torch.float32)
    weights = torch.tensor(
        [(total / max(num_classes * counts[i], 1)) ** power for i in range(num_classes)],
        dtype=torch.float32,
    )
    return weights / weights.mean()


def one_hot_targets(targets: torch.Tensor, num_classes: int, label_smoothing: float = 0.05) -> torch.Tensor:
    off_value = label_smoothing / num_classes
    on_value = 1.0 - label_smoothing + off_value
    result = torch.full((targets.size(0), num_classes), off_value, device=targets.device)
    result.scatter_(1, targets.unsqueeze(1), on_value)
    return result


def soft_cross_entropy(
    logits: torch.Tensor,
    soft_targets: torch.Tensor,
    class_weights: torch.Tensor = None,
) -> torch.Tensor:
    log_probs = F.log_softmax(logits, dim=1)
    loss = -soft_targets * log_probs
    if class_weights is not None:
        loss = loss * class_weights.unsqueeze(0)
    return loss.sum(dim=1).mean()


def rand_bbox(width: int, height: int, lam: float) -> Tuple[int, int, int, int]:
    cut_ratio = float(np.sqrt(1.0 - lam))
    cut_w = int(width * cut_ratio)
    cut_h = int(height * cut_ratio)
    cx = int(torch.randint(0, width, (1,)).item())
    cy = int(torch.randint(0, height, (1,)).item())
    x0 = max(cx - cut_w // 2, 0)
    y0 = max(cy - cut_h // 2, 0)
    x1 = min(cx + cut_w // 2, width)
    y1 = min(cy + cut_h // 2, height)
    return x0, y0, x1, y1


def mix_batch(
    images: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int,
    mixup_alpha: float,
    cutmix_alpha: float,
    mix_prob: float,
    label_smoothing: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    soft_targets = one_hot_targets(targets, num_classes, label_smoothing=label_smoothing)
    if torch.rand(1).item() >= mix_prob or (mixup_alpha <= 0 and cutmix_alpha <= 0):
        return images, soft_targets

    batch_size = images.size(0)
    indices = torch.randperm(batch_size, device=images.device)
    use_cutmix = cutmix_alpha > 0 and (mixup_alpha <= 0 or torch.rand(1).item() < 0.5)
    alpha = cutmix_alpha if use_cutmix else mixup_alpha
    beta = torch.distributions.Beta(alpha, alpha)
    lam = float(beta.sample().item())
    mixed_targets = lam * soft_targets + (1.0 - lam) * soft_targets[indices]

    if use_cutmix:
        _, _, height, width = images.shape
        x0, y0, x1, y1 = rand_bbox(width, height, lam)
        mixed_images = images.clone()
        mixed_images[:, :, y0:y1, x0:x1] = images[indices, :, y0:y1, x0:x1]
        box_area = max((x1 - x0) * (y1 - y0), 0)
        lam = 1.0 - box_area / float(width * height)
        mixed_targets = lam * soft_targets + (1.0 - lam) * soft_targets[indices]
        return mixed_images, mixed_targets

    mixed_images = lam * images + (1.0 - lam) * images[indices]
    return mixed_images, mixed_targets


def build_weighted_sampler(dataset: datasets.ImageFolder) -> WeightedRandomSampler:
    counts = Counter(target for _, target in dataset.samples)
    sample_weights = [1.0 / counts[target] for _, target in dataset.samples]
    return WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)


class FocalLoss(nn.Module):
    def __init__(
        self,
        alpha: torch.Tensor = None,
        gamma: float = 2.0,
        label_smoothing: float = 0.0,
    ) -> None:
        super().__init__()
        self.register_buffer("alpha", alpha if alpha is not None else None)
        self.gamma = gamma
        self.label_smoothing = label_smoothing

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = F.cross_entropy(
            logits,
            targets,
            weight=self.alpha,
            label_smoothing=self.label_smoothing,
            reduction="none",
        )
        log_probs = F.log_softmax(logits, dim=1)
        target_log_probs = log_probs.gather(1, targets.unsqueeze(1)).squeeze(1)
        pt = target_log_probs.exp().clamp(min=1e-6, max=1.0)
        return ((1.0 - pt) ** self.gamma * ce_loss).mean()


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer = None,
    class_weights: torch.Tensor = None,
    mixup_alpha: float = 0.0,
    cutmix_alpha: float = 0.0,
    mix_prob: float = 0.5,
    label_smoothing: float = 0.05,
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
            if is_train and (mixup_alpha > 0 or cutmix_alpha > 0):
                images, soft_targets = mix_batch(
                    images,
                    targets,
                    num_classes=model.classifier[2].out_features,
                    mixup_alpha=mixup_alpha,
                    cutmix_alpha=cutmix_alpha,
                    mix_prob=mix_prob,
                    label_smoothing=label_smoothing,
                )
                logits = model(images)
                loss = soft_cross_entropy(logits, soft_targets, class_weights)
            else:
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


def evaluate_predictions(model: nn.Module, loader: DataLoader, device: torch.device):
    model.eval()
    y_true: List[int] = []
    y_pred: List[int] = []
    with torch.no_grad():
        for images, targets in loader:
            logits = model(images.to(device))
            y_true.extend(targets.numpy().tolist())
            y_pred.extend(logits.argmax(dim=1).cpu().numpy().tolist())
    return y_true, y_pred


def classification_metrics(y_true: List[int], y_pred: List[int]) -> Dict[str, float]:
    return {
        "acc": sum(int(a == b) for a, b in zip(y_true, y_pred)) / max(len(y_true), 1),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "balanced_acc": balanced_accuracy_score(y_true, y_pred),
    }


def save_history_plot(history: Dict[str, List[float]], out_path: Path) -> None:
    if not history["train_loss"]:
        return

    epochs = range(1, len(history["train_loss"]) + 1)
    plt.figure(figsize=(13, 4))
    plt.subplot(1, 3, 1)
    plt.plot(epochs, history["train_loss"], label="train")
    plt.plot(epochs, history["val_loss"], label="val")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.subplot(1, 3, 2)
    plt.plot(epochs, history["train_acc"], label="train")
    plt.plot(epochs, history["val_acc"], label="val")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.subplot(1, 3, 3)
    if history.get("val_macro_f1"):
        plt.plot(epochs, history["val_macro_f1"], label="macro-F1")
    if history.get("val_balanced_acc"):
        plt.plot(epochs, history["val_balanced_acc"], label="balanced acc")
    plt.xlabel("Epoch")
    plt.ylabel("Validation metric")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()


def main() -> None:
    args = parse_args()
    ensure_output_dirs()
    set_seed(args.seed)
    if args.no_heavy_augment:
        args.augment_strength = "light"

    train_transform, eval_transform = build_transforms(args.image_size, args.augment_strength)
    train_dataset = datasets.ImageFolder(args.data_dir / "train", transform=train_transform)
    val_dataset = datasets.ImageFolder(args.data_dir / "val", transform=eval_transform)
    test_dataset = datasets.ImageFolder(args.data_dir / "test", transform=eval_transform)

    train_sampler = build_weighted_sampler(train_dataset) if args.weighted_sampler else None
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=train_sampler is None,
        sampler=train_sampler,
        num_workers=args.num_workers,
    )
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    device = choose_device()
    model = build_image_model(args.architecture, num_classes=len(train_dataset.classes), pretrained=True).to(device)
    class_weights = None if args.no_class_weights else class_weight_from_dataset(
        train_dataset,
        power=args.class_weight_power,
    ).to(device)
    if args.focal_gamma > 0:
        criterion = FocalLoss(alpha=class_weights, gamma=args.focal_gamma, label_smoothing=args.label_smoothing)
    else:
        criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=args.label_smoothing)

    best_score = -1.0
    history: Dict[str, List[float]] = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "val_macro_f1": [],
        "val_balanced_acc": [],
    }

    print(f"Device: {device}")
    print(f"Architecture: {args.architecture}")
    print(f"Classes: {train_dataset.classes}")
    print(f"Train/val/test: {len(train_dataset)}/{len(val_dataset)}/{len(test_dataset)}")
    print(f"Weighted sampler: {args.weighted_sampler}")
    print(f"Class weights: {not args.no_class_weights}")
    print(f"Class weight power: {args.class_weight_power}")
    print(f"Class weights tensor: {None if class_weights is None else [round(float(x), 4) for x in class_weights.cpu()]}")
    print(f"Loss: {'focal' if args.focal_gamma > 0 else 'cross_entropy'}")
    print(f"Label smoothing: {args.label_smoothing}")
    print(f"Augment strength: {args.augment_strength}")
    print(f"Save metric: {args.save_metric}")
    print(f"MixUp alpha: {args.mixup_alpha}, CutMix alpha: {args.cutmix_alpha}, mix prob: {args.mix_prob}")

    phases = [
        ("head", args.epochs_head, args.lr_head, True),
        ("finetune", args.epochs_finetune, args.lr_finetune, False),
    ]
    epoch_index = 0
    for phase_name, epochs, lr, freeze in phases:
        if epochs <= 0:
            continue
        freeze_backbone(model) if freeze else unfreeze_all(model)
        optimizer = torch.optim.AdamW(
            [parameter for parameter in model.parameters() if parameter.requires_grad],
            lr=lr,
            weight_decay=args.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

        for _ in range(epochs):
            epoch_index += 1
            print(f"\nPhase {phase_name} | Epoch {epoch_index}/{args.epochs_head + args.epochs_finetune}")
            train_loss, train_acc = run_epoch(
                model,
                train_loader,
                criterion,
                device,
                optimizer,
                class_weights=class_weights,
                mixup_alpha=args.mixup_alpha,
                cutmix_alpha=args.cutmix_alpha,
                mix_prob=args.mix_prob,
                label_smoothing=args.label_smoothing,
            )
            val_loss, val_acc = run_epoch(model, val_loader, criterion, device)
            val_true, val_pred = evaluate_predictions(model, val_loader, device)
            val_metrics = classification_metrics(val_true, val_pred)
            scheduler.step()

            history["train_loss"].append(train_loss)
            history["train_acc"].append(train_acc)
            history["val_loss"].append(val_loss)
            history["val_acc"].append(val_acc)
            history["val_macro_f1"].append(val_metrics["macro_f1"])
            history["val_balanced_acc"].append(val_metrics["balanced_acc"])
            print(f"train loss={train_loss:.4f} acc={train_acc:.4f}")
            print(f"val   loss={val_loss:.4f} acc={val_acc:.4f}")
            print(f"val   macro_f1={val_metrics['macro_f1']:.4f} balanced_acc={val_metrics['balanced_acc']:.4f}")

            selected_score = {
                "val_acc": val_acc,
                "val_macro_f1": val_metrics["macro_f1"],
                "val_balanced_acc": val_metrics["balanced_acc"],
            }[args.save_metric]
            if selected_score > best_score:
                best_score = selected_score
                args.model_out.parent.mkdir(parents=True, exist_ok=True)
                torch.save(
                    {
                        "model_state": model.state_dict(),
                        "class_names": train_dataset.classes,
                        "image_size": args.image_size,
                        "best_score": best_score,
                        "best_metric": args.save_metric,
                        "best_val_acc": val_acc,
                        "best_val_macro_f1": val_metrics["macro_f1"],
                        "best_val_balanced_acc": val_metrics["balanced_acc"],
                        "epoch": epoch_index,
                        "architecture": args.architecture,
                    },
                    args.model_out,
                )
                print(f"Saved best model to {args.model_out} ({args.save_metric}={best_score:.4f})")

    checkpoint = torch.load(args.model_out, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    y_true, y_pred = evaluate_predictions(model, test_loader, device)
    test_metrics = classification_metrics(y_true, y_pred)
    class_report = classification_report(
        y_true,
        y_pred,
        target_names=train_dataset.classes,
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(y_true, y_pred).tolist()

    history_path = REPORT_DIR / f"{args.report_prefix}_training_history.png"
    save_history_plot(history, history_path)
    report = {
        "architecture": args.architecture,
        "data_dir": str(args.data_dir),
        "class_names": train_dataset.classes,
        "train_count": len(train_dataset),
        "val_count": len(val_dataset),
        "test_count": len(test_dataset),
        "epochs_head": args.epochs_head,
        "epochs_finetune": args.epochs_finetune,
        "batch_size": args.batch_size,
        "lr_head": args.lr_head,
        "lr_finetune": args.lr_finetune,
        "weight_decay": args.weight_decay,
        "weighted_sampler": args.weighted_sampler,
        "class_weights": not args.no_class_weights,
        "class_weight_power": args.class_weight_power,
        "loss": "focal" if args.focal_gamma > 0 else "cross_entropy",
        "focal_gamma": args.focal_gamma,
        "label_smoothing": args.label_smoothing,
        "augment_strength": args.augment_strength,
        "mixup_alpha": args.mixup_alpha,
        "cutmix_alpha": args.cutmix_alpha,
        "mix_prob": args.mix_prob,
        "save_metric": args.save_metric,
        "best_score": best_score,
        "history": history,
        "test_metrics": test_metrics,
        "test_classification_report": class_report,
        "test_confusion_matrix": matrix,
    }
    report_path = REPORT_DIR / f"{args.report_prefix}_training_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\nTest classification report:")
    print(classification_report(y_true, y_pred, target_names=train_dataset.classes, zero_division=0))
    print(f"Test macro-F1: {test_metrics['macro_f1']:.4f}")
    print(f"Test balanced accuracy: {test_metrics['balanced_acc']:.4f}")
    print(f"Training report saved to {report_path}")
    print(f"Best model saved to {args.model_out}")


if __name__ == "__main__":
    main()
