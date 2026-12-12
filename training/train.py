import argparse
import json
import random
from pathlib import Path

import numpy as np
import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from training.dataset import (
    MVTecSegmentationDataset,
    collect_samples,
    get_transforms,
    split_samples,
)


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_model(device: torch.device) -> nn.Module:
    model = smp.Unet(
        encoder_name="resnet50",
        encoder_weights="imagenet",
        in_channels=3,
        classes=1,
    )
    return model.to(device)


def compute_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    bce = nn.BCEWithLogitsLoss()(logits, targets)
    dice = smp.losses.DiceLoss(mode="binary", from_logits=True)(logits, targets)
    return 0.5 * bce + 0.5 * dice


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0
    for images, masks in loader:
        images, masks = images.to(device), masks.to(device)
        optimizer.zero_grad()
        logits = model(images)
        loss = compute_loss(logits, masks)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * images.size(0)
    return total_loss / len(loader.dataset)


def validate_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    threshold: float = 0.5,
) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    tp = 0.0
    fp = 0.0
    fn = 0.0

    with torch.no_grad():
        for images, masks in loader:
            images, masks = images.to(device), masks.to(device)
            logits = model(images)
            loss = compute_loss(logits, masks)
            total_loss += loss.item() * images.size(0)

            preds = (torch.sigmoid(logits) > threshold).float()
            tp += (preds * masks).sum().item()
            fp += (preds * (1.0 - masks)).sum().item()
            fn += ((1.0 - preds) * masks).sum().item()

    eps = 1e-6
    dice = (2.0 * tp + eps) / (2.0 * tp + fp + fn + eps)
    iou = (tp + eps) / (tp + fp + fn + eps)
    recall = (tp + eps) / (tp + fn + eps)

    return {
        "loss": total_loss / len(loader.dataset),
        "dice": dice,
        "iou": iou,
        "recall": recall,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ResNet-50 U-Net for defect segmentation")
    parser.add_argument("--category", type=str, default="metal_nut")
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--img-size", type=int, default=256)
    args = parser.parse_args()

    seed_everything(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on device: {device} | Category: {args.category}")

    samples = collect_samples(Path("data") / args.category)
    train_samples, val_samples = split_samples(samples, val_ratio=0.2, seed=42)
    train_tf, val_tf = get_transforms(img_size=args.img_size)

    train_loader = DataLoader(
        MVTecSegmentationDataset(train_samples, train_tf),
        batch_size=args.batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        MVTecSegmentationDataset(val_samples, val_tf),
        batch_size=args.batch_size,
        shuffle=False,
    )

    model = build_model(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    Path("models").mkdir(exist_ok=True)
    Path("metrics").mkdir(exist_ok=True)

    best_dice = -1.0
    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, device)
        val_metrics = validate_one_epoch(model, val_loader, device)
        scheduler.step()

        print(
            f"Epoch {epoch}/{args.epochs} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_metrics['loss']:.4f} | "
            f"Dice: {val_metrics['dice']:.4f} | "
            f"IoU: {val_metrics['iou']:.4f}"
        )

        if val_metrics["dice"] > best_dice:
            best_dice = val_metrics["dice"]
            torch.save(model.state_dict(), "models/best_model.pth")
            summary = {
                "best_epoch": epoch,
                "category": args.category,
                "train_loss": round(train_loss, 4),
                "val_loss": round(val_metrics["loss"], 4),
                "val_dice": round(val_metrics["dice"], 4),
                "val_iou": round(val_metrics["iou"], 4),
                "val_recall": round(val_metrics["recall"], 4),
            }
            Path("metrics/train_metrics.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
