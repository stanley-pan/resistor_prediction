"""
train ResistorClassifier on data/stage2/ image classification dataset

saves best checkpoint to models/stage2_best.pth
run this file directly: python src/models/stage2_train.py
"""

import json
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets, transforms

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.models.stage2_model import ResistorClassifier

# ---------------------------------------------------------------------------
# hyperparameters
# ---------------------------------------------------------------------------
IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 80
PATIENCE = 15
LR_HEAD = 1e-3
LR_BACKBONE = 1e-4
DROPOUT_P = 0.3
LABEL_SMOOTHING = 0.1
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

DATA_DIR   = _ROOT / 'data' / 'stage2'
MODELS_DIR = _ROOT / 'models'
MODELS_DIR.mkdir(exist_ok=True)

TRAIN_TRANSFORMS = transforms.Compose([
    transforms.RandomResizedCrop(IMG_SIZE, scale=(0.65, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(180),
    transforms.ColorJitter(brightness=0.5, contrast=0.4, saturation=0.5, hue=0.12),
    transforms.RandomAffine(degrees=0, shear=10),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

VAL_TRANSFORMS = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(IMG_SIZE),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def _make_weighted_sampler(dataset: datasets.ImageFolder) -> WeightedRandomSampler:
    """build WeightedRandomSampler to correct class imbalance"""
    class_counts = Counter(dataset.targets)
    total = len(dataset.targets)
    weights = [1.0 / class_counts[t] for t in dataset.targets]
    return WeightedRandomSampler(weights, num_samples=total, replacement=True)


def _class_weights_tensor(dataset: datasets.ImageFolder, device: str) -> torch.Tensor:
    """compute class weights = total / (num_classes * class_count)"""
    class_counts = Counter(dataset.targets)
    num_classes = len(dataset.classes)
    total = len(dataset.targets)
    weights = [
        total / (num_classes * max(class_counts.get(i, 1), 1))
        for i in range(num_classes)
    ]
    return torch.tensor(weights, dtype=torch.float32).to(device)


def _top_k_accuracy(outputs: torch.Tensor, targets: torch.Tensor, k: int) -> float:
    """fraction of samples where true class is in top-k predictions"""
    _, topk = outputs.topk(min(k, outputs.shape[1]), dim=1)
    correct = topk.eq(targets.view(-1, 1).expand_as(topk))
    return float(correct.any(dim=1).float().mean().item())


def train() -> None:
    """full training loop: load data → train → save best model + curves"""
    train_dir = DATA_DIR / 'train'
    val_dir   = DATA_DIR / 'valid'

    if not train_dir.exists():
        raise FileNotFoundError(
            f"training data not found at {train_dir}\n"
            "run: python src/data_prep/merge_stage2_data.py"
        )
    if not val_dir.exists():
        raise FileNotFoundError(
            f"val data not found at {val_dir}\n"
            "run: python src/data_prep/merge_stage2_data.py"
        )

    train_ds = datasets.ImageFolder(str(train_dir), transform=TRAIN_TRANSFORMS)
    val_ds   = datasets.ImageFolder(str(val_dir),   transform=VAL_TRANSFORMS)

    if len(train_ds.classes) == 0:
        raise ValueError("no classes found in training data — check merge_stage2_data.py output")

    num_classes = len(train_ds.classes)
    print(f"classes: {num_classes}  |  train: {len(train_ds)}  val: {len(val_ds)}")

    sampler = _make_weighted_sampler(train_ds)
    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE, sampler=sampler, num_workers=4, pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True,
    )

    model = ResistorClassifier(num_classes=num_classes, dropout_p=DROPOUT_P).to(DEVICE)

    class_w = _class_weights_tensor(train_ds, DEVICE)
    criterion = nn.CrossEntropyLoss(weight=class_w, label_smoothing=LABEL_SMOOTHING)

    optimizer = AdamW([
        {'params': model.features.parameters(), 'lr': LR_BACKBONE},
        {'params': list(model.fc1.parameters()) + list(model.fc2.parameters()), 'lr': LR_HEAD},
        {'params': list(model.drop1.parameters()) + list(model.drop2.parameters()), 'lr': LR_HEAD},
    ], weight_decay=1e-4)

    scheduler = CosineAnnealingLR(optimizer, T_max=EPOCHS)

    best_top1 = 0.0
    no_improve = 0
    train_losses, val_losses, top1_hist, top3_hist = [], [], [], []

    print(f"\n{'='*70}")
    print(f"  Stage 2 Training  |  {EPOCHS} epochs  |  {DEVICE}  |  {num_classes} classes")
    print(f"{'='*70}")
    print(f"  {'Epoch':>6}  {'train_loss':>10}  {'val_loss':>9}  {'top1':>6}  {'top3':>6}")
    print(f"  {'-'*60}")

    for epoch in range(1, EPOCHS + 1):
        # --- train ---
        model.train()
        running_loss = 0.0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(imgs), labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        train_loss = running_loss / len(train_loader)

        # --- validate ---
        model.eval()
        val_running = 0.0
        all_outputs, all_targets = [], []
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
                out = model(imgs)
                val_running += criterion(out, labels).item()
                all_outputs.append(out.cpu())
                all_targets.append(labels.cpu())
        val_loss = val_running / len(val_loader)
        all_outputs = torch.cat(all_outputs)
        all_targets = torch.cat(all_targets)
        top1 = _top_k_accuracy(all_outputs, all_targets, 1)
        top3 = _top_k_accuracy(all_outputs, all_targets, 3)

        scheduler.step()

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        top1_hist.append(top1)
        top3_hist.append(top3)

        print(f"  {epoch:6d}  {train_loss:10.4f}  {val_loss:9.4f}  {top1:6.3f}  {top3:6.3f}")

        if top1 > best_top1:
            best_top1 = top1
            no_improve = 0
            torch.save(model.state_dict(), MODELS_DIR / 'stage2_best.pth')
        else:
            no_improve += 1
            if no_improve >= PATIENCE:
                print(f"\n  early stop at epoch {epoch} (no improvement for {PATIENCE} epochs)")
                break

    print(f"  {'-'*60}")
    print(f"  best val top-1 = {best_top1:.3f}")
    print(f"{'='*70}\n")

    # save class map copy to models/
    class_map_src = _ROOT / 'data' / 'stage2' / 'class_map.json'
    if class_map_src.exists():
        shutil.copy(class_map_src, MODELS_DIR / 'stage2_class_map.json')
        print(f"class map saved → {MODELS_DIR / 'stage2_class_map.json'}")

    # --- training curves ---
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    epochs_x = range(1, len(train_losses) + 1)

    axes[0].plot(epochs_x, train_losses, label='train')
    axes[0].plot(epochs_x, val_losses, label='val')
    axes[0].set_xlabel('epoch')
    axes[0].set_ylabel('loss')
    axes[0].set_title('Loss')
    axes[0].legend()

    axes[1].plot(epochs_x, top1_hist, label='top-1')
    axes[1].plot(epochs_x, top3_hist, label='top-3')
    axes[1].set_xlabel('epoch')
    axes[1].set_ylabel('accuracy')
    axes[1].set_title('Validation Accuracy')
    axes[1].legend()

    plt.tight_layout()
    curves_path = MODELS_DIR / 'stage2_training_curves.png'
    plt.savefig(str(curves_path), dpi=120)
    plt.close()
    print(f"training curves → {curves_path}")


if __name__ == '__main__':
    train()
