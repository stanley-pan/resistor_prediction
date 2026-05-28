"""
ablation study — run after both stages are trained

experiments:
  1: stage1 model size (yolo11n vs yolo11s vs yolo11m), fixed 50-epoch budget
  2: stage2 preprocessing variant, fixed 30-epoch budget
  3: stage2 architecture variant (resnet18 vs efficientnet-b0 vs baseline knn)

outputs: ablation/ablation_results.csv + ablation/ablation_table.png
"""

import csv
import shutil
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

ABLATION_DIR = _ROOT / 'ablation'
ABLATION_DIR.mkdir(exist_ok=True)

DATA_YAML_S1 = _ROOT / 'data' / 'stage1' / 'data.yaml'
DATA_DIR_S2  = _ROOT / 'data' / 'stage2'


# ---------------------------------------------------------------------------
# experiment 1 — stage1 model size
# ---------------------------------------------------------------------------

def _run_yolo_fixed_epochs(model_name: str, epochs: int, run_name: str) -> float:
    """train yolo variant for fixed epochs; return val mAP50 at last epoch"""
    import os
    os.environ['YOLO_VERBOSE'] = 'False'
    from ultralytics import YOLO

    if not DATA_YAML_S1.exists():
        print(f"  [SKIP] {model_name}: stage1 data.yaml missing")
        return float('nan')

    m = YOLO(f'{model_name}.pt')
    results = m.train(
        data=str(DATA_YAML_S1.resolve()),
        epochs=epochs,
        imgsz=640,
        batch=16,
        name=run_name,
        patience=epochs,   # no early stopping for fair comparison
        hsv_h=0.2, hsv_s=0.3, hsv_v=0.4,
        degrees=15, translate=0.1, scale=0.3,
        flipud=0.5, fliplr=0.5, mosaic=1.0, mixup=0.1,
        verbose=False,
    )
    # extract final val mAP50
    val_metrics = m.val(data=str(DATA_YAML_S1.resolve()), verbose=False)
    return round(float(val_metrics.box.map50), 4)


def experiment1_model_size(rows: list[dict]) -> None:
    """compare yolo11n / yolo11s / yolo11m on stage1, 50-epoch budget"""
    print("\n=== Experiment 1: Stage 1 model size (50 epochs each) ===")
    variants = [
        ('yolo11n', '2.6M'),
        ('yolo11s', '9.4M'),
        ('yolo11m', '20.1M'),
    ]
    for model_name, params in variants:
        print(f"  training {model_name}...", flush=True)
        t0 = time.time()
        map50 = _run_yolo_fixed_epochs(model_name, epochs=50, run_name=f'ablation_{model_name}')
        elapsed = time.time() - t0
        rows.append({
            'Experiment': 'Stage 1 size',
            'Variant': model_name,
            'Metric': 'mAP50',
            'Value': map50,
            'Params': params,
            'elapsed_s': round(elapsed),
        })
        print(f"    {model_name}: mAP50={map50}  ({elapsed:.0f}s)")


# ---------------------------------------------------------------------------
# experiment 2 — stage2 preprocessing
# ---------------------------------------------------------------------------

def _build_preproc_dataset(preproc_fn, split: str, out_tag: str) -> Path:
    """build a preprocessed copy of data/stage2/{split} using preproc_fn on each image"""
    import cv2
    src_dir = DATA_DIR_S2 / split
    out_dir = ABLATION_DIR / f'stage2_{out_tag}' / split
    if out_dir.exists():
        return out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    for class_dir in src_dir.iterdir():
        if not class_dir.is_dir():
            continue
        (out_dir / class_dir.name).mkdir(exist_ok=True)
        for img_path in class_dir.glob('*.jpg'):
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            processed = preproc_fn(img)
            cv2.imwrite(str(out_dir / class_dir.name / img_path.name), processed)
    return out_dir


def _train_stage2_variant(train_dir: Path, val_dir: Path, tag: str, epochs: int) -> float:
    """train ResistorClassifier for fixed epochs; return val top-1"""
    import torch
    from torchvision import datasets, transforms
    from torch.utils.data import DataLoader, WeightedRandomSampler
    from collections import Counter
    from src.models.stage2_model import ResistorClassifier

    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    tf_train = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.65, 1.0)),
        transforms.RandomHorizontalFlip(), transforms.RandomRotation(180),
        transforms.ColorJitter(brightness=0.3, contrast=0.3),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    tf_val = transforms.Compose([
        transforms.Resize(256), transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    train_ds = datasets.ImageFolder(str(train_dir), transform=tf_train)
    val_ds   = datasets.ImageFolder(str(val_dir),   transform=tf_val)
    if len(train_ds.classes) == 0:
        return float('nan')

    num_classes = len(train_ds.classes)
    counts = Counter(train_ds.targets)
    weights = [1.0 / counts[t] for t in train_ds.targets]
    sampler = WeightedRandomSampler(weights, len(weights))
    train_ld = DataLoader(train_ds, batch_size=32, sampler=sampler, num_workers=4)
    val_ld   = DataLoader(val_ds,   batch_size=32, shuffle=False,  num_workers=4)

    model = ResistorClassifier(num_classes, dropout_p=0.3).to(device)
    opt   = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loss_fn = torch.nn.CrossEntropyLoss()

    for _ in range(epochs):
        model.train()
        for imgs, labels in train_ld:
            imgs, labels = imgs.to(device), labels.to(device)
            opt.zero_grad()
            loss_fn(model(imgs), labels).backward()
            opt.step()

    model.eval()
    correct = total = 0
    with torch.no_grad():
        for imgs, labels in val_ld:
            imgs, labels = imgs.to(device), labels.to(device)
            preds = model(imgs).argmax(1)
            correct += (preds == labels).sum().item()
            total   += labels.size(0)
    return round(correct / total, 4) if total > 0 else float('nan')


def experiment2_preprocessing(rows: list[dict]) -> None:
    """compare preprocessing variants on stage2, 30-epoch budget"""
    print("\n=== Experiment 2: Stage 2 preprocessing (30 epochs each) ===")
    import cv2

    def raw(img): return img

    def norm_lighting(img):
        from preprocess import normalize_lighting
        return normalize_lighting(img)

    def lab_only(img):
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        lab = cv2.merge([clahe.apply(l), a, b])
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    def norm_and_resize(img):
        from preprocess import normalize_lighting
        out = normalize_lighting(img)
        return cv2.resize(out, (224, 224))

    variants = [
        ('raw', raw, 'A: raw crop'),
        ('norm_lighting', norm_lighting, 'B: normalize_lighting'),
        ('lab_only', lab_only, 'C: LAB L-channel only'),
        ('norm_resize', norm_and_resize, 'D: normalize + resize (chosen)'),
    ]

    if not (DATA_DIR_S2 / 'train').exists():
        print("  [SKIP] stage2 data not found")
        return

    for tag, fn, label in variants:
        print(f"  building {tag} dataset...", flush=True)
        train_dir = _build_preproc_dataset(fn, 'train', tag)
        val_dir   = _build_preproc_dataset(fn, 'valid', tag)
        print(f"  training {tag}...", flush=True)
        t0 = time.time()
        acc = _train_stage2_variant(train_dir, val_dir, tag, epochs=30)
        elapsed = time.time() - t0
        rows.append({
            'Experiment': 'Stage 2 preprocess',
            'Variant': label,
            'Metric': 'top-1 acc',
            'Value': acc,
            'Params': '-',
            'elapsed_s': round(elapsed),
        })
        print(f"    {label}: top-1={acc}  ({elapsed:.0f}s)")


# ---------------------------------------------------------------------------
# experiment 3 — stage2 architecture
# ---------------------------------------------------------------------------

def _train_resnet18(epochs: int) -> tuple[float, float]:
    """train resnet18 (last residual block fine-tuned); return (top1_acc, ms_per_image)"""
    import torch
    import torch.nn as nn
    from torchvision import datasets, models, transforms
    from torch.utils.data import DataLoader, WeightedRandomSampler
    from collections import Counter

    train_dir = DATA_DIR_S2 / 'train'
    val_dir   = DATA_DIR_S2 / 'valid'
    if not train_dir.exists():
        return float('nan'), float('nan')

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    tf_train = transforms.Compose([
        transforms.RandomResizedCrop(224), transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    tf_val = transforms.Compose([
        transforms.Resize(256), transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    train_ds = datasets.ImageFolder(str(train_dir), transform=tf_train)
    val_ds   = datasets.ImageFolder(str(val_dir),   transform=tf_val)
    num_classes = len(train_ds.classes)

    counts = Counter(train_ds.targets)
    weights = [1.0 / counts[t] for t in train_ds.targets]
    sampler = WeightedRandomSampler(weights, len(weights))
    train_ld = DataLoader(train_ds, batch_size=32, sampler=sampler, num_workers=4)
    val_ld   = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=4)

    backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    # freeze everything except layer4 + fc
    for name, p in backbone.named_parameters():
        p.requires_grad = name.startswith('layer4') or name.startswith('fc')
    backbone.fc = nn.Linear(512, num_classes)
    backbone = backbone.to(device)

    opt = torch.optim.AdamW(filter(lambda p: p.requires_grad, backbone.parameters()), lr=1e-3)
    loss_fn = torch.nn.CrossEntropyLoss()

    for _ in range(epochs):
        backbone.train()
        for imgs, labels in train_ld:
            imgs, labels = imgs.to(device), labels.to(device)
            opt.zero_grad()
            loss_fn(backbone(imgs), labels).backward()
            opt.step()

    backbone.eval()
    correct = total = 0
    t_start = time.time()
    with torch.no_grad():
        for imgs, labels in val_ld:
            imgs, labels = imgs.to(device), labels.to(device)
            correct += (backbone(imgs).argmax(1) == labels).sum().item()
            total   += labels.size(0)
    infer_ms = (time.time() - t_start) * 1000 / max(total, 1)
    return round(correct / total, 4) if total > 0 else float('nan'), round(infer_ms, 2)


def _train_efficientnet_b0(epochs: int) -> tuple[float, float]:
    """train efficientnet-b0 (last 3 blocks fine-tuned); return (top1_acc, ms_per_image)"""
    import torch
    from torchvision import datasets, transforms
    from torch.utils.data import DataLoader, WeightedRandomSampler
    from collections import Counter
    from src.models.stage2_model import ResistorClassifier

    train_dir = DATA_DIR_S2 / 'train'
    val_dir   = DATA_DIR_S2 / 'valid'
    if not train_dir.exists():
        return float('nan'), float('nan')

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    tf_train = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.65, 1.0)),
        transforms.RandomHorizontalFlip(), transforms.RandomRotation(180),
        transforms.ColorJitter(brightness=0.5, contrast=0.4, saturation=0.5, hue=0.12),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    tf_val = transforms.Compose([
        transforms.Resize(256), transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    train_ds = datasets.ImageFolder(str(train_dir), transform=tf_train)
    val_ds   = datasets.ImageFolder(str(val_dir),   transform=tf_val)
    num_classes = len(train_ds.classes)

    counts = Counter(train_ds.targets)
    weights = [1.0 / counts[t] for t in train_ds.targets]
    sampler = WeightedRandomSampler(weights, len(weights))
    train_ld = DataLoader(train_ds, batch_size=32, sampler=sampler, num_workers=4)
    val_ld   = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=4)

    model = ResistorClassifier(num_classes, dropout_p=0.3).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loss_fn = torch.nn.CrossEntropyLoss()

    for _ in range(epochs):
        model.train()
        for imgs, labels in train_ld:
            imgs, labels = imgs.to(device), labels.to(device)
            opt.zero_grad()
            loss_fn(model(imgs), labels).backward()
            opt.step()

    model.eval()
    correct = total = 0
    t_start = time.time()
    with torch.no_grad():
        for imgs, labels in val_ld:
            imgs, labels = imgs.to(device), labels.to(device)
            correct += (model(imgs).argmax(1) == labels).sum().item()
            total   += labels.size(0)
    infer_ms = (time.time() - t_start) * 1000 / max(total, 1)
    return round(correct / total, 4) if total > 0 else float('nan'), round(infer_ms, 2)


def _run_knn_baseline() -> tuple[float, float]:
    """hsv histogram 8-bin per channel + k-nn (k=5); return (top1_acc, ms_per_image)"""
    import cv2
    from sklearn.neighbors import KNeighborsClassifier

    train_dir = DATA_DIR_S2 / 'train'
    val_dir   = DATA_DIR_S2 / 'valid'
    if not train_dir.exists():
        return float('nan'), float('nan')

    def extract_feat(img_path: Path) -> np.ndarray:
        img = cv2.imread(str(img_path))
        if img is None:
            return np.zeros(24)
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        feat = []
        for ch in range(3):
            hist = cv2.calcHist([hsv], [ch], None, [8], [0, 256])
            hist = hist.flatten() / (hist.sum() + 1e-6)
            feat.extend(hist)
        return np.array(feat)

    X_train, y_train, X_val, y_val = [], [], [], []
    classes = sorted(d.name for d in train_dir.iterdir() if d.is_dir())
    cls2id = {c: i for i, c in enumerate(classes)}

    for cls in classes:
        for img_path in (train_dir / cls).glob('*.jpg'):
            X_train.append(extract_feat(img_path))
            y_train.append(cls2id[cls])
        for img_path in (val_dir / cls).glob('*.jpg'):
            X_val.append(extract_feat(img_path))
            y_val.append(cls2id[cls])

    if not X_train or not X_val:
        return float('nan'), float('nan')

    knn = KNeighborsClassifier(n_neighbors=5)
    knn.fit(X_train, y_train)

    t0 = time.time()
    preds = knn.predict(X_val)
    infer_ms = (time.time() - t0) * 1000 / len(X_val)
    acc = float((preds == np.array(y_val)).mean())
    return round(acc, 4), round(infer_ms, 2)


def experiment3_architecture(rows: list[dict]) -> None:
    """compare resnet18 vs efficientnet-b0 vs knn baseline, 30-epoch budget"""
    print("\n=== Experiment 3: Stage 2 architecture (30 epochs each) ===")

    print("  training ResNet-18...", flush=True)
    t0 = time.time()
    acc_r18, ms_r18 = _train_resnet18(epochs=30)
    rows.append({
        'Experiment': 'Stage 2 arch',
        'Variant': 'A: ResNet-18',
        'Metric': 'top-1 acc',
        'Value': acc_r18,
        'Params': '11.2M',
        'elapsed_s': round(time.time() - t0),
    })
    rows.append({
        'Experiment': 'Stage 2 arch',
        'Variant': 'A: ResNet-18',
        'Metric': 'infer_ms',
        'Value': ms_r18,
        'Params': '11.2M',
        'elapsed_s': '-',
    })
    print(f"    ResNet-18: top-1={acc_r18}  {ms_r18}ms/img")

    print("  training EfficientNet-B0...", flush=True)
    t0 = time.time()
    acc_eff, ms_eff = _train_efficientnet_b0(epochs=30)
    rows.append({
        'Experiment': 'Stage 2 arch',
        'Variant': 'B: EfficientNet-B0 (chosen)',
        'Metric': 'top-1 acc',
        'Value': acc_eff,
        'Params': '5.3M',
        'elapsed_s': round(time.time() - t0),
    })
    rows.append({
        'Experiment': 'Stage 2 arch',
        'Variant': 'B: EfficientNet-B0 (chosen)',
        'Metric': 'infer_ms',
        'Value': ms_eff,
        'Params': '5.3M',
        'elapsed_s': '-',
    })
    print(f"    EfficientNet-B0: top-1={acc_eff}  {ms_eff}ms/img")

    print("  running HSV histogram k-NN baseline...", flush=True)
    t0 = time.time()
    acc_knn, ms_knn = _run_knn_baseline()
    rows.append({
        'Experiment': 'Stage 2 arch',
        'Variant': 'C: HSV hist + k-NN',
        'Metric': 'top-1 acc',
        'Value': acc_knn,
        'Params': 'none',
        'elapsed_s': round(time.time() - t0),
    })
    rows.append({
        'Experiment': 'Stage 2 arch',
        'Variant': 'C: HSV hist + k-NN',
        'Metric': 'infer_ms',
        'Value': ms_knn,
        'Params': 'none',
        'elapsed_s': '-',
    })
    print(f"    k-NN baseline: top-1={acc_knn}  {ms_knn}ms/img")


# ---------------------------------------------------------------------------
# output
# ---------------------------------------------------------------------------

def save_and_plot(rows: list[dict]) -> None:
    """write ablation_results.csv + ablation_table.png"""
    csv_path = ABLATION_DIR / 'ablation_results.csv'
    fieldnames = ['Experiment', 'Variant', 'Metric', 'Value', 'Params', 'elapsed_s']
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nablation CSV → {csv_path}")

    # table figure
    fig, ax = plt.subplots(figsize=(14, max(3, len(rows) * 0.4 + 1)))
    ax.axis('off')
    col_labels = fieldnames
    cell_text  = [[str(row.get(c, '')) for c in col_labels] for row in rows]
    tbl = ax.table(cellText=cell_text, colLabels=col_labels,
                   cellLoc='center', loc='center')
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    tbl.scale(1.2, 1.5)
    plt.tight_layout()
    img_path = ABLATION_DIR / 'ablation_table.png'
    plt.savefig(str(img_path), dpi=120, bbox_inches='tight')
    plt.close()
    print(f"ablation table → {img_path}")


def run_ablation() -> None:
    """run all three experiments and save results"""
    rows: list[dict] = []

    experiment1_model_size(rows)
    experiment2_preprocessing(rows)
    experiment3_architecture(rows)

    save_and_plot(rows)

    print("\n=== Ablation Summary ===")
    for row in rows:
        print(f"  {row['Experiment']:20s}  {row['Variant']:35s}  "
              f"{row['Metric']:10s}  {row['Value']}")


if __name__ == '__main__':
    run_ablation()
