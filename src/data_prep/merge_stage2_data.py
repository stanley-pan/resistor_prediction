"""
build stage 2 image classification dataset from all available sources

each sample = 224×224 crop of a resistor body, labeled by canonical e24 ohm value
output layout: data/stage2/{train,valid,test}/{ohms_str}/filename.jpg
"""

import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from preprocess import normalize_lighting, crop_resistor_body
from resistor_parser import color_sequence_to_ohms_best, is_e_series_value
from src.data_prep.label_normalizer import (
    normalize_dataset_labels,
    snap_to_e24,
    build_class_map,
    parse_label_to_ohms,
)

IMG_SIZE = 224
CROP_MARGIN = 0.15      # matches preprocess.crop_resistor_body default

SPLITS = ('train', 'valid', 'test')
YOLO_BAND_CLASSES = ['black', 'blue', 'brown', 'gold', 'gray', 'green',
                     'orange', 'red', 'violet', 'white', 'yellow']


def _crop_and_save(
    src_img: np.ndarray,
    bbox_xyxy: list[float] | None,
    ohms: float,
    dest_path: Path,
) -> bool:
    """
    crop bbox region (or full image if bbox is none) → normalize → resize → save

    returns True on success
    """
    h, w = src_img.shape[:2]

    if bbox_xyxy is not None:
        x1, y1, x2, y2 = [int(v) for v in bbox_xyxy]
        pad_x = max(1, int((x2 - x1) * CROP_MARGIN))
        pad_y = max(1, int((y2 - y1) * CROP_MARGIN))
        x1 = max(0, x1 - pad_x)
        y1 = max(0, y1 - pad_y)
        x2 = min(w, x2 + pad_x)
        y2 = min(h, y2 + pad_y)
        crop = src_img[y1:y2, x1:x2]
        if crop.size == 0:
            return False
    else:
        # whole image treated as resistor body; apply heuristic crop
        crop = crop_resistor_body(src_img)

    crop = normalize_lighting(crop)
    crop = cv2.resize(crop, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    return cv2.imwrite(str(dest_path), crop)


def _ohms_to_dir_name(ohms: float) -> str:
    """canonical float → filesystem-safe folder name, e.g. 4700.0 → '4700'"""
    if ohms == int(ohms):
        return str(int(ohms))
    return str(ohms)


def _read_yolo_annotations(label_path: Path, img_w: int, img_h: int) -> list[dict]:
    """read yolo format label file → list of {class_id, x1, y1, x2, y2}"""
    annotations = []
    if not label_path.exists():
        return annotations
    for line in label_path.read_text().splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cls_id = int(parts[0])
        cx, cy, bw, bh = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
        x1 = (cx - bw / 2) * img_w
        y1 = (cy - bh / 2) * img_h
        x2 = (cx + bw / 2) * img_w
        y2 = (cy + bh / 2) * img_h
        annotations.append({'class_id': cls_id, 'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2})
    return annotations


def process_value_labeled_dataset(
    dataset_dir: Path,
    split: str,
    out_base: Path,
    slug: str,
) -> tuple[int, int]:
    """
    process a dataset where class names are resistance values (e.g. "4.7k ohms")

    returns (saved, skipped)
    """
    yaml_path = dataset_dir / 'data.yaml'
    if not yaml_path.exists():
        print(f"  [SKIP] {slug}: no data.yaml at {yaml_path}")
        return 0, 0

    class_to_ohms = normalize_dataset_labels(yaml_path)
    if not class_to_ohms:
        print(f"  [SKIP] {slug}: no parseable classes in data.yaml")
        return 0, 0

    img_dir = dataset_dir / split / 'images'
    lbl_dir = dataset_dir / split / 'labels'
    if not img_dir.exists():
        # some datasets use 'valid' for 'val'
        for alt in ('val', 'valid', 'test', 'train'):
            if alt != split:
                alt_dir = dataset_dir / alt / 'images'
                if alt_dir.exists():
                    img_dir = alt_dir
                    lbl_dir = dataset_dir / alt / 'labels'
                    break
        if not img_dir.exists():
            return 0, 0

    saved = skipped = 0
    for img_path in sorted(img_dir.glob('*.jpg')) + sorted(img_dir.glob('*.png')):
        img = cv2.imread(str(img_path))
        if img is None:
            skipped += 1
            continue
        h, w = img.shape[:2]

        lbl_path = lbl_dir / img_path.with_suffix('.txt').name
        annotations = _read_yolo_annotations(lbl_path, w, h)

        if not annotations:
            skipped += 1
            continue

        for ann in annotations:
            cid = ann['class_id']
            if cid not in class_to_ohms:
                skipped += 1
                continue
            ohms = class_to_ohms[cid]
            ohms_str = _ohms_to_dir_name(ohms)
            dest = out_base / split / ohms_str / f"{slug}_{img_path.stem}_a{cid}.jpg"
            bbox = [ann['x1'], ann['y1'], ann['x2'], ann['y2']]
            if _crop_and_save(img, bbox, ohms, dest):
                saved += 1
            else:
                skipped += 1

    return saved, skipped


def process_band_labeled_dataset(
    dataset_dir: Path,
    split: str,
    out_base: Path,
    slug: str,
) -> tuple[int, int]:
    """
    process datasets with per-band color annotations (roboflow band-detection format)

    decodes color sequence via color_sequence_to_ohms_best(); treats whole crop
    (after crop_resistor_body) as one classification sample
    """
    yaml_path = dataset_dir / 'data.yaml'
    if not yaml_path.exists():
        return 0, 0

    try:
        import yaml as _yaml
        with open(yaml_path) as f:
            cfg = _yaml.safe_load(f)
        class_names = [n.lower().strip() for n in cfg.get('names', [])]
    except Exception:
        return 0, 0

    img_dir = dataset_dir / split / 'images'
    lbl_dir = dataset_dir / split / 'labels'
    if not img_dir.exists():
        return 0, 0

    saved = skipped = 0
    for img_path in sorted(img_dir.glob('*.jpg')) + sorted(img_dir.glob('*.png')):
        img = cv2.imread(str(img_path))
        if img is None:
            skipped += 1
            continue
        h, w = img.shape[:2]

        lbl_path = lbl_dir / img_path.with_suffix('.txt').name
        annotations = _read_yolo_annotations(lbl_path, w, h)
        if not annotations:
            skipped += 1
            continue

        # sort by x-center to get band sequence left→right
        annotations_sorted = sorted(annotations, key=lambda a: (a['x1'] + a['x2']) / 2)
        colors = []
        for ann in annotations_sorted:
            cid = ann['class_id']
            if 0 <= cid < len(class_names):
                colors.append(class_names[cid])

        if len(colors) < 3:
            skipped += 1
            continue

        ohms, _ = color_sequence_to_ohms_best(colors)
        if ohms is None or not is_e_series_value(ohms):
            skipped += 1
            continue

        snapped = snap_to_e24(ohms)
        ohms_str = _ohms_to_dir_name(snapped)
        dest = out_base / split / ohms_str / f"{slug}_{img_path.stem}.jpg"
        if _crop_and_save(img, None, snapped, dest):
            saved += 1
        else:
            skipped += 1

    return saved, skipped


def compute_class_distribution(out_base: Path) -> dict[str, dict[str, int]]:
    """scan output directory → {split: {ohms_str: count}}"""
    dist: dict[str, dict[str, int]] = {}
    for split in SPLITS:
        split_dist: dict[str, int] = {}
        split_dir = out_base / split
        if not split_dir.exists():
            continue
        for class_dir in sorted(split_dir.iterdir()):
            if class_dir.is_dir():
                count = len(list(class_dir.glob('*.jpg')))
                if count > 0:
                    split_dist[class_dir.name] = count
        dist[split] = split_dist
    return dist


def merge_stage2_data() -> None:
    """
    merge all stage 2 sources into data/stage2/ classification layout

    sources:
      1. resistor-color-coding (primary — value-labeled, 6994 images)
      2. ponsi/resistor-recognition (band-labeled)
      3. resister/resistor-color-detection (band-labeled)
      4. Resistor-Color-Band-Detection-1 (band-labeled)
    """
    out_base = _ROOT / 'data' / 'stage2'
    out_base.mkdir(parents=True, exist_ok=True)

    raw_dir = _ROOT / 'data' / 'raw'

    # --- value-labeled datasets (class names = resistance strings) ---
    value_datasets = [
        (_ROOT / 'Resistor-Color-Coding-5', 'colorcoding'),
    ]

    # --- band-labeled datasets already present in repo ---
    band_datasets = [
        (_ROOT / 'Resistor-recognition-1',            'ponsi'),
        (_ROOT / 'resistor-color-detection-1',        'resdet'),
        (_ROOT / 'Resistor-Color-Band-Detection-1',   'ritdubai'),
    ]

    all_ohms: list[float] = []
    total_saved = total_skipped = 0

    print("=== Stage 2 — value-labeled datasets ===")
    for ds_dir, slug in value_datasets:
        if not ds_dir.exists():
            print(f"  [MISS] {slug}: {ds_dir} not found — skipping")
            continue
        for split in SPLITS:
            s, sk = process_value_labeled_dataset(ds_dir, split, out_base, slug)
            print(f"  {slug}/{split}: saved={s}, skipped={sk}")
            total_saved += s
            total_skipped += sk

    print("\n=== Stage 2 — band-labeled datasets ===")
    for ds_dir, slug in band_datasets:
        if not ds_dir.exists():
            print(f"  [MISS] {slug}: {ds_dir} not found — skipping")
            continue
        for split in ('train', 'valid', 'test'):
            s, sk = process_band_labeled_dataset(ds_dir, split, out_base, slug)
            print(f"  {slug}/{split}: saved={s}, skipped={sk}")
            total_saved += s
            total_skipped += sk

    # --- collect all ohm values from output and build class map ---
    for split in SPLITS:
        split_dir = out_base / split
        if not split_dir.exists():
            continue
        for class_dir in split_dir.iterdir():
            if class_dir.is_dir():
                ohms_raw = parse_label_to_ohms(class_dir.name)
                if ohms_raw is not None:
                    all_ohms.append(snap_to_e24(ohms_raw))

    class_map = build_class_map(all_ohms)

    # --- class distribution ---
    dist = compute_class_distribution(out_base)
    dist_path = out_base / 'class_distribution.json'
    with open(dist_path, 'w') as f:
        json.dump(dist, f, indent=2)
    print(f"\nclass distribution saved → {dist_path}")

    # --- summary ---
    for split, counts in dist.items():
        if not counts:
            continue
        total = sum(counts.values())
        top5 = sorted(counts.items(), key=lambda x: -x[1])[:5]
        bot5 = sorted(counts.items(), key=lambda x: x[1])[:5]
        print(f"\n{split}: {total} samples, {len(counts)} classes")
        print(f"  top-5: {top5}")
        print(f"  bot-5: {bot5}")

    print(f"\ntotal saved={total_saved}, total skipped={total_skipped}")
    print(f"unique classes: {len(class_map)}")


if __name__ == '__main__':
    merge_stage2_data()
