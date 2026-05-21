"""
pseudo-label kaggle resistor dataset using trained yolo model

preprocess (lighting norm + body crop) → yolo detection → e-series validation →
accept if ≥3 bands, max conf > 0.5, valid e-series decode (ltr or rtl) →
save w/ 3 augmented copies, labels remapped to original image coords

usage:
    python pseudo_label.py --model runs/detect/train/weights/best.pt \\
                           --kaggle-dir data/resistor-dataset \\
                           --output-dir data/pseudo-labeled \\
                           --conf 0.25
"""

import argparse
import os
import shutil
from pathlib import Path

import cv2
import numpy as np

from resistor_parser import (
    color_sequence_to_ohms,
    color_sequence_to_ohms_best,
    is_e_series_value,
    parse_folder_name,
)
from preprocess import normalize_lighting, crop_resistor_body, get_crop_coords

# Class list must match Resistor-Color-Band-Detection-1/data.yaml
CLASSES = ['black', 'blue', 'brown', 'gold', 'gray', 'green',
           'orange', 'red', 'violet', 'white', 'yellow']
COLOR_TO_ID = {c: i for i, c in enumerate(CLASSES)}


# ---------------------------------------------------------------------------
# Coordinate remapping
# ---------------------------------------------------------------------------

def remap_boxes_to_original(
    boxes_xywhn: list[list[float]],
    crop_x1: int, crop_y1: int,
    crop_w: int, crop_h: int,
    orig_w: int, orig_h: int,
) -> list[list[float]]:
    """
    remap yolo boxes from crop-relative normalized coords → original image normalized coords

    param:
        input:
            boxes_xywhn: list of [cx, cy, w, h] each in [0,1] relative to crop
            crop_x1, crop_y1: top-left of crop in original image (pixels)
            crop_w, crop_h: width/height of crop (pixels)
            orig_w, orig_h: width/height of original image (pixels)
        output:
            list: [cx, cy, w, h] each in [0,1] relative to original image
    """
    remapped = []
    for cx_n, cy_n, w_n, h_n in boxes_xywhn:
        # Convert to absolute pixel coords within the crop
        cx_abs = cx_n * crop_w
        cy_abs = cy_n * crop_h
        w_abs  = w_n  * crop_w
        h_abs  = h_n  * crop_h

        # Shift to original image coordinates
        cx_orig = cx_abs + crop_x1
        cy_orig = cy_abs + crop_y1

        # Normalize by original image dimensions
        cx_norm = cx_orig / orig_w
        cy_norm = cy_orig / orig_h
        w_norm  = w_abs   / orig_w
        h_norm  = h_abs   / orig_h

        remapped.append([cx_norm, cy_norm, w_norm, h_norm])
    return remapped


# ---------------------------------------------------------------------------
# Augmentation helpers
# ---------------------------------------------------------------------------

def _augment_image(img: np.ndarray, seed: int) -> np.ndarray:
    """
    apply deterministic augmentation: brightness ±20% or rotation ±5°

    seed=0 → brighter, seed=1 → darker, seed=2 → slight rotation

    param:
        input:
            img: bgr image as np.ndarray
            seed: 0, 1, or 2 selects augmentation type
        output:
            np.ndarray: augmented bgr image
    """
    rng = np.random.default_rng(seed)
    h, w = img.shape[:2]

    if seed == 0:
        factor = 1.0 + rng.uniform(0.10, 0.20)
        img = np.clip(img.astype(np.float32) * factor, 0, 255).astype(np.uint8)
    elif seed == 1:
        factor = 1.0 - rng.uniform(0.10, 0.20)
        img = np.clip(img.astype(np.float32) * factor, 0, 255).astype(np.uint8)
    else:
        angle = rng.uniform(-5, 5)
        M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        img = cv2.warpAffine(img, M, (w, h),
                             flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REFLECT_101)
    return img


# ---------------------------------------------------------------------------
# Core per-image function
# ---------------------------------------------------------------------------

def pseudo_label_image(
    model,
    image_path: Path,
    conf: float,
) -> tuple[bool, list[str], list[list[float]], str | None]:
    """
    run preprocessing + yolo detection on single image

    accepts if: ≥3 bands, max conf > 0.5, valid e-series decode (ltr or rtl)
    label lines remapped to original (uncropped) image coords

    param:
        input:
            model: loaded ultralytics yolo model
            image_path: path to image file
            conf: yolo confidence threshold
        output:
            tuple: (accepted, label_lines, detected_colors, orientation)
    """
    orig_img = cv2.imread(str(image_path))
    if orig_img is None:
        return False, [], [], None
    orig_h, orig_w = orig_img.shape[:2]

    # preprocess
    lit_img = normalize_lighting(orig_img)
    crop_x1, crop_y1, crop_x2, crop_y2 = get_crop_coords(lit_img)
    crop_w = crop_x2 - crop_x1
    crop_h = crop_y2 - crop_y1
    if crop_w <= 0 or crop_h <= 0:
        crop_x1, crop_y1 = 0, 0
        crop_x2, crop_y2 = orig_w, orig_h
        crop_w, crop_h = orig_w, orig_h
    crop_img = lit_img[crop_y1:crop_y2, crop_x1:crop_x2]

    results = model(crop_img, conf=conf, verbose=False)[0]
    boxes = results.boxes

    if boxes is None or len(boxes) == 0:
        return False, [], [], None

    # sort by x-center
    data = sorted(
        zip(boxes.cls.tolist(),
            boxes.xywhn.tolist(),
            boxes.conf.tolist()),
        key=lambda t: t[1][0],
    )

    detected_colors = [CLASSES[int(cls)] for cls, _, _ in data]
    confs           = [float(c) for _, _, c in data]
    xywhn_list      = [list(xywhn) for _, xywhn, _ in data]

    # quality gates
    if len(detected_colors) < 3:
        return False, [], detected_colors, None
    if max(confs) < 0.5:
        return False, [], detected_colors, None

    # e-series decode, both orientations
    ohms, orientation = color_sequence_to_ohms_best(detected_colors)
    if ohms is None or not is_e_series_value(ohms):
        return False, [], detected_colors, None

    # if rtl, reverse box order to match accepted colour order
    if orientation == 'rtl':
        xywhn_list = list(reversed(xywhn_list))
        detected_colors = list(reversed(detected_colors))
        data_sorted = list(reversed(data))
    else:
        data_sorted = data

    # remap boxes to original image space
    remapped = remap_boxes_to_original(
        xywhn_list,
        crop_x1, crop_y1, crop_w, crop_h, orig_w, orig_h,
    )

    label_lines = []
    for (cls, _, _), (cx, cy, w, h) in zip(data_sorted, remapped):
        label_lines.append(f"{int(cls)} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")

    return True, label_lines, detected_colors, orientation


# ---------------------------------------------------------------------------
# Dataset-level function
# ---------------------------------------------------------------------------

def pseudo_label_dataset(
    model_path: str,
    kaggle_dir: str,
    output_dir: str,
    conf: float = 0.25,
) -> dict:
    """
    process all kaggle folders + write accepted images & labels to output_dir

    saves 3 augmented copies (brightness ±20%, rotation ±5°) per accepted image
    output mirrors roboflow layout: output_dir/images/ + output_dir/labels/

    param:
        input:
            model_path: path to trained yolo weights (.pt)
            kaggle_dir: root of kaggle resistor dataset (folders by resistance value)
            output_dir: destination for accepted images + yolo label files
            conf: yolo detection confidence threshold
        output:
            dict: processed, accepted, skipped_parse, skipped_mismatch,
                  skipped_no_detection, augmented_generated
    """
    from ultralytics import YOLO

    model = YOLO(model_path)

    out_images = Path(output_dir) / 'images'
    out_labels = Path(output_dir) / 'labels'
    out_images.mkdir(parents=True, exist_ok=True)
    out_labels.mkdir(parents=True, exist_ok=True)

    stats = {
        'processed': 0,
        'accepted': 0,
        'skipped_parse': 0,
        'skipped_mismatch': 0,
        'skipped_no_detection': 0,
        'augmented_generated': 0,
    }

    for folder in sorted(Path(kaggle_dir).iterdir()):
        if not folder.is_dir():
            continue

        # Verify folder name is a parseable resistance value (sanity check only)
        ohms_gt = parse_folder_name(folder.name)
        if ohms_gt is None:
            print(f"  [SKIP] {folder.name} — could not parse resistance value")
            stats['skipped_parse'] += 1
            continue

        for img_path in sorted(folder.glob('*.jpg')):
            stats['processed'] += 1

            accepted, label_lines, colors, orientation = pseudo_label_image(
                model, img_path, conf
            )

            if not accepted:
                if not colors:
                    stats['skipped_no_detection'] += 1
                else:
                    stats['skipped_mismatch'] += 1
                continue

            # save original
            dest_stem = f"{folder.name}_{img_path.stem}"
            dest_img  = out_images / f"{dest_stem}.jpg"
            dest_lbl  = out_labels / f"{dest_stem}.txt"
            shutil.copy(img_path, dest_img)
            dest_lbl.write_text('\n'.join(label_lines))
            stats['accepted'] += 1

            # save augmented versions (image-level only, no geometric box movement)
            orig_img = cv2.imread(str(img_path))
            for aug_seed in range(3):
                aug_img = _augment_image(orig_img.copy(), aug_seed)
                aug_stem = f"{dest_stem}_aug{aug_seed}"
                cv2.imwrite(str(out_images / f"{aug_stem}.jpg"), aug_img)
                (out_labels / f"{aug_stem}.txt").write_text('\n'.join(label_lines))
                stats['augmented_generated'] += 1

    _write_data_yaml(output_dir)
    _print_summary(stats)
    return stats


def _write_data_yaml(output_dir: str) -> None:
    yaml_content = (
        f"train: {Path(output_dir).resolve()}/images\n"
        f"val: {Path(output_dir).resolve()}/images\n\n"
        f"nc: {len(CLASSES)}\n"
        f"names: {CLASSES}\n"
    )
    (Path(output_dir) / 'data.yaml').write_text(yaml_content)


def _print_summary(stats: dict) -> None:
    total    = stats['processed']
    accepted = stats['accepted']
    rate     = accepted / total * 100 if total else 0
    print("\nPseudo-labeling complete")
    print(f"  Processed:          {total}")
    print(f"  Accepted:           {accepted} ({rate:.1f}%)")
    print(f"  Augmented copies:   {stats['augmented_generated']}")
    print(f"  Total images saved: {accepted + stats['augmented_generated']}")
    print(f"  Skipped (parse):    {stats['skipped_parse']}")
    print(f"  Skipped (no det):   {stats['skipped_no_detection']}")
    print(f"  Skipped (mismatch): {stats['skipped_mismatch']}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True,
                        help='Path to trained YOLO weights (best.pt)')
    parser.add_argument('--kaggle-dir', default='data/resistor-dataset',
                        help='Path to Kaggle dataset root')
    parser.add_argument('--output-dir', default='data/pseudo-labeled',
                        help='Where to write accepted images and labels')
    parser.add_argument('--conf', type=float, default=0.25,
                        help='Minimum YOLO confidence threshold')
    args = parser.parse_args()

    pseudo_label_dataset(args.model, args.kaggle_dir, args.output_dir, args.conf)
