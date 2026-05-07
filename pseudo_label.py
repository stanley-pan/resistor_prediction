"""
Pseudo-label the Kaggle resistor dataset using a trained YOLO model.

For each image, YOLO detects bands and predicts their colors. The folder name
gives the ground-truth resistance value, so we know the expected color sequence.
Images where YOLO's prediction matches the expected sequence are saved with
YOLO-format labels as additional training data.

Usage:
    python pseudo_label.py --model runs/detect/train/weights/best.pt \
                           --kaggle-dir data/resistor-dataset \
                           --output-dir data/pseudo-labeled \
                           --conf 0.6
"""

import argparse
import os
import shutil
from pathlib import Path

from resistor_parser import folder_to_bands, parse_folder_name

# Class list must match Resistor-Color-Band-Detection-1/data.yaml
CLASSES = ['black', 'blue', 'brown', 'gold', 'gray', 'green',
           'orange', 'red', 'violet', 'white', 'yellow']
COLOR_TO_ID = {c: i for i, c in enumerate(CLASSES)}


def _match_sequence(detected: list[str], expected: list[str]) -> bool:
    """
    Check if detected band colors match expected [d1, d2, multiplier].

    Tries both orientations (resistor may be flipped in the image).
    detected is sorted left-to-right and may contain 3 or 4 bands;
    expected always has 3 elements (tolerance excluded).
    """
    if len(detected) == 3:
        candidates = [detected, list(reversed(detected))]
    elif len(detected) == 4:
        # Tolerance band is on one end — try excluding each end
        candidates = [
            detected[:3],           # tolerance on right
            list(reversed(detected[1:])),  # tolerance on left
        ]
    else:
        return False

    return any(c == expected for c in candidates)


def pseudo_label_image(model, image_path: Path, expected_bands: list[str],
                       conf: float) -> tuple[bool, list[str]]:
    """
    Run YOLO on one image and check if detected colors match expected_bands.

    Returns (accepted, yolo_label_lines).
    yolo_label_lines is in YOLO format: "class_id cx cy w h" per band.
    """
    results = model(str(image_path), conf=conf, verbose=False)[0]
    boxes = results.boxes

    if boxes is None or len(boxes) == 0:
        return False, []

    # Sort detections left-to-right by x-center
    data = sorted(
        zip(boxes.cls.tolist(), boxes.xywhn.tolist(), boxes.conf.tolist()),
        key=lambda x: x[1][0]
    )

    detected_colors = [CLASSES[int(cls)] for cls, _, _ in data]

    if not _match_sequence(detected_colors, expected_bands):
        return False, []

    label_lines = [
        f"{int(cls)} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"
        for cls, (cx, cy, w, h), _ in data
    ]
    return True, label_lines


def pseudo_label_dataset(model_path: str, kaggle_dir: str, output_dir: str,
                         conf: float = 0.6) -> dict:
    """
    Process all Kaggle folders and write accepted images + labels to output_dir.

    Output structure mirrors the Roboflow dataset layout:
        output_dir/
            images/   ← accepted .jpg files
            labels/   ← corresponding YOLO .txt label files
    """
    from ultralytics import YOLO

    model = YOLO(model_path)

    out_images = Path(output_dir) / 'images'
    out_labels = Path(output_dir) / 'labels'
    out_images.mkdir(parents=True, exist_ok=True)
    out_labels.mkdir(parents=True, exist_ok=True)

    stats = {'processed': 0, 'accepted': 0, 'skipped_parse': 0,
             'skipped_mismatch': 0, 'skipped_no_detection': 0}

    for folder in sorted(Path(kaggle_dir).iterdir()):
        if not folder.is_dir():
            continue

        bands = folder_to_bands(folder.name)
        if bands is None:
            print(f"  [SKIP] {folder.name} — could not parse resistance value")
            stats['skipped_parse'] += 1
            continue

        expected = [b for b in bands[:3]]  # d1, d2, multiplier (no tolerance)

        for img_path in sorted(folder.glob('*.jpg')):
            stats['processed'] += 1
            accepted, label_lines = pseudo_label_image(model, img_path, expected, conf)

            if not accepted:
                if label_lines == []:
                    stats['skipped_no_detection'] += 1
                else:
                    stats['skipped_mismatch'] += 1
                continue

            shutil.copy(img_path, out_images / img_path.name)
            (out_labels / img_path.with_suffix('.txt').name).write_text(
                '\n'.join(label_lines)
            )
            stats['accepted'] += 1

    _write_data_yaml(output_dir)
    _print_summary(stats)
    return stats


def _write_data_yaml(output_dir: str) -> None:
    yaml_content = f"""train: {Path(output_dir).resolve()}/images
val: {Path(output_dir).resolve()}/images

nc: {len(CLASSES)}
names: {CLASSES}
"""
    (Path(output_dir) / 'data.yaml').write_text(yaml_content)


def _print_summary(stats: dict) -> None:
    total = stats['processed']
    accepted = stats['accepted']
    rate = accepted / total * 100 if total else 0
    print(f"\nPseudo-labeling complete")
    print(f"  Processed:          {total}")
    print(f"  Accepted:           {accepted} ({rate:.1f}%)")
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
    parser.add_argument('--conf', type=float, default=0.6,
                        help='Minimum YOLO confidence threshold')
    args = parser.parse_args()

    pseudo_label_dataset(args.model, args.kaggle_dir, args.output_dir, args.conf)
