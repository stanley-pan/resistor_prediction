"""
merge all body-detection datasets into data/stage1/ in yolo single-class format

all classes that contain "resistor" → class 0; everything else dropped
filename collisions resolved by prefixing with dataset slug
"""

import shutil
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

SPLITS = ('train', 'valid', 'test')
STAGE1_YAML_TEMPLATE = """\
train: {train}
val:   {val}
test:  {test}

nc: 1
names: ['resistor']
"""


def _load_class_names(yaml_path: Path) -> list[str]:
    """read class names list from a yolo data.yaml"""
    try:
        import yaml as _yaml
        with open(yaml_path) as f:
            cfg = _yaml.safe_load(f)
        return [str(n).lower().strip() for n in cfg.get('names', [])]
    except Exception as e:
        print(f"  [WARN] could not read {yaml_path}: {e}")
        return []


def _remap_label_line(line: str, resistor_ids: set[int]) -> str | None:
    """
    remap one yolo annotation line

    returns new line w/ class 0 if original class is in resistor_ids, else None
    """
    parts = line.strip().split()
    if len(parts) < 5:
        return None
    cls_id = int(parts[0])
    if cls_id not in resistor_ids:
        return None
    return '0 ' + ' '.join(parts[1:])


def _convert_segmentation_to_bbox(label_path: Path, img_w: int, img_h: int) -> list[str]:
    """
    convert yolo segmentation polygon lines → bbox lines (xywhn format)

    uses cv2.boundingRect on the polygon points
    """
    import cv2
    import numpy as np

    lines = label_path.read_text().splitlines()
    bbox_lines = []
    for line in lines:
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cls_id = int(parts[0])
        coords = list(map(float, parts[1:]))
        # polygon: alternating x y in [0,1]
        if len(coords) < 4 or len(coords) % 2 != 0:
            continue
        pts = np.array(coords).reshape(-1, 2)
        px = (pts[:, 0] * img_w).astype(np.int32)
        py = (pts[:, 1] * img_h).astype(np.int32)
        contour = np.stack([px, py], axis=1).reshape(-1, 1, 2)
        x, y, bw, bh = cv2.boundingRect(contour)
        cx_n = (x + bw / 2) / img_w
        cy_n = (y + bh / 2) / img_h
        bw_n = bw / img_w
        bh_n = bh / img_h
        bbox_lines.append(f"{cls_id} {cx_n:.6f} {cy_n:.6f} {bw_n:.6f} {bh_n:.6f}")
    return bbox_lines


def process_dataset(
    dataset_dir: Path,
    slug: str,
    out_base: Path,
    is_segmentation: bool = False,
) -> dict[str, tuple[int, int]]:
    """
    process one source dataset into data/stage1/{split}/images + labels

    returns {split: (kept, dropped)} annotation counts
    """
    yaml_path = dataset_dir / 'data.yaml'
    if not yaml_path.exists():
        print(f"  [SKIP] {slug}: no data.yaml at {yaml_path}")
        return {}

    class_names = _load_class_names(yaml_path)
    resistor_ids = {
        i for i, name in enumerate(class_names)
        if 'resistor' in name
    }
    if not resistor_ids and class_names:
        # if no explicit "resistor" class, assume class 0 when dataset has only 1 class
        if len(class_names) == 1:
            resistor_ids = {0}
        else:
            print(f"  [WARN] {slug}: no class containing 'resistor' in {class_names}; skipping")
            return {}

    stats: dict[str, tuple[int, int]] = {}

    for split in SPLITS:
        img_dir = dataset_dir / split / 'images'
        lbl_dir = dataset_dir / split / 'labels'
        if not img_dir.exists():
            continue

        out_img_dir = out_base / split / 'images'
        out_lbl_dir = out_base / split / 'labels'
        out_img_dir.mkdir(parents=True, exist_ok=True)
        out_lbl_dir.mkdir(parents=True, exist_ok=True)

        kept = dropped = 0

        for img_path in sorted(img_dir.glob('*')):
            if img_path.suffix.lower() not in {'.jpg', '.jpeg', '.png'}:
                continue

            dest_stem = f"{slug}_{img_path.stem}"
            dest_img = out_img_dir / (dest_stem + img_path.suffix)
            dest_lbl = out_lbl_dir / (dest_stem + '.txt')

            # handle segmentation datasets
            if is_segmentation:
                lbl_path = lbl_dir / img_path.with_suffix('.txt').name
                if not lbl_path.exists():
                    dropped += 1
                    continue
                import cv2
                probe = cv2.imread(str(img_path))
                if probe is None:
                    dropped += 1
                    continue
                h, w = probe.shape[:2]
                bbox_lines = _convert_segmentation_to_bbox(lbl_path, w, h)
                # remap class ids
                new_lines = []
                for line in bbox_lines:
                    remapped = _remap_label_line(line, resistor_ids)
                    if remapped:
                        new_lines.append(remapped)
                if not new_lines:
                    dropped += 1
                    continue
                shutil.copy(img_path, dest_img)
                dest_lbl.write_text('\n'.join(new_lines))
                kept += 1
                continue

            # standard bbox dataset
            lbl_path = lbl_dir / img_path.with_suffix('.txt').name
            new_lines = []
            if lbl_path.exists():
                for line in lbl_path.read_text().splitlines():
                    remapped = _remap_label_line(line, resistor_ids)
                    if remapped:
                        new_lines.append(remapped)

            if not new_lines:
                dropped += 1
                continue

            shutil.copy(img_path, dest_img)
            dest_lbl.write_text('\n'.join(new_lines))
            kept += 1

        stats[split] = (kept, dropped)
        print(f"  {slug}/{split}: kept={kept}, dropped={dropped}")

    return stats


def write_stage1_yaml(out_base: Path) -> None:
    """write data/stage1/data.yaml with absolute paths"""
    content = STAGE1_YAML_TEMPLATE.format(
        train=str((out_base / 'train' / 'images').resolve()),
        val=str((out_base / 'valid' / 'images').resolve()),
        test=str((out_base / 'test' / 'images').resolve()),
    )
    yaml_path = out_base / 'data.yaml'
    yaml_path.write_text(content)
    print(f"\nstage1 data.yaml → {yaml_path}")


def merge_stage1_data() -> None:
    """merge all body-detection sources into data/stage1/"""
    out_base = _ROOT / 'data' / 'stage1'
    raw_dir  = _ROOT / 'data' / 'raw'

    sources = [
        # (dataset_dir, slug, is_segmentation)
        (raw_dir / 'resistor-detection-5azes', 'circuits', False),
        (raw_dir / 'resistor-detector',        'milky',    False),
        (raw_dir / 'alptugaydin-seg',          'alpseg',   True),
    ]

    print("=== Stage 1 — merging body detection datasets ===")
    total_per_split: dict[str, int] = {s: 0 for s in SPLITS}

    for ds_dir, slug, is_seg in sources:
        if not ds_dir.exists():
            print(f"  [MISS] {slug}: {ds_dir} not found — run download_datasets.py first")
            continue
        stats = process_dataset(ds_dir, slug, out_base, is_segmentation=is_seg)
        for split, (kept, _) in stats.items():
            total_per_split[split] = total_per_split.get(split, 0) + kept

    write_stage1_yaml(out_base)

    print("\n=== Stage 1 totals ===")
    for split, count in total_per_split.items():
        print(f"  {split}: {count} images")


if __name__ == '__main__':
    merge_stage1_data()
