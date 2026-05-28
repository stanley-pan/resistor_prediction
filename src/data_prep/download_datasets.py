"""
download all datasets used by both pipeline stages

stage 1 (body detection): circuits-project, milky-track, alptugaydin segmentation
stage 2 (value classification): resistor-color-coding (primary), reuses ponsi + resdet

saves to data/raw/<dataset_slug>/; prints counts on completion
network or api failures are caught, warned, and skipped
"""

import os
import shutil
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

RAW_DIR = _ROOT / 'data' / 'raw'
RAW_DIR.mkdir(parents=True, exist_ok=True)


def _load_api_key() -> str:
    """load roboflow api key from env.txt or .env, falling back to environment variable"""
    # try env.txt first (project convention)
    env_txt = _ROOT / 'env.txt'
    if env_txt.exists():
        from dotenv import load_dotenv
        load_dotenv(str(env_txt))
    else:
        # fall back to .env (notebook convention)
        env_dot = _ROOT / '.env'
        if env_dot.exists():
            from dotenv import load_dotenv
            load_dotenv(str(env_dot))

    key = os.environ.get('ROBOFLOW_API_KEY', '')
    if not key:
        raise EnvironmentError(
            "ROBOFLOW_API_KEY not set — add it to env.txt or .env in the project root"
        )
    return key


def _count_images(dataset_dir: Path) -> int:
    """count jpg/png files recursively"""
    return sum(1 for _ in dataset_dir.rglob('*.jpg')) + \
           sum(1 for _ in dataset_dir.rglob('*.png'))


def _download_roboflow(
    workspace: str,
    project: str,
    version: int,
    format: str,
    dest_slug: str,
) -> Path | None:
    """
    download one roboflow dataset to data/raw/<dest_slug>/

    returns the destination path, or None on failure
    """
    dest = RAW_DIR / dest_slug
    if dest.exists():
        count = _count_images(dest)
        print(f"  [SKIP] {dest_slug}: already exists ({count} images)")
        return dest

    try:
        from roboflow import Roboflow
        api_key = _load_api_key()
        rf = Roboflow(api_key=api_key)
        proj = rf.workspace(workspace).project(project)
        ver = proj.version(version)
        # download to a temp location then move to data/raw/
        tmp = ver.download(format)
        tmp_path = Path(tmp.location) if hasattr(tmp, 'location') else Path(str(tmp))
        shutil.move(str(tmp_path), str(dest))
        count = _count_images(dest)
        print(f"  [OK]   {dest_slug}: {count} images → {dest}")
        return dest
    except Exception as e:
        print(f"  [WARN] {dest_slug}: download failed — {e}")
        return None


def _download_kaggle(dataset_slug: str, dest_slug: str) -> Path | None:
    """
    download one kaggle dataset to data/raw/<dest_slug>/ via kagglehub

    returns destination path, or None on failure
    """
    dest = RAW_DIR / dest_slug
    if dest.exists():
        count = _count_images(dest)
        print(f"  [SKIP] {dest_slug}: already exists ({count} images)")
        return dest

    try:
        import kagglehub
        path = kagglehub.dataset_download(dataset_slug)
        shutil.move(str(path), str(dest))
        count = _count_images(dest)
        print(f"  [OK]   {dest_slug}: {count} images → {dest}")
        return dest
    except Exception as e:
        print(f"  [WARN] {dest_slug}: kaggle download failed — {e}")
        return None


def download_stage1_datasets() -> None:
    """download resistor body detection datasets"""
    print("\n=== Stage 1 Datasets (body detection) ===")

    # 756 breadboard images with bbox annotations
    _download_roboflow(
        workspace='circuits-project',
        project='resistor-detection-5azes',
        version=4,
        format='yolov11',
        dest_slug='resistor-detection-5azes',
    )

    # 963 images, single-class resistor detector
    _download_roboflow(
        workspace='milky-track',
        project='resistor-detector',
        version=1,
        format='yolov11',
        dest_slug='resistor-detector',
    )

    # kaggle: segmentation masks → convert to bboxes in merge_stage1_data.py
    _download_kaggle(
        dataset_slug='alptugaydin/resistor-images-dataset-for-segmentation',
        dest_slug='alptugaydin-seg',
    )


def download_stage2_datasets() -> None:
    """download resistance value classification datasets"""
    print("\n=== Stage 2 Datasets (value classification) ===")

    # PRIMARY: 6994 images labeled by ohm value (class names = resistance strings)
    _download_roboflow(
        workspace='resistor-color-code',
        project='resistor-color-coding',
        version=5,
        format='yolov11',
        dest_slug='resistor-color-coding',
    )

    # already downloaded to repo root — check and alias if missing from raw/
    for src_name, dest_slug in [
        ('Resistor-recognition-1',          'resistor-recognition'),
        ('resistor-color-detection-1',      'resistor-color-detection'),
        ('Resistor-Color-Band-Detection-1', 'resistor-color-band-detection'),
    ]:
        src = _ROOT / src_name
        dest = RAW_DIR / dest_slug
        if src.exists() and not dest.exists():
            # create a symlink so both paths resolve
            dest.symlink_to(src.resolve())
            print(f"  [LINK] {dest_slug} → {src}")
        elif dest.exists():
            count = _count_images(dest)
            print(f"  [SKIP] {dest_slug}: already present ({count} images)")
        else:
            # try downloading from roboflow
            ws_map = {
                'resistor-recognition': ('ponsi', 'resistor-recognition', 1),
                'resistor-color-detection': ('resister', 'resistor-color-detection', 1),
                'resistor-color-band-detection': (
                    'rochester-institute-of-technology-dubai-6oda9',
                    'resistor-color-band-detection', 1
                ),
            }
            if dest_slug in ws_map:
                ws, proj, ver = ws_map[dest_slug]
                _download_roboflow(ws, proj, ver, 'yolov11', dest_slug)
            else:
                print(f"  [MISS] {dest_slug}: not found at {src}")


def main() -> None:
    """download all datasets and print final counts"""
    download_stage1_datasets()
    download_stage2_datasets()

    print("\n=== Download Summary ===")
    for ds_dir in sorted(RAW_DIR.iterdir()):
        if ds_dir.is_dir() or ds_dir.is_symlink():
            count = _count_images(Path(ds_dir))
            print(f"  {ds_dir.name:45s} {count:>6} images")


if __name__ == '__main__':
    main()
