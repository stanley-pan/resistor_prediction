"""
train yolo11s body detector on data/stage1/ — single class: 'resistor'

target mAP50 > 0.85; uses yolo11s to avoid overfitting on small datasets
run: python src/models/stage1_train.py
"""

import shutil
import sys
import time
import logging
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

MODELS_DIR = _ROOT / 'models'
MODELS_DIR.mkdir(exist_ok=True)

DATA_YAML  = _ROOT / 'data' / 'stage1' / 'data.yaml'


# ---------------------------------------------------------------------------
# clean progress callback — same pattern as resistor_prediction.ipynb
# ---------------------------------------------------------------------------

import time as _time


class CleanProgressCallback:
    """
    suppress yolo per-epoch tables, print one clean line every 10 epochs
    styled after homework4.py training loops
    """
    PRINT_EVERY = 10

    def __init__(self):
        self.t0 = None
        self.best_map50 = 0.0
        self.best_epoch = 0

    def on_train_start(self, trainer):
        self.t0 = _time.time()
        total = trainer.epochs
        try:
            from ultralytics.utils import LOGGER
            LOGGER.setLevel(logging.WARNING)
        except Exception:
            pass
        print(f"\n{'='*65}")
        print(f"  YOLO Training  |  {total} epochs  |  {trainer.device}")
        print(f"{'='*65}")
        print(f"  {'Epoch':>10}  {'loss':>8}  {'mAP50':>7}  {'lr':>9}  {'elapsed':>9}")
        print(f"  {'-'*60}")

    def on_train_epoch_end(self, trainer):
        epoch = trainer.epoch + 1
        total = trainer.epochs
        loss  = float(trainer.loss) if hasattr(trainer, 'loss') and trainer.loss is not None else float('nan')
        map50 = 0.0
        if hasattr(trainer, 'metrics') and trainer.metrics:
            map50 = float(trainer.metrics.get('metrics/mAP50(B)', 0.0))
        if map50 > self.best_map50:
            self.best_map50 = map50
            self.best_epoch = epoch
        lr = 0.0
        if hasattr(trainer, 'lr') and trainer.lr:
            lr = list(trainer.lr.values())[0]
        elapsed = _time.time() - self.t0
        if epoch == 1 or epoch % self.PRINT_EVERY == 0 or epoch == total:
            print(f"  {epoch:4d}/{total:<4d}  {loss:8.4f}  {map50:7.3f}  {lr:9.2e}  {elapsed:7.0f}s")

    def on_train_end(self, trainer):
        try:
            from ultralytics.utils import LOGGER
            LOGGER.setLevel(logging.INFO)
        except Exception:
            pass
        elapsed = _time.time() - self.t0
        print(f"  {'-'*60}")
        print(f"  Done in {elapsed/60:.1f} min  |  Best mAP50={self.best_map50:.3f} @ epoch {self.best_epoch}")
        print(f"{'='*65}\n")


# ---------------------------------------------------------------------------
# training
# ---------------------------------------------------------------------------

def train() -> None:
    """train yolo11s on stage1 data, save best weights to models/stage1_best.pt"""
    import os
    os.environ['YOLO_VERBOSE'] = 'False'

    try:
        import torch
        from ultralytics import YOLO
    except ImportError as e:
        raise ImportError(f"ultralytics + torch required: {e}")

    if not DATA_YAML.exists():
        raise FileNotFoundError(
            f"stage1 data.yaml not found at {DATA_YAML}\n"
            "run: python src/data_prep/merge_stage1_data.py"
        )

    device = 'cuda' if __import__('torch').cuda.is_available() else 'cpu'
    print(f"device: {device}")

    cb = CleanProgressCallback()
    model = YOLO('yolo11s.pt')
    model.add_callback('on_train_start',     cb.on_train_start)
    model.add_callback('on_train_epoch_end', cb.on_train_epoch_end)
    model.add_callback('on_train_end',       cb.on_train_end)

    results = model.train(
        data=str(DATA_YAML.resolve()),
        epochs=100,
        imgsz=640,
        batch=16,
        device=device,
        name='stage1_body_detector',
        patience=20,
        amp=True,
        workers=4,
        hsv_h=0.2,
        hsv_s=0.3,
        hsv_v=0.4,
        degrees=15,
        translate=0.1,
        scale=0.3,
        flipud=0.5,
        fliplr=0.5,
        mosaic=1.0,
        mixup=0.1,
        verbose=False,
    )

    # copy best weights
    import glob
    candidates = sorted(glob.glob('runs/detect/stage1_body_detector*/weights/best.pt'))
    if candidates:
        dest = MODELS_DIR / 'stage1_best.pt'
        shutil.copy(candidates[-1], dest)
        print(f"best weights saved → {dest}")
    else:
        print("[WARN] could not locate best.pt in runs/detect/stage1_body_detector*/")

    # --- evaluate on test split ---
    import glob as _glob
    best_candidates = sorted(_glob.glob('runs/detect/stage1_body_detector*/weights/best.pt'))
    if best_candidates:
        eval_model = YOLO(best_candidates[-1])
        metrics = eval_model.val(data=str(DATA_YAML.resolve()), split='test')
        map50 = metrics.box.map50
        prec  = metrics.box.mp
        rec   = metrics.box.mr
        print(f"\n=== Stage 1 Test Results ===")
        print(f"  mAP50:     {map50:.3f}")
        print(f"  Precision: {prec:.3f}")
        print(f"  Recall:    {rec:.3f}")
        if map50 < 0.75:
            print(f"\n  WARNING: Stage 1 mAP50={map50:.3f} is below target 0.75. Check data quality.")


if __name__ == '__main__':
    train()
