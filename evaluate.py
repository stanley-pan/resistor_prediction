"""
unified evaluation script — run after training to generate all metrics for the report

outputs: evaluation_report.md + png plots in project root
usage: python evaluate.py
"""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from circuit_solver import solve_circuit

MODELS_DIR = _ROOT / 'models'
REPORT_PATH = _ROOT / 'evaluation_report.md'


# ---------------------------------------------------------------------------
# stage 1 evaluation
# ---------------------------------------------------------------------------

def eval_stage1() -> dict:
    """evaluate stage1 body detector on test split; return metrics dict"""
    weights = MODELS_DIR / 'stage1_best.pt'
    data_yaml = _ROOT / 'data' / 'stage1' / 'data.yaml'

    if not weights.exists():
        print("[SKIP] stage1: models/stage1_best.pt not found — run src/models/stage1_train.py")
        return {}
    if not data_yaml.exists():
        print("[SKIP] stage1: data/stage1/data.yaml not found — run src/data_prep/merge_stage1_data.py")
        return {}

    from ultralytics import YOLO
    model = YOLO(str(weights))
    metrics = model.val(data=str(data_yaml), split='test', verbose=False)

    result = {
        'mAP50':     round(float(metrics.box.map50), 4),
        'mAP50-95':  round(float(metrics.box.map),   4),
        'Precision': round(float(metrics.box.mp),    4),
        'Recall':    round(float(metrics.box.mr),    4),
    }
    # rough inference time from metrics
    try:
        result['inference_ms'] = round(float(metrics.speed['inference']), 2)
    except Exception:
        result['inference_ms'] = None

    print("\n=== Stage 1 Results ===")
    for k, v in result.items():
        print(f"  {k}: {v}")
    return result


# ---------------------------------------------------------------------------
# stage 2 evaluation
# ---------------------------------------------------------------------------

def eval_stage2() -> dict:
    """evaluate stage2 classifier w/ mc dropout on val split; save plots"""
    weights   = MODELS_DIR / 'stage2_best.pth'
    class_map_path = MODELS_DIR / 'stage2_class_map.json'
    val_dir   = _ROOT / 'data' / 'stage2' / 'valid'

    if not weights.exists():
        print("[SKIP] stage2: models/stage2_best.pth not found — run src/models/stage2_train.py")
        return {}
    if not class_map_path.exists():
        print("[SKIP] stage2: class_map not found — run src/data_prep/merge_stage2_data.py")
        return {}
    if not val_dir.exists():
        print("[SKIP] stage2: data/stage2/valid not found")
        return {}

    from torchvision import datasets, transforms
    from torch.utils.data import DataLoader
    from src.models.stage2_model import ResistorClassifier

    with open(class_map_path) as f:
        class_map: dict[str, int] = json.load(f)
    class_map_inv = {v: float(k) for k, v in class_map.items()}
    _ckpt = torch.load(str(weights), map_location='cpu')
    _state = _ckpt.get('model_state_dict', _ckpt)
    num_classes = _state['fc2.weight'].shape[0]
    print(f'[evaluate] num_classes from checkpoint: {num_classes}')

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = ResistorClassifier(num_classes=num_classes)
    model.load_state_dict(torch.load(str(weights), map_location=device))
    model.to(device).eval()

    tf = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    val_ds = datasets.ImageFolder(str(val_dir), transform=tf)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=4)

    T = 20
    all_probs, all_targets = [], []
    uncertain_flags = []

    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs = imgs.to(device)
            logits = torch.stack([model(imgs) for _ in range(T)])  # (T, B, C)
            probs = logits.softmax(-1).mean(0).cpu()
            # uncertainty: std over T for top-1 class
            top1_idx = probs.argmax(dim=-1)
            for b in range(imgs.shape[0]):
                top1_per_pass = logits.softmax(-1)[:, b, top1_idx[b]]
                ohm_preds = [
                    class_map_inv.get(int(logits[t, b].argmax().item()), 0.0)
                    for t in range(T)
                ]
                ohms_std = float(torch.tensor(ohm_preds, dtype=torch.float32).std())
                predicted_ohms = class_map_inv.get(int(top1_idx[b].item()), 0.0)
                uncertain_flags.append(ohms_std > 0.20 * max(predicted_ohms, 1.0))

            all_probs.append(probs)
            all_targets.append(labels)

    all_probs   = torch.cat(all_probs)
    all_targets = torch.cat(all_targets)

    # top-1 / top-3 accuracy
    _, top1_pred = all_probs.max(dim=1)
    top1_acc = float((top1_pred == all_targets).float().mean())
    _, top3_idx = all_probs.topk(min(3, num_classes), dim=1)
    top3_acc = float(top3_idx.eq(all_targets.unsqueeze(1)).any(dim=1).float().mean())

    # per-class accuracy
    per_class: dict[str, float] = {}
    for c in range(num_classes):
        mask = (all_targets == c)
        if mask.sum() == 0:
            continue
        acc = float((top1_pred[mask] == all_targets[mask]).float().mean())
        per_class[val_ds.classes[c]] = round(acc, 4)

    # uncertainty analysis
    uncertain_arr = np.array(uncertain_flags)
    confident_mask = ~uncertain_arr
    targets_np = all_targets.numpy()
    preds_np   = top1_pred.numpy()
    conf_acc   = float((preds_np[confident_mask] == targets_np[confident_mask]).mean()) \
                 if confident_mask.sum() > 0 else 0.0
    unc_acc    = float((preds_np[uncertain_arr]  == targets_np[uncertain_arr]).mean()) \
                 if uncertain_arr.sum() > 0 else 0.0

    print(f"\n=== Stage 2 Results ===")
    print(f"  top-1 accuracy: {top1_acc:.3f}")
    print(f"  top-3 accuracy: {top3_acc:.3f}")
    print(f"  confident samples accuracy: {conf_acc:.3f}  ({confident_mask.sum()} samples)")
    print(f"  uncertain samples accuracy: {unc_acc:.3f}  ({uncertain_arr.sum()} samples)")

    # --- confusion matrix ---
    _plot_confusion_matrix(all_targets.numpy(), top1_pred.numpy(), val_ds.classes)

    # --- calibration diagram ---
    _plot_calibration(all_probs.max(dim=1).values.numpy(), (top1_pred == all_targets).numpy())

    # --- uncertainty analysis bar chart ---
    _plot_uncertainty_analysis(conf_acc, unc_acc, confident_mask.sum(), uncertain_arr.sum())

    return {
        'top1_acc':   round(top1_acc, 4),
        'top3_acc':   round(top3_acc, 4),
        'conf_acc':   round(conf_acc, 4),
        'unc_acc':    round(unc_acc,  4),
        'per_class':  per_class,
    }


def _plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, classes: list[str]) -> None:
    """save stage2_confusion_matrix.png (top-20 classes if >20 total)"""
    try:
        import seaborn as sns
    except ImportError:
        print("  [SKIP] confusion matrix: seaborn not installed")
        return

    unique = sorted(set(y_true))
    if len(unique) > 20:
        # top-20 by frequency
        from collections import Counter
        top20 = [c for c, _ in Counter(y_true).most_common(20)]
        mask = np.isin(y_true, top20)
        y_true = y_true[mask]
        y_pred = y_pred[mask]
        unique = sorted(set(y_true))

    n = len(unique)
    idx_map = {c: i for i, c in enumerate(unique)}
    cm = np.zeros((n, n), dtype=int)
    for yt, yp in zip(y_true, y_pred):
        if yt in idx_map and yp in idx_map:
            cm[idx_map[yt], idx_map[yp]] += 1

    labels = [classes[c] for c in unique]
    fig, ax = plt.subplots(figsize=(max(8, n * 0.5), max(6, n * 0.45)))
    sns.heatmap(cm, xticklabels=labels, yticklabels=labels,
                annot=(n <= 20), fmt='d', cmap='Blues', ax=ax)
    ax.set_xlabel('predicted')
    ax.set_ylabel('true')
    ax.set_title('Stage 2 Confusion Matrix')
    plt.tight_layout()
    path = _ROOT / 'stage2_confusion_matrix.png'
    plt.savefig(str(path), dpi=120)
    plt.close()
    print(f"  confusion matrix → {path}")


def _plot_calibration(confidences: np.ndarray, correct: np.ndarray) -> None:
    """reliability diagram: mean confidence vs actual accuracy per bin"""
    bins = np.linspace(0, 1, 11)
    bin_accs, bin_confs = [], []
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (confidences >= lo) & (confidences < hi)
        if mask.sum() == 0:
            continue
        bin_accs.append(correct[mask].mean())
        bin_confs.append(confidences[mask].mean())

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot([0, 1], [0, 1], 'k--', label='perfect calibration')
    ax.plot(bin_confs, bin_accs, 'o-', label='model')
    ax.set_xlabel('mean confidence')
    ax.set_ylabel('accuracy')
    ax.set_title('Stage 2 Calibration')
    ax.legend()
    plt.tight_layout()
    path = _ROOT / 'stage2_calibration.png'
    plt.savefig(str(path), dpi=120)
    plt.close()
    print(f"  calibration plot → {path}")


def _plot_uncertainty_analysis(conf_acc: float, unc_acc: float,
                                n_conf: int, n_unc: int) -> None:
    """bar chart: accuracy on confident vs uncertain predictions"""
    fig, ax = plt.subplots(figsize=(5, 4))
    labels = [f'Confident\n(n={n_conf})', f'Uncertain\n(n={n_unc})']
    vals = [conf_acc, unc_acc]
    colors = ['steelblue', 'tomato']
    bars = ax.bar(labels, vals, color=colors, width=0.4)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel('top-1 accuracy')
    ax.set_title('Accuracy vs MC-Dropout Uncertainty')
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.02, f'{v:.3f}', ha='center')
    plt.tight_layout()
    path = _ROOT / 'stage2_uncertainty_analysis.png'
    plt.savefig(str(path), dpi=120)
    plt.close()
    print(f"  uncertainty analysis → {path}")


# ---------------------------------------------------------------------------
# circuit solver verification
# ---------------------------------------------------------------------------

def verify_circuit_solver() -> list[dict]:
    """run canonical + new kvl test cases; return list of {name, expected, actual, pass}"""
    tests = []

    def _test(name, resistors, voltage_sources, checks):
        node_v, _ = solve_circuit(resistors, voltage_sources)
        passed = all(abs(node_v.get(node, 0.0) - expected) < 0.01
                     for node, expected in checks)
        tests.append({'name': name, 'checks': checks, 'node_v': node_v, 'pass': passed})
        status = 'PASS' if passed else 'FAIL'
        print(f"  [{status}] {name}")
        if not passed:
            for node, expected in checks:
                got = node_v.get(node, 'MISSING')
                print(f"      {node}: expected {expected:.4f}, got {got}")
        return passed

    print("\n=== Circuit Solver Verification ===")

    _test("voltage divider (1kΩ/2kΩ, 5V)",
          [("VCC","n1",1000.0),("n1","GND",2000.0)],
          [("VCC","GND",5.0)],
          [("n1", 10/3)])

    _test("series equal resistors (2×1kΩ, 5V)",
          [("VCC","mid",1000.0),("mid","GND",1000.0)],
          [("VCC","GND",5.0)],
          [("mid", 2.5)])

    _test("parallel resistors (2×1kΩ, 5V)",
          [("VCC","GND",1000.0),("VCC","GND",1000.0)],
          [("VCC","GND",5.0)],
          [("VCC", 5.0)])

    # new: T-network
    r_parallel = (2000 * 3000) / (2000 + 3000)   # 1200 Ω
    v_n1 = 5.0 * r_parallel / (1000 + r_parallel)
    _test("T-network (1k, 2k, 3k, 5V)",
          [("VCC","n1",1000.0),("n1","n2",2000.0),("n1","GND",3000.0)],
          [("VCC","GND",5.0)],
          [("n1", v_n1)])

    # new: balanced wheatstone bridge
    _test("Wheatstone bridge (R1=R3=1k, R2=R4=2k, 10V, balanced)",
          [("VCC","mt",1000.0),("mt","GND",2000.0),
           ("VCC","mb",1000.0),("mb","GND",2000.0)],
          [("VCC","GND",10.0)],
          [("mt", 10.0 * 2000/(1000+2000)),
           ("mb", 10.0 * 2000/(1000+2000))])

    passed = sum(1 for t in tests if t['pass'])
    print(f"\n  {passed}/{len(tests)} tests passed")
    return tests


# ---------------------------------------------------------------------------
# ablation results
# ---------------------------------------------------------------------------

def load_ablation_results() -> list[dict]:
    """load ablation/ablation_results.csv if it exists"""
    csv_path = _ROOT / 'ablation' / 'ablation_results.csv'
    if not csv_path.exists():
        print("[SKIP] ablation results: run src/ablation/run_ablation.py first")
        return []
    import csv
    with open(csv_path) as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------------------
# report writer
# ---------------------------------------------------------------------------

def write_report(
    stage1: dict,
    stage2: dict,
    kvl_tests: list[dict],
    ablation: list[dict],
) -> None:
    """write evaluation_report.md with all results"""
    lines = [
        "# ECE 228 Evaluation Report\n",
        "## Stage 1: Resistor Body Detection\n",
    ]

    if stage1:
        lines.append("| Metric | Value |\n|--------|-------|\n")
        for k, v in stage1.items():
            lines.append(f"| {k} | {v} |\n")
    else:
        lines.append("*Stage 1 model not yet trained.*\n")

    lines.append("\n## Stage 2: Resistance Value Classification\n")
    if stage2:
        lines.append(f"- **top-1 accuracy:** {stage2.get('top1_acc', 'N/A')}\n")
        lines.append(f"- **top-3 accuracy:** {stage2.get('top3_acc', 'N/A')}\n")
        lines.append(f"- **confident acc:** {stage2.get('conf_acc', 'N/A')}\n")
        lines.append(f"- **uncertain acc:** {stage2.get('unc_acc', 'N/A')}\n")
        lines.append("\n### Per-Class Accuracy (sorted ascending)\n")
        lines.append("| Class (Ω) | Accuracy |\n|-----------|----------|\n")
        per_class = stage2.get('per_class', {})
        for cls, acc in sorted(per_class.items(), key=lambda x: x[1]):
            lines.append(f"| {cls} | {acc:.4f} |\n")
    else:
        lines.append("*Stage 2 model not yet trained.*\n")

    lines.append("\n## Phase 1 vs Phase 2 vs New Architecture\n")
    lines.append("| Phase | val mAP50 / top-1 | Notes |\n")
    lines.append("|-------|-------------------|-------|\n")
    lines.append("| Phase 1 (YOLO11m, Roboflow only) | 0.608 val / 0.033 test | overfit, 20M params on 258 imgs |\n")
    lines.append("| Phase 2 (pseudo-label retrain) | 0.339 | noisy labels from weak model |\n")
    s1_map = stage1.get('mAP50', 'TBD')
    s2_top1 = stage2.get('top1_acc', 'TBD')
    lines.append(f"| Stage 1 new (YOLO11s body detector) | {s1_map} | single-class body detection |\n")
    lines.append(f"| Stage 2 new (EfficientNet-B0) | {s2_top1} top-1 | value classification |\n")

    lines.append("\n## Ablation Study\n")
    if ablation:
        keys = list(ablation[0].keys())
        lines.append("| " + " | ".join(keys) + " |\n")
        lines.append("|" + "|".join(["---"] * len(keys)) + "|\n")
        for row in ablation:
            lines.append("| " + " | ".join(str(row.get(k, "")) for k in keys) + " |\n")
    else:
        lines.append("*Run `src/ablation/run_ablation.py` to generate ablation results.*\n")

    lines.append("\n## Circuit Solver Verification\n")
    lines.append("| Test | Pass |\n|------|------|\n")
    for t in kvl_tests:
        status = "✓" if t['pass'] else "✗"
        lines.append(f"| {t['name']} | {status} |\n")

    REPORT_PATH.write_text(''.join(lines))
    print(f"\nreport → {REPORT_PATH}")


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    print("=== ECE 228 Evaluation ===\n")

    s1  = eval_stage1()
    s2  = eval_stage2()
    kvl = verify_circuit_solver()
    abl = load_ablation_results()

    write_report(s1, s2, kvl, abl)
    print("\ndone.")
