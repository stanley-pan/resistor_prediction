"""
full end-to-end pipeline: image → resistor detection → value classification → circuit solve
extends analyze_circuit() from resistor_prediction.ipynb; backward-compatible —
all new params have defaults so existing notebook calls continue to work
"""
import json
import sys
from pathlib import Path
import cv2
import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from preprocess import normalize_lighting, crop_resistor_body, preprocess_for_detection
from resistor_parser import color_sequence_to_ohms_best, is_e_series_value
from topology_extractor import extract_topology
from circuit_solver import solve_circuit
from combined_predict import load_models, predict_resistance   # ← NEW


def _get_combined_models(
    stage2_weights: str,
    stage2_class_map: str,
    band_pt: str | None = None,
    device: str = "auto",
):
    """
    Thin wrapper so we only call load_models() once and cache the result
    on the function object itself (simple module-level singleton).
    """
    cache_key = (stage2_weights, stage2_class_map, band_pt)
    if not hasattr(_get_combined_models, "_cache"):
        _get_combined_models._cache = {}
    if cache_key not in _get_combined_models._cache:
        _get_combined_models._cache[cache_key] = load_models(
            stage2_pth=stage2_weights,
            class_map=stage2_class_map,
            band_pt=band_pt or str(_ROOT / "models" / "stanley_band_detector.pt"),
            device=device,
        )
    return _get_combined_models._cache[cache_key]


def _run_band_detector(
    band_model,
    crop: np.ndarray,
    conf: float,
    try_both_orientations: bool,
) -> tuple[list[str], float | None]:
    """
    run yolo band detector on crop; return (colors, ohms)
    orientation ambiguity resolved via color_sequence_to_ohms_best if requested
    """
    results = band_model(crop, conf=conf, verbose=False)[0]
    if results.boxes is None or len(results.boxes) == 0:
        return [], None

    detections = sorted(
        [(float((b.xyxy[0][0] + b.xyxy[0][2]) / 2), band_model.names[int(b.cls[0])])
         for b in results.boxes],
        key=lambda t: t[0],
    )
    colors = [label for _, label in detections]

    if try_both_orientations:
        ohms, _ = color_sequence_to_ohms_best(colors)
    else:
        from resistor_parser import color_sequence_to_ohms
        ohms = color_sequence_to_ohms(colors)

    return colors, ohms


def _compute_branch_currents(
    netlist: list[tuple[str, str, float]],
    node_voltages: dict[str, float],
) -> list[tuple[str, str, float]]:
    """ohm's law: i = (V_a - V_b) / R for each branch"""
    currents = []
    for node_a, node_b, ohms in netlist:
        va = node_voltages.get(node_a, 0.0)
        vb = node_voltages.get(node_b, 0.0)
        i = (va - vb) / ohms if ohms > 0 else 0.0
        currents.append((node_a, node_b, i))
    return currents


def _compute_kvl_residuals(
    netlist: list[tuple[str, str, float]],
    node_voltages: dict[str, float],
    voltage: float,
) -> list[float]:
    """
    for a series chain: sum of branch voltage drops vs supply
    returns list of residual magnitudes (one per detected loop)
    """
    if not netlist:
        return []
    total_drop = sum(
        abs(node_voltages.get(a, 0.0) - node_voltages.get(b, 0.0))
        for a, b, _ in netlist
    )
    return [abs(total_drop - voltage)]


def analyze_circuit(
    image_path: str,
    band_model_path: str,
    board_model_path: str | None = None,
    voltage: float = 5.0,
    num_cols: int = 30,
    conf: float = 0.25,
    try_both_orientations: bool = True,
    stage2_weights: str | None = None,
    stage2_class_map: str | None = None,
    mc_dropout_passes: int = 20,
    # ── NEW params (all optional, have defaults) ──────────────────────────────
    stanley_band_pt: str | None = None,        # path to stanley_band_detector.pt
    combined_confidence_threshold: float = 0.85,  # EfficientNet confidence gate
) -> dict:
    """
    full pipeline: image → resistors → decoded values → circuit solution

    Two-stage mode (if stage2_weights provided):
      stage1 YOLO detects resistor bodies
      → combined_predict: EfficientNet first, Stanley band detector as fallback
    Legacy mode (fallback):
      single YOLO band detector (phase 1/2 behavior, backward-compatible)

    param:
        input:
            image_path: path to input image
            band_model_path: YOLO body detector (stage1) or band detector (legacy)
            board_model_path: legacy param, kept for compatibility
            voltage: supply voltage for circuit solve
            num_cols: breadboard columns for topology extractor
            conf: YOLO detection confidence
            try_both_orientations: try ltr+rtl in legacy mode
            stage2_weights: path to stage2_best.pth (enables two-stage mode)
            stage2_class_map: path to stage2_class_map.json
            mc_dropout_passes: kept for API compatibility (unused in combined mode)
            stanley_band_pt: path to stanley_band_detector.pt (optional fallback)
            combined_confidence_threshold: EfficientNet softmax gate (default 0.85)
        output:
            dict: resistors, netlist, node_voltages, branch_currents,
                  kvl_residuals, power_dissipation, warnings
    """
    from ultralytics import YOLO as _YOLO

    warnings: list[str] = []
    band_model = _YOLO(band_model_path)

    img = cv2.imread(image_path)
    if img is None:
        return {
            'resistors': [], 'netlist': [], 'node_voltages': {},
            'branch_currents': [], 'kvl_residuals': [], 'power_dissipation': {},
            'warnings': [f"cannot read image: {image_path}"],
        }

    h, w = img.shape[:2]

    # locate resistor bboxes via board model or whole image
    if board_model_path is not None:
        board_model = _YOLO(board_model_path)
        board_res = board_model(img, conf=conf, verbose=False)[0]
        bboxes = [box.xyxy[0].tolist() for box in board_res.boxes] if board_res.boxes else []
    else:
        bboxes = [[0, 0, w, h]]

    # ── Load combined model (EfficientNet + Stanley band detector) ─────────
    combined_models = None
    if stage2_weights is not None and stage2_class_map is not None:
        try:
            combined_models = _get_combined_models(
                stage2_weights=stage2_weights,
                stage2_class_map=stage2_class_map,
                band_pt=stanley_band_pt,
            )
        except Exception as e:
            warnings.append(f"combined model load failed: {e}; falling back to legacy mode")
            combined_models = None

    resistor_info: list[dict] = []

    for i, bbox in enumerate(bboxes):
        x1, y1, x2, y2 = map(int, bbox)
        crop = img[y1:y2, x1:x2]
        crop_norm = normalize_lighting(crop)

        if combined_models is not None:
            # ── Two-stage combined mode ──────────────────────────────────
            ohms, method, confidence = predict_resistance(
                crop_norm,
                combined_models,
                threshold=combined_confidence_threshold,
            )

            if ohms is None:
                warnings.append(f"R{i}: both EfficientNet and band detector failed — skipping")
                continue

            if method == "efficientnet_low_conf":
                warnings.append(
                    f"R{i}: low-confidence prediction ({confidence:.2f}) — verify manually"
                )

            resistor_info.append({
                'bbox':             [x1, y1, x2, y2],
                'colors':           None,           # not applicable in combined mode
                'ohms':             ohms,
                'ohms_uncertainty': 0.0,
                'uncertain':        method == "efficientnet_low_conf",
                'confidence':       confidence if confidence is not None else 1.0,
                'method':           method,         # 'efficientnet' | 'band_detector' | 'efficientnet_low_conf'
                'top3':             [(ohms, confidence if confidence else 1.0)],
                'node_a':           '',
                'node_b':           '',
            })

        else:
            # ── Legacy mode: band detector only ─────────────────────────
            colors, ohms = _run_band_detector(band_model, crop_norm, conf, try_both_orientations)
            if ohms is None:
                continue

            resistor_info.append({
                'bbox':             [x1, y1, x2, y2],
                'colors':           colors,
                'ohms':             ohms,
                'ohms_uncertainty': 0.0,
                'uncertain':        False,
                'confidence':       1.0,
                'method':           'band_detector_legacy',
                'top3':             [(ohms, 1.0)],
                'node_a':           '',
                'node_b':           '',
            })

    if not resistor_info:
        warnings.append("no resistors decoded — check model path and confidence threshold")
        return {
            'resistors': [], 'netlist': [], 'node_voltages': {},
            'branch_currents': [], 'kvl_residuals': [], 'power_dissipation': {},
            'warnings': warnings,
        }

    # topology → netlist
    det_for_topology = [
        {'bbox': r['bbox'], 'value_ohms': r['ohms']}
        for r in resistor_info
    ]
    netlist = extract_topology(
        det_for_topology, img_width=w, img_height=h,
        num_cols=num_cols,
        rail_assignments={'top': 'VCC', 'bottom': 'GND'},
    )

    # annotate node names back onto resistor_info
    for r, (node_a, node_b, _) in zip(resistor_info, netlist):
        r['node_a'] = node_a
        r['node_b'] = node_b

    # circuit solve
    node_voltages: dict[str, float] = {}
    branch_currents: list[tuple[str, str, float]] = []
    power_dissipation: dict[str, float] = {}
    kvl_residuals: list[float] = []

    if netlist:
        try:
            node_voltages, _ = solve_circuit(
                resistors=netlist,
                voltage_sources=[('VCC', 'GND', voltage)],
            )
            branch_currents = _compute_branch_currents(netlist, node_voltages)
            for j, (na, nb, current) in enumerate(branch_currents):
                ohms = netlist[j][2]
                power_dissipation[f"R{j}"] = current ** 2 * ohms
            kvl_residuals = _compute_kvl_residuals(netlist, node_voltages, voltage)
            for res in kvl_residuals:
                if res > 0.1:
                    warnings.append(f"KVL residual {res:.3f}V — topology may be wrong")
        except np.linalg.LinAlgError:
            warnings.append(
                "circuit solve skipped — singular matrix "
                "(disconnected topology; expected for single-resistor test crops)"
            )

    # ── Print summary ──────────────────────────────────────────────────────
    print("=== Circuit Analysis Result ===")
    for r in resistor_info:
        unc_str = f" ±{r['ohms_uncertainty']:.0f}Ω" if r['ohms_uncertainty'] > 0 else ""
        flag    = " ⚠" if r['uncertain'] else ""
        method  = r.get('method', '?')
        conf    = r['confidence']
        conf_str = f"{conf:.2f}" if conf is not None else "n/a"
        color_str = str(r['colors']) if r['colors'] else method
        print(f"  Resistor: {color_str} → {r['ohms']:.1f}Ω{unc_str}  [conf={conf_str}]{flag}")
    print(f"  Netlist : {netlist}")
    print(f"  Voltages: {node_voltages}")
    if warnings:
        print(f"  Warnings: {warnings}")

    return {
        'resistors':        resistor_info,
        'netlist':          netlist,
        'node_voltages':    node_voltages,
        'branch_currents':  branch_currents,
        'kvl_residuals':    kvl_residuals,
        'power_dissipation': power_dissipation,
        'warnings':         warnings,
    }


def quick_test(image_path: str, conf: float = 0.25) -> object:
    """quick diagnostic — show detections on a single image with preprocessing"""
    import glob
    from preprocess import preprocess_for_detection, normalize_lighting
    from ultralytics import YOLO

    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")

    preprocessed = preprocess_for_detection(image_path)

    model_paths = sorted(glob.glob(str(_ROOT / 'runs/detect/resistor_combined*/weights/best.pt')))
    if not model_paths:
        raise FileNotFoundError("No trained model found under runs/detect/")

    model = YOLO(model_paths[-1])
    print(f"Model: {model_paths[-1]}")

    r1 = model(img, conf=conf, verbose=False)[0]
    r2 = model(preprocessed, conf=conf, verbose=False)[0]

    print(f"Original image:  {len(r1.boxes)} detections")
    print(f"Preprocessed:    {len(r2.boxes)} detections")
    for box in r2.boxes:
        label      = model.names[int(box.cls[0])]
        confidence = float(box.conf[0])
        print(f"  {label}: {confidence:.3f}")

    debug_path = str(_ROOT / 'debug_detection.jpg')
    cv2.imwrite(debug_path, r2.plot())
    print(f"Saved {debug_path}")
    return r2