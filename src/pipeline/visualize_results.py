"""
annotate images with pipeline results for report figures and debugging
"""

import cv2
import numpy as np


def format_ohms(ohms: float) -> str:
    """1000→'1kΩ', 4700→'4.7kΩ', 1000000→'1MΩ', 220→'220Ω'"""
    if ohms >= 1e6:
        v = ohms / 1e6
        s = f"{v:.1f}".rstrip('0').rstrip('.')
        return f"{s}MΩ"
    elif ohms >= 1e3:
        v = ohms / 1e3
        s = f"{v:.1f}".rstrip('0').rstrip('.')
        return f"{s}kΩ"
    else:
        return f"{int(ohms)}Ω"


def _bbox_color(resistor: dict) -> tuple[int, int, int]:
    """bgr color encoding for confidence + uncertainty tier"""
    if resistor.get('uncertain', False) or resistor.get('confidence', 1.0) < 0.4:
        return (0, 0, 220)      # red
    elif resistor.get('confidence', 1.0) < 0.7:
        return (0, 200, 230)    # yellow (bgr)
    else:
        return (0, 200, 50)     # green


def annotate_circuit_image(
    image_path: str,
    result: dict,
    output_path: str,
) -> None:
    """
    draw bboxes, labels, and circuit summary onto image and save to output_path

    color scheme:
      green:  confident (≥0.7) and not uncertain
      yellow: moderate confidence (0.4–0.7)
      red:    uncertain or low-confidence (<0.4)

    param:
        input:
            image_path: source image path
            result: dict from analyze_circuit()
            output_path: destination image path
    """
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"cannot read image: {image_path}")
    h, w = img.shape[:2]

    resistors = result.get('resistors', [])
    node_voltages = result.get('node_voltages', {})
    power_dissipation = result.get('power_dissipation', {})
    warnings = result.get('warnings', [])
    voltage = result.get('voltage', 5.0)

    font      = cv2.FONT_HERSHEY_SIMPLEX
    label_scale = 0.6
    info_scale  = 0.5
    thickness = 2
    pad = 4

    for i, r in enumerate(resistors):
        bbox = r.get('bbox')
        if not bbox:
            continue
        x1, y1, x2, y2 = map(int, bbox)
        color = _bbox_color(r)

        cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)

        ohms_str = format_ohms(r.get('ohms', 0.0))
        label = f"R{i}: {ohms_str}"
        if r.get('uncertain', False):
            label += " ⚠"

        (lw, lh), baseline = cv2.getTextSize(label, font, label_scale, thickness)
        lx = max(0, x1)
        ly = max(lh + pad, y1 - pad)

        # background box behind text
        cv2.rectangle(img, (lx, ly - lh - baseline - pad),
                      (lx + lw + pad, ly + baseline), (0, 0, 0), -1)
        cv2.putText(img, label, (lx + 2, ly - 2), font, label_scale,
                    (255, 255, 255), thickness)

    # --- info box (bottom-left) ---
    info_lines = []
    info_lines.append(f"Supply: {voltage}V")
    for node, v in sorted(node_voltages.items()):
        if node not in ('VCC', 'GND', '0'):
            info_lines.append(f"V({node}) = {v:.2f}V")
    total_power = sum(power_dissipation.values())
    if total_power > 0:
        info_lines.append(f"P_total = {total_power * 1000:.2f} mW")
    for warn in warnings[:3]:
        info_lines.append(warn[:60])

    if info_lines:
        line_h = 20
        box_h  = len(info_lines) * line_h + 10
        box_w  = max(len(l) for l in info_lines) * 8 + 10
        box_y  = h - box_h - 10

        cv2.rectangle(img, (5, box_y), (5 + box_w, box_y + box_h), (0, 0, 0), -1)
        for j, line in enumerate(info_lines):
            cv2.putText(img, line, (10, box_y + 15 + j * line_h),
                        font, info_scale, (200, 200, 200), 1)

    cv2.imwrite(output_path, img)
    print(f"annotated image → {output_path}")
