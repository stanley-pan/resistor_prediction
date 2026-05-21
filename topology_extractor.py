"""
breadboard topology extractor: maps yolo bboxes → circuit netlist

assumes breadboard fills frame w/ minimal perspective distortion;
col assigned by linear interp of x-coord (left edge → pin a, right → pin b);
row group (top/bot) by y-center; power rails = outermost strips (top/bot 10%)
"""

from __future__ import annotations


def _x_to_col(x: float, img_width: int, num_cols: int) -> int:
    """map pixel x-coord → breadboard col index [0, num_cols-1]"""
    col = int(x / img_width * num_cols)
    return max(0, min(num_cols - 1, col))


def _pin_node(
    x: float,
    y: float,
    img_width: int,
    img_height: int,
    num_cols: int,
    rail_assignments: dict[str, str],
) -> str:
    """
    convert pin pixel pos → node name

    y in top 10% + "top" in rail_assignments → rail node (e.g. "vcc");
    y in bot 10% + "bottom" → bottom rail; otherwise col{n}_top or col{n}_bot

    param:
        input:
            x, y: pixel position of pin
            img_width, img_height: image dimensions in pixels
            num_cols: number of breadboard columns
            rail_assignments: maps "top"/"bottom" → node name string
        output:
            str: node name
    """
    top_threshold = img_height * 0.10
    bot_threshold = img_height * 0.90

    if y <= top_threshold and "top" in rail_assignments:
        return rail_assignments["top"]
    if y >= bot_threshold and "bottom" in rail_assignments:
        return rail_assignments["bottom"]

    col = _x_to_col(x, img_width, num_cols)
    group = "top" if y < img_height / 2 else "bot"
    return f"col{col}_{group}"


def extract_topology(
    detections: list[dict],
    img_width: int,
    img_height: int,
    num_cols: int = 30,
    rail_assignments: dict | None = None,
) -> list[tuple[str, str, float]]:
    """
    map resistor bboxes → circuit netlist ready for solve_circuit

    left edge of bbox → pin a (x1, y-center); right edge → pin b (x2, y-center)

    param:
        input:
            detections: list of dicts w/ keys "bbox" ([x1,y1,x2,y2]) + "value_ohms"
            img_width, img_height: pixel dimensions of original image
            num_cols: number of breadboard columns, default 30
            rail_assignments: maps "top"/"bottom" → node name, e.g. {"top":"vcc","bottom":"gnd"}
        output:
            list: (node_a, node_b, resistance_ohms) tuples
    """
    if rail_assignments is None:
        rail_assignments = {}

    netlist: list[tuple[str, str, float]] = []

    for det in detections:
        x1, y1, x2, y2 = det["bbox"]
        ohms: float = det["value_ohms"]
        y_center = (y1 + y2) / 2.0

        node_a = _pin_node(x1, y_center, img_width, img_height, num_cols, rail_assignments)
        node_b = _pin_node(x2, y_center, img_width, img_height, num_cols, rail_assignments)

        if node_a != node_b:
            netlist.append((node_a, node_b, ohms))

    return netlist


# ---------------------------------------------------------------------------
# stand-alone demo
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    IMG_W, IMG_H = 640, 480

    # two resistors in series: r1 cols 5-10, r2 cols 10-15 (top-half rows)
    # pin y-centers are mid-image → no rail; no rail_assignments here for clarity
    # left r1 → col5_top, shared node → col10_top, right r2 → col15_top

    col_width = IMG_W / 30  # pixels per col

    fake_detections = [
        {
            "label": "brown-black-red-gold",
            "bbox": [5 * col_width, IMG_H * 0.3, 10 * col_width, IMG_H * 0.5],
            "value_ohms": 1000.0,
        },
        {
            "label": "red-red-brown-gold",
            "bbox": [10 * col_width, IMG_H * 0.3, 15 * col_width, IMG_H * 0.5],
            "value_ohms": 220.0,
        },
    ]

    netlist = extract_topology(
        fake_detections,
        img_width=IMG_W,
        img_height=IMG_H,
        num_cols=30,
        rail_assignments={"top": "VCC", "bottom": "GND"},
    )

    print("=== Demo: Series Circuit Netlist ===")
    for node_a, node_b, ohms in netlist:
        print(f"  {node_a}  ──[{ohms:.0f} Ω]──  {node_b}")