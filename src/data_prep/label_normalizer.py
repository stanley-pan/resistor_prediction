"""
normalize inconsistent resistance labels across stage 2 datasets to canonical
ohm floats snapped to e24 standard values; builds + saves shared class map
"""

import json
import math
import re
import sys
from pathlib import Path

# make project root importable so we can reuse resistor_parser
_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from resistor_parser import parse_folder_name, is_e_series_value

E24_BASE = [
    1.0, 1.1, 1.2, 1.3, 1.5, 1.6, 1.8, 2.0, 2.2, 2.4,
    2.7, 3.0, 3.3, 3.6, 3.9, 4.3, 4.7, 5.1, 5.6, 6.2,
    6.8, 7.5, 8.2, 9.1,
]
# precompute full e24 table: 1Ω … 9.1MΩ
_E24_ALL: list[float] = sorted(
    round(m * 10 ** n, 9)
    for m in E24_BASE
    for n in range(7)   # 10^0 … 10^6
)


def parse_label_to_ohms(label: str) -> float | None:
    """
    parse free-text resistance label → ohms as float, or none if unparseable

    handles formats:
      "4.7k ohms", "4700", "4k7", "4.7kohms", "4K7", "1M ohms",
      "100 ohms", "2.2kohms", "1.8K ohms", "10 ohms", "6R8"
    """
    if not isinstance(label, str):
        return None

    s = label.strip()

    # try resistor_parser first (handles IEC notation + folder-name patterns)
    from_parser = parse_folder_name(s)
    if from_parser is not None:
        return from_parser

    # strip trailing "ohms", "Ω", "Ohm", "ohm" (with optional space)
    s = re.sub(r'\s*(?:ohms?|Ω)\s*$', '', s, flags=re.IGNORECASE).strip()

    # iec-style: digits + R/K/M + digits  e.g. 4K7, 6R8, 2M2
    m = re.fullmatch(r'(\d+(?:\.\d+)?)\s*([RKM])\s*(\d+)', s, re.IGNORECASE)
    if m:
        d1, unit, d2 = m.groups()
        value = float(f'{d1}.{d2}')
        unit = unit.upper()
        if unit == 'K':
            value *= 1e3
        elif unit == 'M':
            value *= 1e6
        return value

    # standard with suffix: 4.7k, 4.7K, 1M, 100, 10
    m = re.fullmatch(
        r'(\d+(?:\.\d+)?)\s*([KkMmRr]?)',
        s.replace(',', '.'),
    )
    if m:
        digits, suffix = m.groups()
        value = float(digits)
        if suffix.upper() == 'K':
            value *= 1e3
        elif suffix.upper() == 'M':
            value *= 1e6
        return value if value > 0 else None

    return None


def snap_to_e24(ohms: float) -> float:
    """
    return nearest e24 standard value using log-scale distance

    log-scale is correct for resistors spanning decades:
    abs(log10(ohms / candidate)) is minimized
    """
    if ohms <= 0:
        raise ValueError(f"ohms must be positive, got {ohms}")
    best = _E24_ALL[0]
    best_dist = abs(math.log10(ohms / best))
    for candidate in _E24_ALL[1:]:
        dist = abs(math.log10(ohms / candidate))
        if dist < best_dist:
            best_dist = dist
            best = candidate
    return best


def build_class_map(all_ohms_values: list[float]) -> dict[str, int]:
    """
    build {ohms_str: class_index} sorted ascending, save to data/stage2/class_map.json

    param:
        input:
            all_ohms_values: list of canonical (e24-snapped) ohm floats seen across datasets
        output:
            dict: str(ohms) → 0-based class index
    """
    out_dir = _ROOT / 'data' / 'stage2'
    out_dir.mkdir(parents=True, exist_ok=True)

    unique = sorted(set(all_ohms_values))
    class_map = {str(v): i for i, v in enumerate(unique)}

    out_path = out_dir / 'class_map.json'
    with open(out_path, 'w') as f:
        json.dump(class_map, f, indent=2)
    print(f"class map: {len(class_map)} classes → {out_path}")
    return class_map


def normalize_dataset_labels(yaml_path: Path) -> dict[int, float]:
    """
    read a yolo data.yaml, parse its class names → canonical e24 ohm floats

    returns {class_id: snapped_ohms}; unmappable classes are skipped and logged
    """
    try:
        import yaml as _yaml
    except ImportError:
        import subprocess
        subprocess.check_call(['pip', 'install', 'pyyaml', '-q'])
        import yaml as _yaml

    with open(yaml_path) as f:
        cfg = _yaml.safe_load(f)

    names = cfg.get('names', [])
    result: dict[int, float] = {}
    for i, name in enumerate(names):
        ohms = parse_label_to_ohms(str(name))
        if ohms is None:
            print(f"  [WARN] could not parse class '{name}' (id={i})")
            continue
        if ohms <= 0:
            print(f"  [WARN] skipping class '{name}' (id={i}) — parsed to {ohms} ohms")
            continue
        snapped = snap_to_e24(ohms)
        result[i] = snapped
    return result


if __name__ == '__main__':
    # smoke test
    cases = [
        ("4.7k ohms", 4700.0),
        ("4K7", 4700.0),
        ("4700", 4700.0),
        ("1M ohms", 1_000_000.0),
        ("100 ohms", 100.0),
        ("2.2kohms", 2200.0),
        ("6R8", 6.8),
        ("10", 10.0),
    ]
    print("=== parse_label_to_ohms smoke test ===")
    for label, expected in cases:
        result = parse_label_to_ohms(label)
        status = "PASS" if result is not None and abs(result - expected) / expected < 0.01 else f"FAIL (got {result})"
        print(f"  {label!r:20s} → {result!r:12}  [{status}]")

    print("\n=== snap_to_e24 smoke test ===")
    snap_cases = [(4700, 4700.0), (4750, 4700.0), (220, 220.0), (9100, 9100.0)]
    for raw, expected in snap_cases:
        result = snap_to_e24(raw)
        status = "PASS" if result == expected else f"FAIL (got {result})"
        print(f"  snap_to_e24({raw}) = {result}  [{status}]")