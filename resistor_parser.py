import re
import math

DIGIT_TO_COLOR = {
    0: 'black',
    1: 'brown',
    2: 'red',
    3: 'orange',
    4: 'yellow',
    5: 'green',
    6: 'blue',
    7: 'violet',
    8: 'gray',
    9: 'white',
}

# Exponent (power of 10) → multiplier band color
MULT_EXP_TO_COLOR = {
    -2: 'silver',
    -1: 'gold',
     0: 'black',
     1: 'brown',
     2: 'red',
     3: 'orange',
     4: 'yellow',
     5: 'green',
     6: 'blue',
}


def parse_folder_name(folder_name: str) -> float | None:
    """
    Parse a resistor folder name to resistance in ohms.

    handles standard (100r, 1k, 1m), iec decimal (6r8, 2k2), no-unit (10_1-4w)
    w/ optional wattage suffix (_1-4w, _1w, etc)

    param:
        input:
            folder_name: kaggle dataset folder name string
        output:
            float: resistance in ohms, or none if unparseable
    """
    # Strip wattage suffix: optional underscore, then digits/hyphens, then W
    # Handles _1-4W, _1W, _2W, _1-8W, _1-2W, and fused like 1-4W (5K61-4W)
    name = re.sub(r'_?\d+[-\d]*W$', '', folder_name, flags=re.IGNORECASE).strip()

    # IEC notation: {digits}{R|K|M}{digits}  e.g. 6R8, 0R47, 2K2, 4K7
    m = re.fullmatch(r'(\d+)([RKM])(\d+)', name, re.IGNORECASE)
    if m:
        d1, unit, d2 = m.groups()
        value = float(f'{d1}.{d2}')
        unit = unit.upper()
        if unit == 'K':
            value *= 1e3
        elif unit == 'M':
            value *= 1e6
        return value

    # Standard: {number}{R|K|M|<empty>}  e.g. 100R, 1K, 11M, 10
    m = re.fullmatch(r'(\d+(?:\.\d+)?)([RKM]?)', name, re.IGNORECASE)
    if m:
        value, unit = m.groups()
        value = float(value)
        unit = unit.upper()
        if unit == 'K':
            value *= 1e3
        elif unit == 'M':
            value *= 1e6
        return value

    return None


def ohms_to_4band(ohms: float) -> list[str] | None:
    """
    convert resistance in ohms → 4-band color list [d1, d2, multiplier, tolerance]

    tolerance returned as none (unknown w/o physical band measurement)

    param:
        input:
            ohms: resistance value as float
        output:
            list: [d1_color, d2_color, mult_color, none], or none if out of range
    """
    if ohms <= 0:
        return None

    # Find exponent so that coefficient = ohms / 10^exp lands in [10, 99]
    exp = math.floor(math.log10(ohms)) - 1
    coefficient = round(ohms / (10 ** exp))

    # Rounding may push coefficient to 100; normalise
    if coefficient >= 100:
        coefficient = round(coefficient / 10)
        exp += 1
    if coefficient < 10:
        coefficient = round(coefficient * 10)
        exp -= 1

    if exp not in MULT_EXP_TO_COLOR:
        return None

    d1, d2 = divmod(coefficient, 10)
    return [DIGIT_TO_COLOR[d1], DIGIT_TO_COLOR[d2], MULT_EXP_TO_COLOR[exp], None]


def folder_to_bands(folder_name: str) -> list[str] | None:
    """
    folder name → [d1_color, d2_color, mult_color, none]

    param:
        input:
            folder_name: kaggle dataset folder name string
        output:
            list: 4-band color list, or none if unparseable
    """
    ohms = parse_folder_name(folder_name)
    if ohms is None:
        return None
    return ohms_to_4band(ohms)


# inverse lookup tables (built once at module level)
_COLOR_TO_DIGIT: dict[str, int] = {v: k for k, v in DIGIT_TO_COLOR.items()}
_COLOR_TO_MULT_EXP: dict[str, int] = {v: k for k, v in MULT_EXP_TO_COLOR.items()}


def color_sequence_to_ohms(colors: list[str]) -> float | None:
    """
    convert 3 or 4 band color sequence → resistance in ohms

    4th tolerance band ignored if present
    e.g. ["brown","black","red","gold"] → 1000.0, ["yellow","violet","orange"] → 47000.0

    param:
        input:
            colors: list of lowercase color name strings, len 3 or 4
        output:
            float: resistance in ohms, or none if unrecognized color or invalid length
    """
    if len(colors) not in (3, 4):
        return None

    d1_color, d2_color, mult_color = colors[0], colors[1], colors[2]

    if d1_color not in _COLOR_TO_DIGIT or d2_color not in _COLOR_TO_DIGIT:
        return None
    if mult_color not in _COLOR_TO_MULT_EXP:
        return None

    d1 = _COLOR_TO_DIGIT[d1_color]
    d2 = _COLOR_TO_DIGIT[d2_color]
    exp = _COLOR_TO_MULT_EXP[mult_color]

    return float((d1 * 10 + d2) * (10 ** exp))


_E12 = [1.0, 1.2, 1.5, 1.8, 2.2, 2.7, 3.3, 3.9, 4.7, 5.6, 6.8, 8.2]
_E24 = [1.0, 1.1, 1.2, 1.3, 1.5, 1.6, 1.8, 2.0, 2.2, 2.4, 2.7, 3.0,
        3.3, 3.6, 3.9, 4.3, 4.7, 5.1, 5.6, 6.2, 6.8, 7.5, 8.2, 9.1]
_E_SERIES_VALUES: list[float] = []

def _build_e_series_table() -> None:
    """populate _e_series_values for decades 1Ω – 10mΩ (inclusive)"""
    global _E_SERIES_VALUES
    decades = [10 ** exp for exp in range(0, 8)]   # 1, 10, 100, …, 10_000_000
    values: set[float] = set()
    for mult in _E12 + _E24:
        for decade in decades:
            values.add(round(mult * decade, 6))
    _E_SERIES_VALUES = sorted(values)

_build_e_series_table()


def is_e_series_value(ohms: float, tolerance: float = 0.05) -> bool:
    """
    check if ohms is within tolerance of any e12 or e24 standard value (1Ω – 10mΩ)

    param:
        input:
            ohms: resistance value as float
            tolerance: fractional tolerance, default 0.05 (5%)
        output:
            bool: true if within tolerance of any e12/e24 value
    """
    if ohms <= 0:
        return False
    for val in _E_SERIES_VALUES:
        if abs(ohms - val) / val <= tolerance:
            return True
    return False


def color_sequence_to_ohms_best(
    colors: list[str],
) -> tuple[float | None, str]:
    """
    try ltr + rtl color orderings, return whichever decodes to valid e-series value

    prefers ltr if both valid; falls back to whichever gives non-none decode

    param:
        input:
            colors: list of lowercase color name strings
        output:
            tuple: (ohms, orientation) where orientation is 'ltr' or 'rtl',
                   ohms is none if neither direction decodes
    """
    ltr_ohms = color_sequence_to_ohms(colors)
    rtl_ohms = color_sequence_to_ohms(list(reversed(colors)))

    ltr_valid = ltr_ohms is not None and is_e_series_value(ltr_ohms)
    rtl_valid = rtl_ohms is not None and is_e_series_value(rtl_ohms)

    if ltr_valid:
        return ltr_ohms, 'ltr'
    if rtl_valid:
        return rtl_ohms, 'rtl'
    # neither is a clean e-series hit — fall back to whichever decoded
    if ltr_ohms is not None:
        return ltr_ohms, 'ltr'
    if rtl_ohms is not None:
        return rtl_ohms, 'rtl'
    return None, 'ltr'


if __name__ == '__main__':
    import os

    dataset_dir = './data/resistor-dataset'
    if os.path.isdir(dataset_dir):
        folders = sorted(os.listdir(dataset_dir))
        print(f"{'Folder':<20} {'Ohms':>12}  Bands")
        print('-' * 60)
        for folder in folders:
            ohms = parse_folder_name(folder)
            bands = ohms_to_4band(ohms) if ohms is not None else None
            band_str = ', '.join(b or '?' for b in bands) if bands else 'PARSE ERROR'
            ohm_str = f'{ohms:g}' if ohms is not None else 'ERROR'
            print(f'{folder:<20} {ohm_str:>12}  {band_str}')
    else:
        print(f'(Dataset directory {dataset_dir!r} not found — skipping folder listing)')

    print('\n=== color_sequence_to_ohms() tests ===')
    tests = [
        (["brown", "black", "red"], 1000.0),
        (["yellow", "violet", "orange"], 47000.0),
        (["red", "red", "brown", "gold"], 220.0),
    ]
    for seq, expected in tests:
        result = color_sequence_to_ohms(seq)
        status = "PASS" if result == expected else f"FAIL (got {result})"
        print(f'  {seq} → {result} Ω  [{status}]')