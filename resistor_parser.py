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

    Handles:
      Standard:    100R, 1K, 1M  (with optional wattage suffix _1-4W, _1W, etc.)
      IEC decimal: 6R8=6.8Ω, 0R47=0.47Ω, 2K2=2.2KΩ, 4K7=4.7KΩ
      No unit:     10_1-4W → 10Ω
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
    Convert resistance in ohms to a 4-band color list [d1, d2, multiplier, tolerance].
    Tolerance is returned as None (unknown without measuring the physical band).
    Returns None if the value is out of the standard 4-band range.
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
    """Full pipeline: folder name → [d1_color, d2_color, mult_color, None]."""
    ohms = parse_folder_name(folder_name)
    if ohms is None:
        return None
    return ohms_to_4band(ohms)


if __name__ == '__main__':
    import os

    dataset_dir = './data/resistor-dataset'
    folders = sorted(os.listdir(dataset_dir))

    print(f"{'Folder':<20} {'Ohms':>12}  Bands")
    print('-' * 60)
    for folder in folders:
        ohms = parse_folder_name(folder)
        bands = ohms_to_4band(ohms) if ohms is not None else None
        band_str = ', '.join(b or '?' for b in bands) if bands else 'PARSE ERROR'
        ohm_str = f'{ohms:g}' if ohms is not None else 'ERROR'
        print(f'{folder:<20} {ohm_str:>12}  {band_str}')
