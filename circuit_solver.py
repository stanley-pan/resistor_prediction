"""
mna (modified nodal analysis) circuit solver

system gx = b: [g_conductance | b_vsrc][v] = [i_injected]
               [c_vsrc^t      | 0    ][j]   [v_source  ]
where v = non-gnd node voltages, j = voltage-source branch currents
"""

from __future__ import annotations
import numpy as np

def _build_node_index(
    resistors: list[tuple[str, str, float]],
    voltage_sources: list[tuple[str, str, float]],
) -> dict[str, int]:
    """
    collect non-gnd nodes + assign 0-based indices

    param:
        input:
            resistors: list of (node_a, node_b, ohms)
            voltage_sources: list of (node_pos, node_neg, volts)
        output:
            dict: node name → 0-based index
    """
    nodes: set[str] = set()
    for a, b, _ in resistors:
        for n in (a, b):
            if n != "GND":
                nodes.add(n)
    for pos, neg, _ in voltage_sources:
        for n in (pos, neg):
            if n != "GND":
                nodes.add(n)
    return {name: i for i, name in enumerate(sorted(nodes))}


def _stamp_resistor(
    G: np.ndarray,
    node_idx: dict[str, int],
    node_a: str,
    node_b: str,
    ohms: float,
) -> None:
    """stamp conductance for resistor between node_a + node_b"""
    g = 1.0 / ohms
    ia = node_idx.get(node_a)
    ib = node_idx.get(node_b)
    # diagonal entries increase; off-diagonal entries decrease
    if ia is not None:
        G[ia, ia] += g
    if ib is not None:
        G[ib, ib] += g
    if ia is not None and ib is not None:
        G[ia, ib] -= g
        G[ib, ia] -= g


def _stamp_voltage_source(
    A: np.ndarray,
    b_vec: np.ndarray,
    node_idx: dict[str, int],
    n_nodes: int,
    vs_idx: int,
    node_pos: str,
    node_neg: str,
    volts: float,
) -> None:
    """
    stamp voltage source into augmented mna matrix a + rhs b_vec

    branch current col/row at n_nodes + vs_idx;
    b col: +1 at node_pos, -1 at node_neg; c row: kvl constraint; b entry: volts

    param:
        input:
            A: augmented mna matrix (size × size)
            b_vec: rhs vector
            node_idx: node name → index dict
            n_nodes: number of non-gnd nodes
            vs_idx: 0-based index of this voltage source
            node_pos, node_neg: positive + negative terminal node names
            volts: source voltage
    """
    col = n_nodes + vs_idx
    ip = node_idx.get(node_pos)
    im = node_idx.get(node_neg)
    if ip is not None:
        A[ip, col] += 1.0
        A[col, ip] += 1.0
    if im is not None:
        A[im, col] -= 1.0
        A[col, im] -= 1.0
    b_vec[col] += volts


def solve_circuit(
    resistors: list[tuple[str, str, float]],
    voltage_sources: list[tuple[str, str, float]],
) -> tuple[dict[str, float], dict[str, float]]:
    """
    solve linear circuit via mna

    use "gnd" for reference node in resistors + voltage_sources

    param:
        input:
            resistors: list of (node_a, node_b, ohms)
            voltage_sources: list of (node_pos, node_neg, volts)
        output:
            tuple: (node_voltages, source_currents) where node_voltages maps
                   non-gnd node name → volts, source_currents maps "vs0"/"vs1"/…
                   → amps (positive = node_pos → node_neg through source)
    """
    node_idx = _build_node_index(resistors, voltage_sources)
    n_nodes = len(node_idx)
    n_vs = len(voltage_sources)
    size = n_nodes + n_vs

    A = np.zeros((size, size), dtype=float)
    b_vec = np.zeros(size, dtype=float)

    # conductance sub-matrix (top-left n_nodes × n_nodes block)
    G = A[:n_nodes, :n_nodes]
    for node_a, node_b, ohms in resistors:
        _stamp_resistor(G, node_idx, node_a, node_b, ohms)

    # voltage-source stamps (extend a + b_vec)
    for k, (node_pos, node_neg, volts) in enumerate(voltage_sources):
        _stamp_voltage_source(A, b_vec, node_idx, n_nodes, k, node_pos, node_neg, volts)

    x = np.linalg.solve(A, b_vec)

    node_voltages = {name: float(x[i]) for name, i in node_idx.items()}
    source_currents = {f"VS{k}": float(x[n_nodes + k]) for k in range(n_vs)}
    return node_voltages, source_currents


# ---------------------------------------------------------------------------
# stand-alone demos
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=== Demo 1: Voltage Divider ===")
    # 5v source → r1=1kΩ → n1 → r2=2kΩ → gnd
    # expected: v(n1) = 5 * 2000 / (1000 + 2000) ≈ 3.333v
    vd_nodes, vd_currents = solve_circuit(
        resistors=[("VCC", "n1", 1000.0), ("n1", "GND", 2000.0)],
        voltage_sources=[("VCC", "GND", 5.0)],
    )
    print(f"  Node voltages : {vd_nodes}")
    print(f"  Source currents: {vd_currents}")
    assert abs(vd_nodes["n1"] - 10 / 3) < 0.001, f"Expected ~3.333 V, got {vd_nodes['n1']}"
    print("  PASS: n1 ≈ 3.333 V\n")

    print("=== Demo 2: Two Resistors in Parallel ===")
    # 5v, r1=1kΩ + r2=1kΩ both between vcc + gnd
    # equivalent resistance = 500Ω → total current = 5/500 = 0.01a
    par_nodes, par_currents = solve_circuit(
        resistors=[("VCC", "GND", 1000.0), ("VCC", "GND", 1000.0)],
        voltage_sources=[("VCC", "GND", 5.0)],
    )
    print(f"  Node voltages : {par_nodes}")
    print(f"  Source currents: {par_currents}")
    total_current = abs(par_currents["VS0"])
    assert abs(total_current - 0.01) < 1e-9, f"Expected 0.01 A, got {total_current}"
    print(f"  PASS: total current ≈ {total_current:.4f} A")
