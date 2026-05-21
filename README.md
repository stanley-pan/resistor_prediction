# Resistor Prediction — ECE 228 Final Project

**Team 28:** Stanley Pan, Lucas Wang, Ryan Luo — UCSD ECE 228

---

## Project Overview

A deep learning pipeline that takes an image of a through-hole resistor and outputs its
resistance value. The system uses YOLOv11 to detect and classify color bands, then decodes
the IEC color code to compute the final resistance.

The extended goal is a full circuit analysis agent: given a breadboard photo, detect all
resistors, read their values, extract the circuit topology from the breadboard grid geometry,
and solve the resulting KVL/KCL equations automatically.

---

## Pipeline

```
Single resistor image
  → [YOLO Band Detector]     detect & classify color bands
  → [IEC Decoder]            color sequence → resistance (Ω)

Extended pipeline (Phase 3 future work + Phase 4):
Breadboard photo
  → [Component Detector]     locate resistors on board     (Phase 3 — future work)
  → [Band Detector]          read each resistor's value    (Phase 1/2 model)
  → [Topology Extractor]     breadboard grid → netlist     (Phase 4)
  → [KVL/KCL Solver]         node voltages & currents      (Phase 4)
```

---

## Repo Structure

```
├── resistor_prediction.ipynb   # Main notebook — all phases
│     ├── Phase 1: Train YOLO on Roboflow color-band data
│     ├── Phase 2: Pseudo-label Kaggle data and retrain
│     ├── Phase 3: Breadboard component detector (future work, scaffolded)
│     └── Phase 4: Circuit solver + topology extractor + end-to-end demo
│
├── resistor_parser.py          # IEC decoder: folder name / color list → Ω
├── pseudo_label.py             # Pseudo-labeling pipeline for Kaggle dataset
├── circuit_solver.py           # KVL/KCL solver via Modified Nodal Analysis
├── topology_extractor.py       # Breadboard grid geometry → netlist
├── .env                        # API keys — DO NOT COMMIT
├── .gitignore
└── README.md
```

---

## Results

| Phase | val mAP50 | Notes |
|---|---|---|
| Phase 1 (Roboflow only) | **0.608** | yolo11m, 300 epochs, 11-class color bands |
| Phase 2 (+ pseudo-labeled Kaggle) | **0.754** | +0.146 improvement over Phase 1 |

## Implementation Status

| Component | Status | Notes |
|---|---|---|
| Phase 1: YOLO band detection (Roboflow) | ✅ Done | yolo11m, 300 epochs, mAP50 = 0.608 |
| Phase 2: Pseudo-labeling + retrain | ✅ Done | Kaggle dataset, mAP50 = 0.754 (+0.146) |
| Phase 1/2 evaluation (mAP, per-class AP50 chart) | ✅ Done | |
| `color_sequence_to_ohms()` in parser | ✅ Done | inverse IEC decode |
| `circuit_solver.py` (MNA) | ✅ Done | series/parallel/divider tests pass |
| `topology_extractor.py` (breadboard grid) | ✅ Done | `build_series_netlist()` added |
| Phase 4: `analyze_circuit()` end-to-end | ✅ Done | series mode with auto netlist generation |
| Phase 3: Breadboard component detector training | 🔲 Future work | scaffolded in notebook |
| Full topology eval on real breadboard images | 🔲 Future work | requires labeled dataset |

---

## Setup

### On DataHub (recommended for training)

Upload these files directly via the DataHub file browser — no git clone needed:
- `resistor_prediction.ipynb`
- `resistor_parser.py`
- `pseudo_label.py`
- `circuit_solver.py`
- `topology_extractor.py`
- `.env`

Then in a DataHub terminal:
```bash
pip install ultralytics roboflow kagglehub python-dotenv matplotlib
```

Open `resistor_prediction.ipynb` and run phases in order.

### Local (Cursor / development only)

```bash
pip install ultralytics roboflow kagglehub python-dotenv matplotlib opencv-python
```

### `.env` file (never commit this)

```
ROBOFLOW_API_KEY=your_roboflow_key_here
KAGGLE_API_TOKEN=your_kaggle_token_here
```

---

## Datasets

| Dataset | Source | Phase |
|---|---|---|
| Resistor Color Band Detection (RIT Dubai) | Roboflow | Phase 1 |
| Resistor Dataset (eralpozcan) | Kaggle | Phase 2 |
| Breadboard Component Detection | Roboflow Universe (TBD) | Phase 3 — future |

Datasets are downloaded automatically inside the notebook. Do not commit them.

---

## Phase 4: Circuit Solver Evaluation ✅ Complete

The MNA solver is validated against hand-calculated results for three canonical circuits:

| Circuit | Expected mid-node (V) | Status |
|---|---|---|
| Voltage divider (1kΩ / 2kΩ, 5V) | 3.333 | ✓ passes |
| Series equal resistors (5V) | 2.500 | ✓ passes |
| Parallel resistors (5V) | 5.000 at both ends | ✓ passes |

Topology extraction is validated with synthetic bounding boxes representing a known
series circuit. Full evaluation on real breadboard images is marked as future work.

`analyze_circuit()` now supports `series_mode=True` (default): resistors are sorted
left-to-right by their detected bounding box x-center and automatically wired in series
via `build_series_netlist()`.  The function also prints total series resistance, total
current, and individual voltage drops across each resistor.

---

## Known Limitations

- Band detector only handles 4-band through-hole resistors
- Topology extractor assumes straight-on, undistorted breadboard photos
- Phase 3 (breadboard component detector) not yet trained — `analyze_circuit()` works
  end-to-end only once that model is available
- Very bright or dark lighting degrades band detection accuracy

---

## References

- Chen and Wang (2016) — traditional CV pipeline for resistor reading
- Demir et al. (2018) — mobile device color recognition
- Ultralytics YOLOv11 — https://docs.ultralytics.com
- Roboflow Universe — https://universe.roboflow.com