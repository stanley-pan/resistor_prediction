# ECE 228 Final Project — Resistor Detection & Circuit Solver

**Group 28**: Stanley Pan, Lucas Wang, Ryan Luo

This project builds a computer-vision pipeline that detects resistors in photos, reads their resistance values from color bands, and solves the resulting circuit using Modified Nodal Analysis (MNA/KVL/KCL). We train a two-stage detector (YOLO11s body detector + EfficientNet-B0 classifier), a separate YOLO-based color-band detector, and a MNA circuit solver, and evaluate each component independently.

## Layout

| Path | Purpose |
|------|---------|
| `src/data_prep/` | Dataset download, merge, and label normalization scripts |
| `src/models/` | Stage 1 and Stage 2 model definitions and training scripts |
| `src/pipeline/` | Full end-to-end pipeline and visualization |
| `src/ablation/` | Ablation study runner |
| `models/` | Saved model weights (see Models section) |
| `ablation/` | Ablation results and tables |
| `combined_predict.py` | Confidence-gated ensemble: EfficientNet + band detector fallback |
| `circuit_solver.py` | MNA circuit solver (KVL/KCL) |
| `topology_extractor.py` | Extracts circuit topology from detected resistors |
| `evaluate.py` | Full evaluation — generates report and plots |
| `resistor_prediction.ipynb` | Main notebook — data, training, demo, evaluation |

## Setup

\`\`\`bash
pip install -q "numpy<2" roboflow ultralytics kagglehub python-dotenv
\`\`\`

Set your Roboflow API key in '.env':

\`\`\`
ROBOFLOW_API_KEY=your_key_here
\`\`\`

\`.env\` is gitignored and never committed.

## Models

Weights live in \`models/\` and are committed directly (all under 100 MB):

| File | Description |
|------|-------------|
| \`models/stage1_best.pt\` | YOLO11s body detector — mAP50=0.9895 |
| \`models/stage2_best.pth\` | EfficientNet-B0 classifier — top-1=6.8% (broken; see report) |
| \`models/stage2_class_map.json\` | 54-class index map for Stage 2 |
| \`models/stanley_band_detector.pt\` | YOLO band color detector — works on close-up photos |

## Running the Notebook

Open `resistor_prediction.ipynb` in Jupyter:

```bash
jupyter notebook resistor_prediction.ipynb
```

The notebook is divided into sections. Most of the early cells download datasets and train models — **you do not need to rerun these** since the trained weights are already saved in `models/`. Rerunning may take several hours and requires a Roboflow API key and a CUDA-capable GPU.

**What to skip:**
- Cells under **"Downloading data sets"** — downloads ~1GB of data from Roboflow and Kaggle. Skip unless you want to rebuild the datasets from scratch.
- Cells under **"Stage 1 — Body Detection"** (training cell only) — retrains YOLO11s.
- Cells under **"Stage 2 — Value Classification"** (training cell only) — retrains EfficientNet-B0.

**What to run:**
- **"Full Pipeline Demo"** — loads the saved models and runs the band detector on close up resistor photos.
- **"Evaluation"** — runs `evaluate.py` and displays the confusion matrix, calibration curve, and uncertainty plots.

## Running Evaluation

\`\`\`bash
python evaluate.py
\`\`\`

Generates \`evaluation_report.md\` and three plots: confusion matrix, calibration curve, uncertainty analysis.

## Key Results

| Component | Metric | Value |
|-----------|--------|-------|
| Stage 1 Body Detector | mAP50 | 0.9895 |
| Stage 1 Body Detector | Precision / Recall | 0.9616 / 0.9847 |
| Stage 2 Classifier | top-1 accuracy | 6.8% (broken — bad training crops) |
| Band Detector | Close-up demo | 8/8 images → plausible values |
| Circuit Solver | Topology tests | 4/5 pass |

## Key Finding

On breadboard photos, Stage 1 crops are ~18×10 px — too small to read color bands. The band detector works correctly on close-up single-resistor photos. Each component is demonstrated working individually; the resolution bottleneck prevents full end-to-end success on real breadboard images.