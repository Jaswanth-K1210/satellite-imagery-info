# Satellite Image Quality Scorer + Structured Land Use Extractor

A two-stage pipeline that takes raw satellite tiles and:
1. **Scores image quality** (cloud cover, haze, sensor noise, low resolution).
2. **Extracts structured metadata** (land use type, urban/rural, water body presence, vegetation index estimate).

---

## The Problem

Raw satellite imagery is often unusable for downstream analysis due to cloud cover, atmospheric haze, or sensor artifacts. Before any geospatial model can run, images need to be triaged for quality. After passing quality checks, structured metadata needs to be extracted automatically from each tile — land use category, presence of water, vegetation density, and urban density score.

## Architecture Pipeline

### Stage 1 — Quality Detection
We train a binary + multi-class classifier on satellite tiles to predict labels: `clean`, `cloudy`, `hazy`, `noisy`.
* **Backbone:** EfficientNet-B0 or a lightweight ResNet-18.
* **Augmentations:** Highly augmented using `albumentations` (Gaussian blur, brightness jitter, synthetic cloud overlays using white noise masks).
* **Tracking:** All experiments are logged in Weights & Biases (W&B).
* **Metrics:** Precision, recall, F1 per class, and a confusion matrix.

### Stage 2 — Structured Extraction
Given a quality-passed tile, extract structured fields:
* `land_use`: (urban / agriculture / forest / water / barren) 
* `has_water`: (bool)
* `vegetation_density`: (low / medium / high)
* `urban_score`: (0.0 to 1.0 float)

**Approach:** Fine-tune a small Vision-Language Model (VLM) — like Florence-2 or LLaVA-1.5-7B — using LoRA (via HuggingFace PEFT) on a small labeled set. The output is a clean JSON object per tile.

## Data Sources & Pipeline
* **Data Sources Execution:**
    * **Stage 2 (Land Use):** Built upon **EuroSAT**, loaded efficiently via Hugging Face `datasets`.
    * **Stage 1 (Quality Detection):** Leveraging **Sentinel-2 via Copernicus**, using metadata heuristic (cloud coverage percentage) to auto-label thousands of tiles as `clean` vs `cloudy`. This provides weak supervision without requiring manual labeling.
* **Pipeline (`data_pipeline.py`):** Autonomously downloads tiles from public sources, applies quality labels, splits into train/val/test, and maps them to a structured folder with a manifest CSV.

## Deliverables
* A robust data processing and curation pipeline.
* Reproducible `train.py` and `infer.py` routines.
* A complete Weights & Biases report comparing different experiments.
* **Interactive App:** A Gradio application (`app.py`) allowing users to upload a satellite tile to instantly see its quality verdict and extracted structured JSON metadata.

---

## Technical Stack
- **Deep Learning Framework:** PyTorch, Hugging Face `transformers`, `peft` (LoRA)
- **Computer Vision:** `albumentations`, OpenCV
- **MLOps / Tracking:** Weights & Biases (W&B)
- **Frontend / Demo:** Gradio
- **Data sources:** EuroSAT, Sentinel-2 (Copernicus)

## Getting Started

*(More installation and execution details will be documented here as development proceeds)*
