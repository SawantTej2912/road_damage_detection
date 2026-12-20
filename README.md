# Road Damage Detection with Lightweight YOLO

[![tests](https://github.com/SawantTej2912/road_damage_detection/actions/workflows/tests.yml/badge.svg)](https://github.com/SawantTej2912/road_damage_detection/actions/workflows/tests.yml)
[![License: AGPL-3.0](https://img.shields.io/badge/license-AGPL--3.0-blue.svg)](LICENSE)
[![Live demo](https://img.shields.io/badge/live%20demo-Hugging%20Face-ffcc4d)](https://huggingface.co/spaces/SawantTej/road-damage-detection)
[![Weights](https://img.shields.io/badge/weights-Hugging%20Face-ffcc4d)](https://huggingface.co/SawantTej/road-damage-yolo)

Detect cracks and potholes on the official **RDD2022** dataset using small YOLO detectors, with a strict **validation-only** model selection rule and a **one-shot frozen test** evaluation.

![Predictions of the selected YOLO11n @800 model on held-out test images from China, Japan, India and the Czech Republic](figures/readme/predictions_hero.jpg)

<sub>Selected model (YOLO11n @800) on held-out **test** images it never saw during training or selection. Boxes shown at confidence ≥ 0.25 for readability (metrics use the validation-locked 0.05). Images: RDD2022, CC BY 4.0.</sub>

**▶ [Try it live](https://huggingface.co/spaces/SawantTej/road-damage-detection)**: upload a road photo or pick an example. The model runs in your browser with ONNX Runtime Web (about 230 ms per image for YOLO11n @800 on a laptop CPU), so photos never leave your device.

**Author:** Tejas Sawant  
**Stack:** Python, PyTorch, Ultralytics YOLO, ONNX Runtime Web, Streamlit, Kaggle T4

---

## Highlights

| Item | Result |
|------|--------|
| Selected model | YOLO11n @ 800 px |
| Validation mAP@0.5 | **0.534** |
| Frozen test mAP@0.5 | **0.530** |
| Confidence (locked on val) | **0.05** |
| Params / GFLOPs | 2.61M / 6.57 |
| T4 GPU latency (frozen eval) | **9.91 ms** |
| In-browser latency (ONNX, WebAssembly, 1 thread, Apple M4) | ~230 ms |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/readme/model_comparison_dark.png">
  <img alt="Validation mAP@0.5 for every seed-0 run. YOLO26n @800 0.562, YOLO26n @640 0.536, YOLO11n @800 (selected) 0.534, YOLO11n @640 control 0.524, YOLOv8n @640 0.516, YOLO11n + P2 @640 0.503, YOLO11n + attention @640 0.501, YOLO11n + P2 + attention @800 0.479" src="figures/readme/model_comparison_light.png">
</picture>

**Research question:** From a nano YOLO control, which single change helps most for the extra cost — a P2 head, neck attention, or 800 px input?

**Answer under this protocol:** raising input resolution to 800 px. P2 and attention did not beat the YOLO11n@640 control. A later combined P2+attention@800 run reached val mAP@0.5 0.479, below every single-factor run at about twice the compute. That run is validation-only and came after the frozen test (see `CONTEXT.md` §8a).

**Post-freeze follow-up:** swapping the model to YOLO26n at the same 800 px and recipe reached val mAP@0.5 **0.562** (vs 0.534), with D40 AP@0.5 0.470 (vs 0.430), at similar params, GFLOPs and latency. YOLO26n@640 reached 0.536, so 800 px helps YOLO26n too (+0.026, versus +0.010 for YOLO11n). These runs are validation-only, seed 0, and were never run on the test split; the course result above is unchanged (`CONTEXT.md` §8b).

---

## What’s in this repo

- Official RDD2022 VOC → YOLO conversion, grouped 70/15/15 split, pHash leakage checks
- YOLOv8n / YOLO11n baselines and Week 5 single-factor ablations
- Frozen evaluation script + Streamlit demo (`./run_demo.sh`)
- Presentation figures, report LaTeX (`report/`), and result tables

Raw images and large checkpoints are **not** committed. Download RDD2022 yourself (see below).

---

## Dataset

- Source: [RDD2022 / CRDDC](https://github.com/sekilab/RoadDamageDetector) · Figshare [10.6084/m9.figshare.21431547](https://doi.org/10.6084/m9.figshare.21431547)
- Classes: D00, D10, D20, D40 (China_Drone excluded)
- Split: `grouped_70_15_15_seed6845` → 25,355 / 5,163 / 5,018 (train / val / test)

Do not redistribute the raw archive beyond the dataset license. Keep data under `data/raw/` and `data/processed/` (gitignored).

---

## Quick start

```bash
git clone https://github.com/SawantTej2912/road_damage_detection.git
cd road_damage_detection
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-lock.txt -r requirements.txt   # exact versions of the verified environment
python -m pytest -q tests

# Streamlit demo on http://localhost:8501 (shows packaged metrics; inference needs a checkpoint
# under results/week5_official_outputs/<run>/seed_0/train/weights/)
./run_demo.sh

# Full data pipeline, after placing RDD2022 under data/raw (or setting RDD2022_ROOT):
# bash scripts/run_official_dataset_pipeline.sh
```

## Repo map

| Path | What it holds |
|---|---|
| [`CONTEXT.md`](CONTEXT.md) | The full story in one file: data, protocol, every result, limitations |
| `src/`, `scripts/`, `configs/` | Dataset conversion and split, training, frozen evaluation |
| `kaggle/` | Kaggle T4 training scripts for the follow-up runs |
| `results/week5_official_outputs/` | Per-run metrics, curves and READMEs (weights are not committed) |
| `space/` | In-browser demo (static Hugging Face Space); models via `scripts/export_onnx.py` |
| `dashboard/`, `run_demo.sh` | Local Streamlit dashboard |
| `report/`, `presentation/` | LaTeX report and slide deck with official figures |
| `docs/` | Protocols, dataset card, decisions; `docs/archive/` holds week-by-week working notes |

More detail: `CONTEXT.md` (full story), `docs/final_official_results.md`, `docs/week5_model_selection_decision.md`, `configs/final_evaluation_official.yaml`.

---

## Protocol (short)

1. Train / ablate with shared settings (50 epochs, seed 0, Kaggle T4 for official runs).
2. Pick the best model on **validation mAP@0.5 only**.
3. Lock confidence on validation (0.05).
4. Evaluate the internal **test** split once — no test-driven tuning.

Limitations called out in the report: single seed, shortened epoch budget vs. an earlier 100-epoch plan, no country-held-out OOD protocol, no bootstrap CIs, no CPU/ONNX benchmark beyond the browser demo timing, not a deployment-ready system.

---

## License / attribution

Code: [AGPL-3.0](LICENSE), matching [Ultralytics](https://github.com/ultralytics/ultralytics), which the training, evaluation and demo code build on. The published weights and the live demo use the same license.  
RDD2022 remains under its own Figshare / CRDDC terms (CC BY 4.0 on the Figshare record).  
YOLO training uses the [Ultralytics](https://docs.ultralytics.com/) stack.
