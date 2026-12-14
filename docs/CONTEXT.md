# Project context — road damage detection (portfolio)

**Last updated:** 2026-12-14  
**Author:** Tejas Sawant  
**Repo:** https://github.com/SawantTej2912/road_damage_detection  

**Selected model:** YOLO11n @ 800 (`yolo11n_800`)  
**Headline:** val mAP@0.5 **0.534** · frozen test mAP@0.5 **0.530** · conf lock **0.05** (validation only)

Authoritative write-ups: `docs/final_official_results.md`, `docs/week5_model_selection_decision.md`, `docs/official_progress_report.md`.  
Do **not** invent metrics. Do **not** cite synthetic-fixture `figures/final/` / `tables/final/` as RDD2022 performance. Always label **Validation** vs **Test**.

---

## 1. Goal

Detect four road-damage classes in multi-country roadway images with a lightweight YOLO detector suitable for modest GPUs (Kaggle T4):

| Class id | Label | Meaning |
|---:|---|---|
| 0 | D00 | Longitudinal crack |
| 1 | D10 | Transverse crack |
| 2 | D20 | Alligator crack |
| 3 | D40 | Pothole (rarest / weakest class) |

**Data:** official RDD2022 (CRDDC2022), not the synthetic fixture.  
**Research question (single-factor):** From YOLO11n, which change best improves accuracy per cost — P2 head, neck attention, or 800 px input? → **800 px won**; P2 and attention did not help.

---

## 2. Status

| Area | Status | Notes |
|---|---|---|
| Official dataset pipeline | Done | VOC→YOLO, grouped split, pHash purge, leakage PASSED |
| YOLOv8n @640 baseline | Done | val mAP@0.5 = 0.516 |
| YOLO11n @640 baseline | Done | val mAP@0.5 = 0.524 (control) |
| Ablations (P2 / attn / 800) | Done | **800 selected**; P2/attn worse |
| Combined @800 | Cancelled | No artifacts |
| Model selection lock | Done | validation-only |
| Conf lock + frozen test | Done | conf **0.05**; test mAP@0.5 **0.530** |
| Error / country sample | Done | 2k-image audits (not full census / not OOD) |
| Streamlit demo | Ready | `./run_demo.sh` |
| Presentation + report | Ready | `presentation/`, `report/report.tex` |

**Optional follow-ups (not required for this snapshot):** multi-seed runs, combined@800 retrain, full country census, baseline test re-eval.

---

## 3. Dataset snapshot

| Item | Value |
|---|---|
| Modeling images | 35,984 (China_Drone excluded) |
| Boxes | 51,938 · negatives ~39% |
| Countries | 6 road-level folders |
| Split | `grouped_70_15_15_seed6845` |
| Train / Val / Test | 25,355 / 5,163 / 5,018 |
| Leakage | PASSED |
| `dataset_hash` | `a9bad058971ade44` |

---

## 4. Training recipe (matched comparison)

- Ultralytics YOLO, AMP, Kaggle **Tesla T4**
- **50 epochs** · patience **20** · seed **0**
- Batch **32** (ablations often **16** for VRAM)
- imgsz **640** (baselines / P2 / attention) or **800** (selected)
- Checkpoint = best **validation** mAP@0.5
- Shortened vs an earlier 100-epoch plan — documented in reports

---

## 5. Results

### Selection (validation only)

| Model | Val mAP@0.5 | Val mAP@0.5:0.95 | Params | T4 lat (ablation log) | Verdict |
|---|---:|---:|---:|---:|---|
| YOLOv8n @640 | 0.516 | 0.265 | ~3.0M | — | baseline |
| YOLO11n @640 | 0.524 | 0.268 | 2.62M | 9.31 ms | control |
| P2 @640 | 0.503 | 0.258 | 2.67M | 14.18 ms | worse |
| Attention @640 | 0.501 | 0.254 | 2.62M | 12.03 ms | worse |
| **YOLO11n @800** | **0.534** | **0.273** | **2.61M** | **10.57 ms** | **SELECTED** |
| Combined @800 | — | — | — | — | cancelled |

### Frozen final eval (selected)

| Split | mAP@0.5 | mAP@0.5:0.95 | P | R | D40 AP50 |
|---|---:|---:|---:|---:|---:|
| Validation | 0.534 | 0.273 | 0.595 | 0.499 | 0.430 |
| **Test** | **0.530** | **0.269** | **0.585** | **0.503** | **0.415** |

- Conf locked on val: **0.05**
- Val→test gap: **−0.004**
- Official frozen-eval T4 latency: **9.91 ms** (Week 5 ablation log had 10.57 ms — different run)

### Per-class AP@0.5 (selected)

| Class | Val | Test |
|---|---:|---:|
| D00 | 0.546 | 0.533 |
| D10 | 0.506 | 0.527 |
| D20 | 0.655 | 0.645 |
| D40 | 0.430 | 0.415 |

---

## 6. Key paths

| Asset | Path |
|---|---|
| README | `README.md` |
| Report LaTeX + figures | `report/` |
| Deck | `presentation/DATA255_Week7_Road_Damage_Detection.pptx` |
| Figure pack | `presentation/figures_official/` |
| Final results | `docs/final_official_results.md` |
| Demo | `./run_demo.sh` |
| LLM resume | `docs/LLM_HANDOFF.md` |

---

## 7. Hard rules

1. Official RDD2022 only for claimed performance — never fixture metrics.  
2. Selection and confidence locking on **validation only**.  
3. Held-out **test** evaluated **once**; no retuning after test.  
4. Label every number as validation or test.  
5. Do not invent cancelled / Pending results (especially combined@800).  
6. Call out D40 weakness, single seed, and shortened epoch budget in limitations.  
7. Do not claim country-held-out OOD, bootstrap CIs, CPU/ONNX latency, or deployment readiness.
