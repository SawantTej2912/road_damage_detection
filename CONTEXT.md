# CONTEXT — Road Damage Detection (portfolio)

**Author:** Tejas Sawant  
**Repo:** https://github.com/SawantTej2912/road_damage_detection  
**Last updated:** 2026-12-14  

This is the **only** project context file. Use it as the full story from data setup through frozen test and portfolio packaging.

---

## 0. One-screen summary

| Item | Value |
|------|--------|
| Task | Detect D00 / D10 / D20 / D40 on official **RDD2022** |
| Research question | From YOLO11n, which single change helps most per cost: **P2 head**, **neck attention**, or **800 px input**? |
| Answer | **800 px** (val mAP@0.5 **0.534**). P2 and attention lost to the control. Combined P2+attention **cancelled** (no artifacts). |
| Frozen test | **0.530** mAP@0.5 after validation-only selection |
| Conf lock | **0.05** (chosen on validation; never tuned on test) |
| Efficiency | 2.61M params · 6.57 GFLOPs · **9.91 ms** T4 (frozen eval) |
| Weak class | **D40** potholes |
| Do not claim | Multi-seed, country-held-out OOD, bootstrap CIs, CPU/ONNX, deployment readiness |

---

## 1. Goal and classes

Build a **lightweight** detector that fits a Kaggle **Tesla T4**, with a fair protocol: shared splits, validation-only selection, one-shot test.

| Id | Label | Meaning |
|---:|-------|---------|
| 0 | D00 | Longitudinal crack |
| 1 | D10 | Transverse crack |
| 2 | D20 | Alligator crack |
| 3 | D40 | Pothole |

**Data source:** official RDD2022 / CRDDC (Figshare). Not the synthetic fixture under `data/fixture/` (fixture = unit tests only; never cite fixture metrics as RDD performance).

---

## 2. Timeline (start → end)

### Phase A — Data pipeline
1. Download official RDD2022 (Figshare fallback when S3 403’d).  
2. Audit countries, boxes, unsupported labels, duplicates.  
3. Exclude **China_Drone** (aerial view ≠ road-level).  
4. VOC XML → YOLO labels; keep **negatives** (empty label files).  
5. Grouped **70/15/15** split `grouped_70_15_15_seed6845` with MD5 + pHash leakage control.  
6. Leakage report: **PASSED** (`dataset_hash` `a9bad058971ade44`).

**Modeling set:** 35,984 images · 51,938 boxes · ~39% negatives · 6 countries.  
**Split sizes:** 25,355 train / 5,163 val / 5,018 test.

### Phase B — Baselines (matched recipe)
- **YOLOv8n @640** → val mAP@0.5 **0.516**  
- **YOLO11n @640** → val mAP@0.5 **0.524** (control)  

Recipe (official runs): Ultralytics, COCO-pretrained, AMP, T4, **50 epochs**, seed **0**, patience ~20, batch 16–32. Checkpoint = best **val** mAP@0.5.

### Phase C — Single-factor ablations (Week 5)
| Experiment | Val mAP@0.5 | Notes |
|------------|------------:|-------|
| YOLO11n + P2 @640 | 0.503 | worse + costlier |
| YOLO11n + attention @640 | 0.501 | worse + costlier |
| **YOLO11n @800** | **0.534** | **SELECTED** |
| Combined P2+attn @800 | — | Kaggle job cancelled |

Selection rule: highest validation mAP@0.5 among completed seed-0 runs. **Test not used.**

### Phase D — Freeze + conf lock + one-shot test
1. Lock selected checkpoint: `yolo11n_800`.  
2. Sweep confidence on **validation** → lock **0.05** (max F1, then precision).  
   - YAML leftover `confidence_threshold: 0.25` is **not** the lock.  
   - `conf_for_map: 0.001` is only for Ultralytics mAP computation.  
3. Run internal test **once** → test mAP@0.5 **0.530**.  
4. Package error sample + efficiency under official week-6 artifacts.

### Phase E — Demo, report, portfolio
- Streamlit demo: `./run_demo.sh`  
- Deck: `presentation/DATA255_Week7_Road_Damage_Detection.pptx`  
- Report: `report/report.tex` + `report/report_assets/`  
- This repo is the **solo portfolio** publish of the completed project.

---

## 3. Full result tables

### Validation comparison (seed 0)

| Model | Size | mAP50 | mAP50:95 | Params (M) | D40 AP50 |
|-------|-----:|------:|---------:|-----------:|---------:|
| YOLOv8n | 640 | 0.516 | 0.265 | 3.00 | — |
| YOLO11n | 640 | 0.524 | 0.268 | 2.62 | — |
| YOLO11n + P2 | 640 | 0.503 | 0.258 | 2.67 | 0.395 |
| YOLO11n + attention | 640 | 0.501 | 0.254 | 2.62 | 0.393 |
| **YOLO11n** | **800** | **0.534** | **0.273** | **2.61** | **0.430** |

### Frozen eval (selected YOLO11n@800, conf 0.05)

| Split | mAP50 | mAP50:95 | P | R | F1 | Small AP50 | D40 AP50 |
|-------|------:|---------:|--:|--:|--:|-----------:|---------:|
| Validation | 0.534 | 0.273 | 0.595 | 0.499 | 0.543 | 0.287 | 0.430 |
| **Test** | **0.530** | 0.269 | 0.585 | 0.503 | 0.541 | 0.290 | 0.415 |

### Per-class AP@0.5 (selected)

| Class | Val | Test |
|-------|----:|-----:|
| D00 | 0.546 | 0.533 |
| D10 | 0.506 | 0.527 |
| D20 | 0.655 | 0.645 |
| D40 | 0.430 | 0.415 |

### Latency (do not mix)

| Number | Meaning |
|-------:|---------|
| **9.91 ms** | Frozen Week-6 final-eval benchmark (official quote) |
| **10.57 ms** | Week-5 ablation training-run timer (same model family, earlier log) |

Hardware for official numbers: Kaggle T4 · 10 warmup + 50 timed GPU iters. Not end-to-end camera latency; no CPU/ONNX.

---

## 4. Error / country notes

- Error audits use **2k-image samples** (val/test) at locked conf — not a replacement for full-split mAP.  
- Common failures: small D40 / thin cracks (FN), textured pavement FPs at conf 0.05, multi-damage scenes.  
- Country table is a **head-sample proxy**, not country-held-out OOD. Norway / US may be missing from that sample.

---

## 5. Limitations (say these plainly)

1. **Seed 0 only** — no multi-seed spread.  
2. **50 epochs** vs earlier 100-epoch sketch.  
3. Split is leakage-controlled but **not** country-held-out.  
4. No bootstrap CIs.  
5. No CPU / ONNX latency.  
6. Academic prototype — **not** deployment-ready.

---

## 6. Repo map

```text
CONTEXT.md                 ← you are here (single source of truth)
README.md                  ← portfolio landing page
report/                    ← LaTeX + Overleaf assets
presentation/              ← deck + figures_official/
configs/                   ← experiment + final_evaluation_official.yaml
scripts/ · src/            ← pipeline, train, eval
dashboard/ · run_demo.sh   ← Streamlit demo
docs/                      ← detailed week reports / protocols
docs/AUTHOR.md             ← Tejas Sawant
docs/AI_use.md             ← AI assistance disclosure
docs/final_official_results.md
docs/week5_model_selection_decision.md
```

Raw RDD2022 images and `*.pt` weights are **gitignored**. Download data separately; never commit secrets (`.kaggle_api_token`, `.env`).

---

## 7. Hard rules for anyone continuing this work

1. Cite **official RDD2022** metrics only — never fixture zeros as real performance.  
2. Selection + conf lock on **validation only**.  
3. Test is **one-shot** after freeze — no shopping.  
4. Always label numbers as **validation** or **test**.  
5. Do not invent combined@800 / seed 1–2 / OOD / ONNX results.  
6. This portfolio has **no teammate contribution split** — single author attribution.

---

## 8. Combined follow-up (portfolio)

Re-running cancelled experiment **`combined_800`** (P2 + attention @ 800, seed 0, 50 epochs, batch 8) on Kaggle T4.

- Kernel: https://www.kaggle.com/code/tejassawant291201/rdd2022-w5-combined-800
- Script: `kaggle/rdd2022-w5-combined-800.py`
- Status: launched 2026-12-14 — check Kaggle for RUNNING/COMPLETE; pull `metrics.json` when done

## 8. Quick commands

```bash
git clone https://github.com/SawantTej2912/road_damage_detection.git
cd road_damage_detection
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
./run_demo.sh
```

More detail lives in `docs/` if you need week-by-week archaeology; **start here** for anything that must stay consistent with the published story.
