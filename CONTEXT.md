# CONTEXT — Road Damage Detection (portfolio)

**Author:** Tejas Sawant  
**Repo:** https://github.com/SawantTej2912/road_damage_detection  
**Last updated:** 2026-12-20  
**Live demo:** https://huggingface.co/spaces/SawantTej/road-damage-detection (in-browser, §10) · **Weights:** https://huggingface.co/SawantTej/road-damage-yolo  

This is the **only** project context file. Use it as the full story from data setup through frozen test and portfolio packaging.

---

## 0. One-screen summary

| Item | Value |
|------|--------|
| Task | Detect D00 / D10 / D20 / D40 on official **RDD2022** |
| Research question | From YOLO11n, which single change helps most per cost: **P2 head**, **neck attention**, or **800 px input**? |
| Answer | **800 px** (val mAP@0.5 **0.534**). P2 and attention lost to the control. Combined P2+attention@800 (portfolio re-run) reached val **0.479**: worse than every single-factor run, at about 2× GFLOPs and 2.4× latency. A later model swap, **YOLO26n@800**, reached val **0.562** at similar cost; YOLO26n@640 reached 0.536 (post-freeze, validation-only; §8b). |
| Frozen test | **0.530** mAP@0.5 after validation-only selection |
| Conf lock | **0.05** (chosen on validation; never tuned on test) |
| Efficiency | 2.61M params · 6.57 GFLOPs · **9.91 ms** T4 (frozen eval) |
| Weak class | **D40** potholes |
| Do not claim | Multi-seed, country-held-out OOD, bootstrap CIs, a CPU/ONNX benchmark beyond the browser demo timing (§10), deployment readiness |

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
| Combined P2+attn @800 | 0.479 | worse + costliest; cancelled in the course, re-run later for the portfolio (§8a) |
| YOLO26n @800 (model swap) | 0.562 | post-freeze portfolio follow-up, not a course candidate (§8b) |
| YOLO26n @640 (model swap) | 0.536 | post-freeze portfolio follow-up, not a course candidate (§8b) |

Selection rule: highest validation mAP@0.5 among completed seed-0 runs. **Test not used.** The combined re-run finished after the freeze and would not have changed the selection. YOLO26n@800 also came after the freeze. It is better on validation, but it was never a candidate, so the selection and the frozen test stay as they are.

### Phase D — Freeze + conf lock + one-shot test
1. Lock selected checkpoint: `yolo11n_800`.  
2. Sweep confidence on **validation** → lock **0.05** (max F1, then precision).  
   - YAML leftover `confidence_threshold: 0.25` is **not** the lock.  
   - `conf_for_map: 0.001` is only for Ultralytics mAP computation.  
3. Run internal test **once** → test mAP@0.5 **0.530**.  
4. Package error sample + efficiency under official week-6 artifacts.

### Phase E — Demo, report, portfolio
- Live in-browser demo (Hugging Face Space, ONNX Runtime Web): §10  
- Local Streamlit dashboard: `./run_demo.sh` (setup in §9)  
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
| YOLO11n + P2 + attention | 800 | 0.479 | 0.243 | 2.68 | not logged |
| YOLO26n (post-freeze) | 640 | 0.536 | 0.274 | 2.57 | 0.437 |
| YOLO26n (post-freeze) | 800 | 0.562 | 0.290 | 2.57 | 0.470 |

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
| **~230 ms** | Browser demo only: ONNX Runtime Web 1.31.1, WebAssembly, 1 thread, Chrome on an Apple M4; `session.run` time, median of warm runs on 6 example images (§10). Not a benchmark |

Hardware for official numbers: Kaggle T4 · 10 warmup + 50 timed GPU iters. Not end-to-end camera latency. The only CPU/ONNX number is the browser demo timing above.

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
5. No CPU / ONNX benchmark; the browser demo timing (§10) is one machine, one thread, 6 images.  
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
docs/                      ← protocols, dataset card, decisions, known issues
docs/archive/              ← week-by-week working notes (contain fixture numbers; do not cite)
figures/readme/            ← README hero + model chart (scripts/make_readme_hero.py, make_readme_figures.py)
figures/archive/           ← legacy Week 4–6 figures, mostly fixture-based (do not cite)
.github/workflows/         ← CI: pytest on every push
LICENSE                    ← AGPL-3.0 (matches Ultralytics; same for the HF weights and Space)
space/                     ← in-browser demo deployed as the HF Space (§10); space/models/ is gitignored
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
5. Do not invent seed 1–2 / OOD results, or ONNX numbers beyond §10. Combined@800 (0.479), YOLO26n@800 (0.562) and YOLO26n@640 (0.536) exist as **validation-only**, post-freeze follow-ups; none was tested or selected. Do not present YOLO26n as the selected model or quote a test number for it.  
6. This portfolio has **no teammate contribution split** — single author attribution.

---

## 8. Post-freeze follow-ups (portfolio)

### 8a. Combined P2 + attention @800

The `combined_800` run (P2 + attention @ 800, seed 0, 50 epochs, T4) was cancelled during the course. It was re-run afterwards for the portfolio. **Validation only**, after the freeze; the test split was never used.

| Model | Val mAP@0.5 | mAP@0.5:0.95 | Params | GFLOPs* | Latency* (T4) |
|---|---:|---:|---:|---:|---:|
| YOLO11n @800 (selected) | **0.534** | 0.273 | 2.62M | 6.67 | 10.57 ms |
| YOLO11n + P2 + attention @800 | 0.479 | 0.243 | 2.68M | 14.61 | 25.23 ms |

\* Week 5 training-run profiler for both rows (not the 9.91 ms frozen benchmark).

**Reading:** combining the two architecture changes that each lost at 640 did not recover accuracy at 800 px. It scored 0.055 below YOLO11n@800 and 0.045 below the 640 control, with about 2.2× the GFLOPs and 2.4× the latency. The single-factor answer stands: resolution helps; P2 and attention do not, alone or together.

**Disclose with the number:**
- Trained in three resumed Kaggle T4 sessions, about 23.6 h in total.
- Physical batch 4, because Ultralytics auto-halved it after an epoch-1 OOM. Other runs used 16; all accumulate to an effective batch of 64.
- Per-class AP not logged; Ultralytics 8.4.240 vs 8.4.234.

Provenance: `results/week5_official_outputs/combined_800/seed_0/README.md`.

### 8b. YOLO26n @800 and @640 (model swap)

Same recipe as the selected YOLO11n@800 (800 px, batch 16, 50 epochs, seed 0, optimizer=auto → MuSGD, same augmentation); only the model changes to COCO-pretrained YOLO26n. One T4 session on 2026-12-17. **Validation only**, after the freeze; the test split was never used.

| Validation | YOLO11n @800 (selected) | YOLO26n @800 |
|---|---:|---:|
| mAP@0.5 | 0.534 | **0.562** |
| mAP@0.5:0.95 | 0.273 | **0.290** |
| Precision / Recall | 0.595 / 0.499 | **0.614 / 0.528** |
| AP@0.5 D00 / D10 / D20 / D40 | 0.546 / 0.506 / 0.655 / 0.430 | **0.567 / 0.535 / 0.675 / 0.470** |
| Params / GFLOPs @640* | 2.62M / 6.67 | 2.57M / 6.24 |
| Latency* (T4) | 10.57 ms | 10.68 ms |

\* Week 5 training-run profiler for both rows (not the 9.91 ms frozen benchmark). The profiler's GFLOPs come from `model.info()`, which reports them at a 640 px input for every run, whatever the training size.

**Reading:** a newer nano model at the same resolution and cost gave the largest gain in the project (+0.028 mAP@0.5), and the biggest per-class gain is on the weak D40 class (+0.040). It led YOLO11n@800 at every epoch (by 0.03–0.05 from epoch 5 on, narrowing to about 0.03 by epoch 50). Changing the model family helped more than adding modules (P2, attention) to YOLO11n.

**Disclose with the number:**
- Seed 0 only; validation only. No test number exists for YOLO26n, and the official course result stays YOLO11n@800 (test 0.530).
- Ultralytics 8.4.244 (selected run: 8.4.234). Trained on a Kaggle T4.
- It gained only 0.005 over its last 10 epochs (other runs gained 0.010–0.014), so longer training is likely to help less than it would for YOLO11n.

Provenance: `results/week5_official_outputs/yolo26n_800/seed_0/README.md`.

**Model × resolution grid** (validation mAP@0.5, seed 0). YOLO26n@640 uses the same recipe as YOLO26n@800 except imgsz (one T4 session, 2026-12-17):

| | 640 px | 800 px | 800 − 640 |
|---|---:|---:|---:|
| YOLO11n | 0.524 | 0.534 | +0.010 |
| YOLO26n | 0.536 | 0.562 | +0.026 |
| YOLO26n − YOLO11n | +0.012 | +0.028 | |

- 800 px helps YOLO26n too, and by more than it helps YOLO11n. YOLO26n@800 led YOLO26n@640 at every epoch from epoch 5 on.
- The model swap also helps more at 800 px than at 640. The best combination is the newer model at the higher resolution.
- YOLO26n@640 (0.536; mAP@0.5:0.95 0.274; D40 0.437) roughly matches the selected YOLO11n@800 at a smaller input size.
- Disclose: the YOLO11n@640 control trained at batch 32 and patience 20; the other three cells used batch 16 and patience 30. All runs accumulate to an effective batch of 64, and no run stopped early. Seed 0 only, so treat the +0.010 vs +0.026 difference as indicative.

Provenance: `results/week5_official_outputs/yolo26n_640/seed_0/README.md`.

## 9. Setup and quick commands

```bash
git clone https://github.com/SawantTej2912/road_damage_detection.git
cd road_damage_detection
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-lock.txt -r requirements.txt   # lock = exact versions of the verified environment
python -m pytest -q tests                                  # 29 pass, 2 skip (legacy fixture not present)
./run_demo.sh                                              # Streamlit on http://localhost:8501
```

- `run_demo.sh` uses `.venv/` in the repo root by default; set `RDD_DEMO_VENV` to point at another environment.
- `requirements-lock.txt` pins the training stack (torch 2.15.0, ultralytics 8.4.219, numpy 1.26.4). It does not cover the demo, so `requirements.txt` pins `pyarrow<24`: pyarrow 24+ needs NumPy 2 and breaks the demo's tables (Dataset explorer, Results, Pipeline status).
- Verified on macOS (Python 3.13, Apple MPS) on 2026-12-20: tests pass, all five checkpoints below load and predict, and all five demo pages render.

### What is not in git

| Item | Where it lives | Notes |
|---|---|---|
| RDD2022 images / labels | Kaggle (training and eval ran there) | `data/` holds only the split CSVs; get the raw data from Figshare (§1) to retrain or re-evaluate locally |
| Checkpoints (`*.pt`) | Hugging Face Hub [`SawantTej/road-damage-yolo`](https://huggingface.co/SawantTej/road-damage-yolo) (`yolo11n_800`, `yolo26n_800`, `yolo26n_640`, `yolo11n_attention_640`, `yolo11n_p2_attention_800`) and the author's machine, at `results/week5_official_outputs/<run>/seed_0/train/weights/` | Present: `yolo11n_800` (selected; `best.pt`), `yolo11n_attention_640`, `combined_800`, `yolo26n_800`, `yolo26n_640`. Missing: `yolo11n_p2_640` and the Week 3/4 baselines (YOLOv8n, YOLO11n @640); recover them from the Kaggle run outputs if needed |
| `yolo11n_attention_640_seed0.zip` | Author's machine, `results/week5_official_outputs/yolo11n_attention_640/` | Original Kaggle output bundle (results + weights) |
| Raw Kaggle session logs | Author's machine, `results/week5_official_outputs/<run>/seed_0/**/kaggle*_log.txt.gz` (gitignored) | Full stdout of the combined_800 and YOLO26n sessions; the metrics are already in each run's `results.csv` / `metrics.json` |
| Course submission PDFs | Author's machine, `report/course_submission/` (gitignored) | Final report and presentation as submitted for the course |

The demo finds checkpoints under `results/week5_official_outputs/` on its own; with none present it still shows the packaged metrics.

---

## 10. Live demo and published weights

- **Demo:** https://huggingface.co/spaces/SawantTej/road-damage-detection, a *static* Space (`space/`: one `index.html`, 7 RDD2022 test-split example images, 3 ONNX models). The model runs in the visitor's browser with ONNX Runtime Web 1.31.1 (WebAssembly), so photos are never uploaded. Free Hugging Face hosting no longer runs Python (Gradio/Docker) Spaces, so the demo is static by design.
- **Models in the demo:** YOLO11n @800 (selected, default), YOLO26n @800 and YOLO26n @640, exported by `scripts/export_onnx.py` with NMS built in: output `[1, 1000, 6]` (x1, y1, x2, y2, score, class), scores ≥ 0.05, so the confidence slider only re-filters and never re-runs the model.
- **Verified 2026-12-20:** in headless Chrome against the live site, all 21 runs (3 models × 7 examples) match Python ONNX Runtime on count and class, with scores within 0.03 (two near-tied scores swap order once). Python ONNX matches the PyTorch checkpoints exactly. Uploads, non-square images, phone width, dark mode and unreadable files were checked too.
- **Gotcha:** export YOLO26n with Ultralytics **8.4.244** (its training version). 8.4.219 from `requirements-lock.txt` exports a YOLO26n graph whose scores do not match the checkpoint.
- **Weights:** https://huggingface.co/SawantTej/road-damage-yolo holds the `.pt` checkpoints, the three `.onnx` files and a model card (AGPL-3.0, because the weights come from Ultralytics).
- **Updating the demo:** `hf upload SawantTej/road-damage-detection space . --repo-type space`. Example images are served from the HF file CDN, so `index.html` loads them with `crossOrigin = "anonymous"`; without it the canvas is tainted and inference fails.

---

More detail lives in `docs/` if you need week-by-week archaeology; **start here** for anything that must stay consistent with the published story.
