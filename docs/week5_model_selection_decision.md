# Week 5 model selection decision (official RDD2022)

**Status:** LOCKED for demo / reporting (2026-12-12)  
**Selection rule:** highest **validation** mAP@0.5 among completed official Week 5
seed-0 runs. Accuracy-per-cost also considered. Test split was **not** used.

**Control:** YOLO11n Week 4 @ 640 (val mAP@0.5 = 0.524).

## Candidates (validation only)

| Experiment | Val mAP@0.5 | Val mAP@0.5:0.95 | Params | GFLOPs | T4 latency (ms) | D40 AP@0.5 | Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| YOLO11n control (Week 4) | 0.524 | 0.268 | 2.62M | ~6.6 | 9.31 | not logged | strong baseline |
| `yolo11n_p2_640` | 0.503 | 0.258 | 2.67M | 10.46 | 14.18 | 0.395 | worse + costlier |
| `yolo11n_attention_640` | 0.501 | 0.254 | 2.62M | 10.72 | 12.03 | 0.393 | worse + costlier |
| **`yolo11n_800`** | **0.534** | **0.273** | **2.62M** | **6.67** | **10.57** | **0.430** | **SELECTED** |
| `combined_800` † | 0.479 | 0.243 | 2.68M | 14.61 | 25.23 | not logged | worse + costliest; post-freeze re-run |
| `yolo26n_640` ‡ | 0.536 | 0.274 | 2.57M | 6.24 | 10.96 | 0.437 | post-freeze follow-up; not a candidate |
| `yolo26n_800` ‡ | 0.562 | 0.290 | 2.57M | 6.24 | 10.68 | 0.470 | post-freeze follow-up; not a candidate |

Artifacts: `results/week5_official_outputs/`.

† `combined_800` was cancelled before the selection was locked. It was re-run on 2026-12-16 for the portfolio, after the freeze and the one-shot test. It is validation-only and played no part in this decision. It trained at physical batch 4 (Ultralytics auto-halved it after an OOM; others used 16; all accumulate to an effective batch of 64) across three resumed Kaggle sessions. Details: `results/week5_official_outputs/combined_800/seed_0/README.md`.

‡ `yolo26n_800` and `yolo26n_640` are model-family swaps trained on 2026-12-17, after the freeze and the one-shot test, with the same recipe as `yolo11n_800` (the 640 run differs only in imgsz). They are validation-only and were not candidates in this decision. `yolo26n_800` beats `yolo11n_800` on validation, but the locked selection and the frozen test result stay as they are. Details: `results/week5_official_outputs/yolo26n_800/seed_0/README.md` and `yolo26n_640/seed_0/README.md`.

Note on the GFLOPs column: the training-run profiler takes GFLOPs from `model.info()`, which reports them at a 640 px input for every row, whatever the training size. That is why `yolo26n_640` and `yolo26n_800` show the same value.

## Final decision

- **Selected experiment:** `yolo11n_800` (YOLO11n @ 800 px input)
- **Checkpoint:** `results/week5_official_outputs/yolo11n_800/seed_0/train/weights/best.pt`
- **Selection metric:** val mAP@0.5 = **0.534** (+0.010 vs YOLO11n@640 control)
- **Rationale:** Only completed single-factor change that beats the control on validation
  mAP@0.5. Also best D40 AP@0.5 (0.430). Params unchanged vs control; GFLOPs similar;
  T4 latency ~10.6 ms. P2 and attention both hurt accuracy and increase compute.
- **Combined model:** Not available at decision time (Kaggle job cancelled with empty outputs).
  The later portfolio re-run reached val mAP@0.5 **0.479**, below every single-factor run, so it
  would not have changed this selection.
- **Later follow-up:** YOLO26n@800 (post-freeze, validation-only) reached val mAP@0.5 **0.562**.
  It was never part of this decision and has no test number; see `CONTEXT.md` §8b.
- **Test used for selection:** false

## Caveats (say in demo)

- Metrics are **validation-only** (optimistic; same split used for checkpoint selection).
- Official held-out **test** mAP@0.5 = **0.530** (see `docs/final_official_results.md`).
- Training budget shortened vs original protocol (50 epochs / matched to Week 3–4).
- Single seed (0).

## Freeze checklist (Week 6 — when compute allows)

- [x] Seed-0 Week 5 single-factor metrics archived
- [x] Final model experiment name written
- [x] `configs/final_evaluation_official.yaml` updated with final model
- [x] `protocol_frozen: true` + one-shot test eval **COMPLETE** (test mAP@0.5 = 0.530)
- [x] Confidence threshold locked on validation only (**0.05**)
