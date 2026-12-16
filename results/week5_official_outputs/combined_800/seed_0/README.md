# combined_800 (P2 + attention @ 800 px), seed 0: provenance

Portfolio follow-up run, trained after the course selection and frozen test. It is **validation-only**. It did not change the selected model (YOLO11n@800) and never touched the test split.

## Result (validation, Ultralytics final eval of `best.pt` = epoch 50)

| mAP@0.5 | mAP@0.5:0.95 | P | R | F1 | Params | GFLOPs* | Latency* | Peak GPU mem |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.479 | 0.243 | 0.554 | 0.458 | 0.501 | 2.68M | 14.61 | 25.23 ms | 7.9 GB |

\* GFLOPs and latency come from the same training-run profiler as the other Week 5 ablations (`metrics.json`). They are comparable to the 10.57 ms Week 5 number for `yolo11n_800`, not to the 9.91 ms frozen Week 6 benchmark.

## How it was trained

- 50 epochs on a Kaggle Tesla T4, run as three sessions joined with `--resume` (`scripts/train_week5_ablation.py`, `kaggle/rdd2022-w5-combined-800.py`).
  - Ultralytics resume restores weights, optimizer, LR schedule and epoch counter.
  - `train/results.csv` has exactly one row per epoch.

| Session | Kaggle account | Epochs | Stop | Val mAP@0.5 at end |
|---|---|---|---|---:|
| 1 | tejassawant291201 | 1–22 | session time budget | 0.408 |
| 2 | prathmesh0550 (teammate's GPU quota) | 23–33 | session time budget | 0.454 |
| 3 | prathmesh0550 | 34–50 | completed | 0.479 |

- Total training time: about **23.6 h** (10.64 + 5.11 + 7.87 h, from each session's `results.csv`). The `training_duration_sec` field in `metrics.json` (7.91 h) covers the last session only.
- Each session's `RUN_STATUS.json` and `results.csv` are in `sessions/`. Checkpoints (`*.pt`) and raw Kaggle logs stay local.

## Differences from the other Week 5 runs (disclose with the number)

- **Physical batch 4, not 8.** The runner requested batch 8. Ultralytics hit CUDA out-of-memory in epoch 1 and halved the batch automatically. The checkpoint records `batch=4`; the `args.yaml` written before training still says 8.
  - The other ablations trained at batch 16.
  - All runs use `nbs: 64`, so gradients are accumulated to an effective batch of 64 in every run. BatchNorm still sees 4 images per step instead of 16.
- **Per-class AP not logged.** The extra post-training val pass ran out of GPU memory. Headline metrics come from Ultralytics' own final evaluation.
- **Software:** Ultralytics 8.4.240 (others: 8.4.234). torch 2.11.0+cu130 for all runs.
- **Early stopping:** its patience counter restarts at each resume. It never triggered; the best epoch is the last (50).
