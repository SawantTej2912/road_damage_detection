# yolo26n_640 (YOLO26n @ 640 px), seed 0: provenance

Portfolio follow-up run, trained after the course selection and frozen test. It is **validation-only**. It did not change the selected model (YOLO11n@800) and never touched the test split.

## Result (validation, Ultralytics final eval of `best.pt` = epoch 50)

| mAP@0.5 | mAP@0.5:0.95 | P | R | F1 | Params | GFLOPs (@640)* | Latency* | Peak GPU mem |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.536 | 0.274 | 0.594 | 0.508 | 0.548 | 2.57M | 6.24 | 10.96 ms | 2.5 GB |

Per-class AP@0.5 (validation): D00 0.534 · D10 0.510 · D20 0.661 · D40 0.437.

\* From the same training-run profiler as the other Week 5 runs (`metrics.json`). The profiler's GFLOPs come from `model.info()`, which reports them at a 640 px input for every run, whatever the training size. Latency is timed at the run's own input size; at this model size, T4 timings are dominated by overhead, so 640 and 800 px are within noise (YOLO26n@800: 10.68 ms).

## How it was trained

- Same recipe as `yolo26n_800`; only imgsz changes (640 instead of 800).
  - Batch 16 (no OOM), 50 epochs, seed 0, patience 30, AMP, same augmentation and LR settings.
  - `optimizer=auto` resolved to MuSGD (lr 0.01), as in every other Week 5 and follow-up run.
- Config: `configs/followup_yolo26n_640.yaml`. Runner: `kaggle/rdd2022-followup-yolo26n-640.py`.
- One Kaggle Tesla T4 session on a teammate's GPU quota (prathmesh0550), 2026-12-17.
  - Training took 5.6 h (`training_duration_sec`); the whole session took 5.8 h.
  - Early stopping never triggered; the best epoch is the last (50).
- Software: Ultralytics 8.4.244, torch 2.11.0+cu130.
- `train/weights/*.pt` and `kaggle_log.txt.gz` stay local and are not committed.

## How to read it

It fills the model × resolution grid (validation mAP@0.5, seed 0):

| | 640 px | 800 px | 800 − 640 |
|---|---:|---:|---:|
| YOLO11n | 0.524 | 0.534 | +0.010 |
| YOLO26n | 0.536 | 0.562 | +0.026 |
| YOLO26n − YOLO11n | +0.012 | +0.028 | |

- 800 px beats 640 px for YOLO26n too, and by more than for YOLO11n. YOLO26n@800 led YOLO26n@640 at every epoch from epoch 5 on.
- YOLO26n@640 roughly matches the selected YOLO11n@800 (0.536 vs 0.534) at a smaller input size.
- The YOLO11n@640 control trained at batch 32 with patience 20; the other three cells used batch 16 and patience 30. All runs accumulate to an effective batch of 64, and no run stopped early.
- Seed 0 only, and validation only; there is no test number for this model.
