# yolo26n_800 (YOLO26n @ 800 px), seed 0: provenance

Portfolio follow-up run, trained after the course selection and frozen test. It is **validation-only**. It did not change the selected model (YOLO11n@800) and never touched the test split.

## Result (validation, Ultralytics final eval of `best.pt` = epoch 50)

| mAP@0.5 | mAP@0.5:0.95 | P | R | F1 | Params | GFLOPs* | Latency* | Peak GPU mem |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.562 | 0.290 | 0.614 | 0.528 | 0.567 | 2.57M | 6.24 | 10.68 ms | 3.9 GB |

Per-class AP@0.5 (validation): D00 0.567 · D10 0.535 · D20 0.675 · D40 0.470.

\* GFLOPs, params and latency come from the same training-run profiler as the other Week 5 runs (`metrics.json`). They are comparable to the 10.57 ms Week 5 number for `yolo11n_800`, not to the 9.91 ms frozen Week 6 benchmark. Params are the profiler's count before the 4-class head swap, as for the other runs.

## How it was trained

- Same recipe as the selected `yolo11n_800`; only the model changes (COCO-pretrained `yolo26n.pt` instead of `yolo11n.pt`).
  - imgsz 800, batch 16 (no OOM, no auto-halving), 50 epochs, seed 0, patience 30, AMP.
  - Same augmentation and LR settings. `optimizer=auto` resolved to MuSGD (lr 0.01), as in the other Week 5 runs.
- Config: `configs/followup_yolo26n_800.yaml`. Runner: `kaggle/rdd2022-followup-yolo26n-800.py`.
- One Kaggle Tesla T4 session on a teammate's GPU quota (prathmesh0550), 2026-12-17.
  - Training took 6.7 h (`training_duration_sec`); the whole session took 7.0 h.
  - Early stopping never triggered; the best epoch is the last (50).
- Software: Ultralytics 8.4.244 (selected run: 8.4.234). torch 2.11.0+cu130.
- `train/weights/*.pt` and `kaggle_log.txt.gz` stay local and are not committed.

## How to read it

- It beats `yolo11n_800` on every validation metric (+0.028 mAP@0.5, +0.017 mAP@0.5:0.95, D40 +0.040) at similar params, GFLOPs and latency.
- Seed 0 only, and validation only. The test split was not evaluated, so there is no test number for this model. The course result (YOLO11n@800, test 0.530) is unchanged.
