# LLM handoff — road damage detection (portfolio)

**Date:** 2026-12-14  
**Author:** Tejas Sawant  
**Repo:** https://github.com/SawantTej2912/road_damage_detection  

Do not invent metrics. Do not cite fixture results as official RDD2022 performance.

---

## STATE

```
status: PORTFOLIO_SNAPSHOT
author: Tejas Sawant
selected_model: yolo11n_800
val_mAP50: 0.534
test_mAP50: 0.530
conf_locked: 0.05 (validation only)
protocol_frozen: true
test_evaluation_completed: true
dataset_hash: a9bad058971ade44
report: docs/final_official_results.md
presentation: presentation/DATA255_Week7_Road_Damage_Detection.pptx
latency_frozen_eval_ms: 9.91
latency_week5_ablation_ms: 10.57
```

## Headline

| Split | mAP@0.5 | mAP@0.5:0.95 |
|---|---:|---:|
| Val | 0.534 | 0.273 |
| Test | 0.530 | 0.269 |

## Rules

- Label Validation vs Test explicitly  
- Never retune after test  
- Never fabricate Pending numbers  
- No multi-seed / OOD / bootstrap / ONNX / deployment claims  
- No teammate contribution statements — this is a solo portfolio repo  
