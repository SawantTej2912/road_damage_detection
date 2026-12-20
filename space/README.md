---
title: Road Damage Detection
emoji: 🛣️
colorFrom: blue
colorTo: gray
sdk: static
app_file: index.html
pinned: false
license: agpl-3.0
short_description: Find cracks and potholes in road photos, in-browser
models:
  - SawantTej/road-damage-yolo
---

# Road Damage Detection

Upload a road photo and nano YOLO models trained on RDD2022 draw boxes around longitudinal cracks,
transverse cracks, alligator cracking and potholes. The models run in the browser with ONNX Runtime Web,
so photos never leave the visitor's device.

- Code, protocol and full results: https://github.com/SawantTej2912/road_damage_detection
- Weights (PyTorch and ONNX): https://huggingface.co/SawantTej/road-damage-yolo
- Example images: RDD2022 (Arya et al.), CC BY 4.0
