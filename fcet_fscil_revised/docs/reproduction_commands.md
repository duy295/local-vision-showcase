# Lệnh tái lập

Chạy từ repo root. [Thiết lập CUB-200](ablation/00-protocol/README.md) khai báo đường dẫn và biến dùng chung.

| Công việc | Script gốc | Hướng dẫn |
| --- | --- | --- |
| Chọn base exemplar | `train/Ec_generate.py` | [A01–A03](ablation/01-memory/README.md) |
| Tạo novel EC | `train/Ec_synthesizer.py` | [CLIP và không CLIP](ablation/02-novel-clip/README.md) |
| Query matching | `train/predict_all.py` | [Cosine](ablation/03-scorer-refiner/README.md) |
| Train scorer và refiner | `train/main.py`, `train/new_train.py` | [FRL và refiner](ablation/03-scorer-refiner/README.md) |
