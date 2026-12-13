# Ablation FCET FSCIL trên CUB-200

Chạy từ repo root theo ba bước của pipeline gốc. Dùng `train/Ec_generate.py` để chọn base exemplar, `train/Ec_synthesizer.py` để tạo novel EC và `train/predict_all.py` để test.

| Phần | Hướng dẫn |
| --- | --- |
| 0 | [Thiết lập CUB-200 5-shot](00-protocol/README.md) |
| 1 | [A01–A03 về dung lượng và chọn exemplar](01-memory/README.md) |
| 2 | [CLIP và không CLIP khi tạo novel EC](02-novel-clip/README.md) |
| 3 | [Cosine, FRL và refiner](03-scorer-refiner/README.md) |
| 4 | [Đọc accuracy theo session](04-stability/README.md) |
| 6 | [Bảng paper và giới hạn storage](06-paper/README.md) |
