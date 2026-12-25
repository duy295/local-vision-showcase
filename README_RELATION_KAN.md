# Hướng dẫn chạy RelationKAN (CUB-200 & CIFAR-100)

Tài liệu tham khảo nhanh để chạy huấn luyện, hiệu chỉnh, ablation, kiểm thử và suy luận với kiến trúc **RelationKAN** (`Model/RelationKAN.py`).

> **Quy tắc chung:** Luôn chạy lệnh từ **thư mục gốc repo** bằng Python trong virtual environment `.\env\Scripts\python.exe` và gọi theo dạng module (`-m train.<tên_file>`) để Python tự nhận đúng `Model/` và `train/`.

---

## 1. Cấu trúc mã nguồn RelationKAN

| Thành phần | Đường dẫn | Vai trò |
| :--- | :--- | :--- |
| Kiến trúc lõi | `Model/RelationKAN.py` | Visual projection + relation/attention trên exemplar + `KANRanker` (49 đặc trưng) + trọng số fusion (`relation_logit_weight`, `clip_logit_weight`) |
| Feature & CLIP chung | `train/relation_kan_features.py` | `ResNetFeatureCache` (10 view: 1 global + 9 patch) và `make_clip_candidates` (không dùng nhãn test) |
| Robust train & eval | `train/relation_kan_robust_training.py` | `finetune()` (exemplar dropout, feature noise, EMA, class-balanced loss) và `evaluate_robust()` (4 kịch bản: `clean`, `ec_drop30`, `feature_noise10`, `combined`) |
| Suy luận ảnh đơn | `train/predict_relation_kan.py` | Dự đoán 1 ảnh bất kỳ từ checkpoint `RelationKAN` (hỗ trợ cả CUB-200 và CIFAR-100) |
| CUB-200 (4 bước) | `train/retrain_relation_kan_sessions.py` → `train/tune_relation_kan.py` → `train/calibrate_relation_kan.py` → `train/retrain_calibrated_relation_kan.py` | Pipeline 11 session (S0–S10), dùng loader `train/kan_session_data.py` |
| CUB-200 Ablation | `train/run_cub200_ablation_tables.py` | Chạy Tables 5 & 6 (so sánh KAN vs MLP và bộ nhớ `uniform15` / `rank15` / `rank20`) |
| CIFAR-100 (1 lệnh) | `train/run_cifar_relation_pipeline.py` | Gộp đủ 4 bước cho 9 session (S0–S8), dùng `train/cifar_session_data.py`, `train/cifar_relation_cache.py`, `train/cifar_relation_batches.py` |
| Unit tests | `tests/test_relation_kan.py`, `tests/test_relation_kan_robust.py` | Kiểm tra gradient, self-masking, fusion logit và robust training/eval |

---

## 2. Điều kiện đầu vào trước khi chạy

### 2.1. Môi trường
- Python venv sẵn có: `.\env\Scripts\python.exe` (PyTorch + CUDA, `open_clip`).
- Nếu máy đã cache sẵn CLIP (`ViT-B-32`, `laion2b_s34b_b79k`) và muốn chạy hoàn toàn offline, đặt trước:
  ```powershell
  $env:HF_HUB_OFFLINE = "1"
  ```

### 2.2. Dữ liệu & trọng số bắt buộc

| Dataset | Thư mục ảnh (`--dataset_root`) | Backbone ResNet50 (frozen) | Bộ nhớ EC | Bank CLIP text embeddings |
| :--- | :--- | :--- | :--- | :--- |
| **CUB-200** | `E:\DATASET-FSCIL\CUB_200_2011\building model` (`train/`, `test/`) | `weights/backbone_full.pth` | `Ec_result/*_Ec.json` | `my_fscil_data/output_json/output_json/CUB200/` |
| **CIFAR-100** | `E:\DATASET-FSCIL\CIFAR 100` (`train/`, `test/`, kèm `CIFAR 100.zip` nếu cần khôi phục ảnh test thiếu) | `weights/cifar100/backbone_full.pth` | `Ec_result/cifar100/*_Ec.json` | `my_fscil_data/output_json/output_json/cifar100/` |

- **Dung lượng đĩa cần chuẩn bị:** cache ResNet50 của CIFAR-100 chiếm ~3.2 GB (`frozen_resnet_features/`) và cache CLIP ~80 MB (`clip_features/`). Cache được memory-map (`mmap=True`) nên tiêu tốn rất ít RAM/VRAM (~1 GB VRAM trên RTX 3050 Ti).

---

## 3. Chạy pipeline CUB-200 (11 session: S0–S10)

Pipeline CUB-200 gồm 100 lớp base + 10×10 lớp novel = 200 lớp, chạy lần lượt 4 bước:

### (Tùy chọn) Bước 0: Sinh cache CLIP top-50 trước
Mặc định các script CUB đọc tín hiệu CLIP từ `artifacts/kan_cub200_sessions_clip50_ec20_20261219`. Nếu thư mục này đã có sẵn thì **bỏ qua** bước này (nếu chưa có, Bước 1 cũng tự tính CLIP, hoặc bạn có thể chạy lại bước baseline KAN cũ):
```powershell
.\env\Scripts\python.exe -u -m train.retrain_kan_sessions `
  --dataset_root "E:\DATASET-FSCIL\CUB_200_2011\building model" `
  --run_dir "artifacts\kan_cub200_sessions_clip50_ec20_20261219" `
  --checkpoint_dir "weights\kan_cub200_sessions_clip50_ec20_20261219" `
  --device cuda
```

### Bước 1: Huấn luyện joint RelationKAN (`joint`)
```powershell
.\env\Scripts\python.exe -u -m train.retrain_relation_kan_sessions `
  --dataset_root "E:\DATASET-FSCIL\CUB_200_2011\building model" `
  --run_dir "artifacts\kan_cub200_joint_relation_sessions_20261219" `
  --checkpoint_dir "weights\kan_cub200_joint_relation_sessions_20261219" `
  --clip_source_dir "artifacts\kan_cub200_sessions_clip50_ec20_20261219" `
  --device cuda
```
*Tham số mặc định:* `--clip_k 50 --ec_k 20 --candidate_k 100 --projection_dim 64 --epochs 25 --patience 7 --lr 1e-3 --relation_weight 0.2 --train_batch_size 32 --eval_batch_size 64 --seed 42 --end_session 10`.

### Bước 2: Tìm cấu hình trên validation S0 & fine-tune robust (`fine_tuned`)
```powershell
.\env\Scripts\python.exe -u -m train.tune_relation_kan `
  --dataset_root "E:\DATASET-FSCIL\CUB_200_2011\building model" `
  --run_dir "artifacts\relation_kan_robust_tuning_20261219" `
  --checkpoint_dir "weights\kan_cub200_relation_robust_20261219" `
  --original_weights "weights\kan_cub200_joint_relation_sessions_20261219" `
  --clip_source "artifacts\kan_cub200_sessions_clip50_ec20_20261219" `
  --feature_cache "artifacts\kan_cub200_joint_relation_sessions_20261219\frozen_resnet_features" `
  --device cuda
```
*Tham số mặc định:* `--search_epochs 6 --epochs 8 --patience 3 --train_batch_size 32 --eval_batch_size 64 --evaluation_seed 20261219`.

### Bước 3: Hiệu chỉnh trọng số fusion trên validation (`calibrated`)
```powershell
.\env\Scripts\python.exe -u -m train.calibrate_relation_kan `
  --dataset_root "E:\DATASET-FSCIL\CUB_200_2011\building model" `
  --run_dir "artifacts\relation_kan_fusion_calibrated_20261219" `
  --checkpoint_dir "weights\kan_cub200_relation_calibrated_20261219" `
  --tuned_run "artifacts\relation_kan_robust_tuning_20261219" `
  --tuned_weights "weights\kan_cub200_relation_robust_20261219" `
  --original_weights "weights\kan_cub200_joint_relation_sessions_20261219" `
  --clip_source "artifacts\kan_cub200_sessions_clip50_ec20_20261219" `
  --feature_cache "artifacts\kan_cub200_joint_relation_sessions_20261219\frozen_resnet_features" `
  --device cuda
```

### Bước 4: Train lại từ đầu theo cấu hình tốt nhất từng session (`scratch`)
```powershell
.\env\Scripts\python.exe -u -m train.retrain_calibrated_relation_kan `
  --dataset_root "E:\DATASET-FSCIL\CUB_200_2011\building model" `
  --run_dir "artifacts\relation_kan_scratch_calibrated_20261219" `
  --checkpoint_dir "weights\kan_cub200_relation_scratch_calibrated_20261219" `
  --original_weights "weights\kan_cub200_joint_relation_sessions_20261219" `
  --calibrated_weights "weights\kan_cub200_relation_calibrated_20261219" `
  --calibrated_run "artifacts\relation_kan_fusion_calibrated_20261219" `
  --tuning_run "artifacts\relation_kan_robust_tuning_20261219" `
  --clip_source "artifacts\kan_cub200_sessions_clip50_ec20_20261219" `
  --feature_cache "artifacts\kan_cub200_joint_relation_sessions_20261219\frozen_resnet_features" `
  --device cuda
```

### (Tùy chọn) Bước 5: Chạy bảng Ablation CUB-200 (Tables 5 & 6)
Cần có sẵn kết quả Bước 4 (`artifacts/relation_kan_scratch_calibrated_20261219` và `weights/kan_cub200_relation_scratch_calibrated_20261219`):
```powershell
.\env\Scripts\python.exe -u -m train.run_cub200_ablation_tables `
  --dataset_root "E:\DATASET-FSCIL\CUB_200_2011\building model" `
  --run_dir "artifacts\cub200_ablation_tables_20261219" `
  --checkpoint_dir "weights\cub200_ablation_tables_20261219" `
  --device cuda
```
Xuất `table5.csv` (KAN vs MLP trên `uniform15` cho S0–S10) và `table6.csv` (`rank15`, `rank20`, `uniform15` tại S0 & S10).

---

## 4. Chạy pipeline CIFAR-100 (9 session: S0–S8)

Pipeline CIFAR-100 (60 lớp base + 8×5 lớp novel = 100 lớp) gộp cả 4 bước (`joint` → search S0 → `fine_tuned` → `calibrated` → `scratch`) và tự động cache feature vào đĩa:

```powershell
.\env\Scripts\python.exe -u -m train.run_cifar_relation_pipeline `
  --dataset_root "E:\DATASET-FSCIL\CIFAR 100" `
  --run_dir "artifacts\relation_kan_cifar100_20261219" `
  --checkpoint_dir "weights\kan_cifar100_relation_20261219" `
  --device cuda
```

*Tham số mặc định chính:*
- Retrieval: `--clip_k 50 --ec_k 20 --candidate_k 100`
- Huấn luyện: `--epochs 25 --patience 7 --lr 1e-3 --relation_weight 0.2 --search_epochs 6 --tune_epochs 8 --tune_patience 3`
- Batch & seed: `--train_batch_size 128 --eval_batch_size 256 --feature_batch_size 32 --clip_batch_size 64 --seed 42 --evaluation_seed 20261219`

*Đầu ra trong `--run_dir`:*
- `sessions.csv`, `summary.json`: bảng tổng hợp đầy đủ 4 phương pháp qua 9 session.
- `dataset_audit.json`, `run_config.json`, `validation_search.json`.
- `s00/` .. `s08/`: `summary.json`, `protocol.json`, `ec/Ec_all_classes.json`, `joint_training.json`, `fine_tune_validation.json`, `fusion_validation.json`, `scratch_training.json`, `*_test.json`.
- `frozen_resnet_features/`, `clip_features/`: shard cache `.pt` tái sử dụng xuyên suốt 9 session.
- Checkpoint trong `--checkpoint_dir`: `{joint,fine_tuned,calibrated,scratch}/relation_kan_s00..s08.pth` (36 file).

---

## 5. Suy luận cho 1 ảnh (Inference)

### Với checkpoint CIFAR-100 (ví dụ S8 `scratch`):
```powershell
.\env\Scripts\python.exe -m train.predict_relation_kan `
  --checkpoint "weights\kan_cifar100_relation_20261219\scratch\relation_kan_s08.pth" `
  --image "E:\DATASET-FSCIL\CIFAR 100\test\001.apple\apple_s_000020.png" `
  --device cuda `
  --top_k 5 `
  --output_json "artifacts\relation_kan_cifar100_20261219\single_predict.json"
```

### Với checkpoint CUB-200 (ví dụ S10 `scratch`):
```powershell
.\env\Scripts\python.exe -m train.predict_relation_kan `
  --checkpoint "weights\kan_cub200_relation_scratch_calibrated_20261219\relation_kan_s10.pth" `
  --image "E:\DATASET-FSCIL\CUB_200_2011\building model\test\001.Black_footed_Albatross\Black_Footed_Albatross_0001_796111.jpg" `
  --device cuda `
  --cache_dir "artifacts\kan_cub200_joint_relation_sessions_20261219\frozen_resnet_features" `
  --top_k 5
```
*Lưu ý:* `--cache_dir` dùng định dạng `raw_features_*.pt` của `ResNetFeatureCache` (khớp với CUB-200; với CIFAR-100 có thể bỏ trống `--cache_dir` hoặc trỏ tới thư mục tạm riêng để tránh khác format shard `features_*.pt`).

---

## 6. Chạy Unit Test

```powershell
.\env\Scripts\python.exe -m unittest tests/test_relation_kan.py tests/test_relation_kan_robust.py
```

---

## 7. Kết quả tham chiếu đã chạy (để đối chiếu)

| Dataset | Sessions | `joint` Avg / Final (PD) | `calibrated` Avg / Final (PD) | `scratch` Avg / Final (PD) | File kết quả |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **CUB-200** | 11 (S0–S10) | 65.70% / 60.99% (14.15) | 67.26% / 63.20% (12.70) | **67.54% / 63.57% (11.78)** | `artifacts/relation_kan_scratch_calibrated_20261219/sessions.csv` |
| **CIFAR-100** | 9 (S0–S8) | 77.88% / 69.23% (17.82) | 78.64% / 71.69% (15.48) | **79.56% / 74.38% (13.32)** | `artifacts/relation_kan_cifar100_20261219/sessions.csv` |

---

## 8. Lưu ý quan trọng khi chạy lại / chỉnh sửa

1. **Tự động Resume & chống lệch giao thức:** Mọi script đều ghi `run_config.json` / `protocol.json` và tự tiếp tục từ session/checkpoint chưa xong nếu chạy lại đúng `--run_dir` & `--checkpoint_dir`. Nếu bạn **đổi siêu tham số** (`--clip_k`, `--lr`, `--seed`, `--train_batch_size`, ...), hãy trỏ sang một `--run_dir` và `--checkpoint_dir` **mới** (nếu không `verify_or_write` sẽ báo lỗi giao thức khác).
2. **Không dùng file legacy để chấm điểm:** `train/kan_fusion_ranker.py` chỉ được import lại lớp `KANRanker` và `normalize_name`; CLI cũ của file đó vẫn còn `force_include_key=true_key`. Toàn bộ pipeline `RelationKAN` và `Model/kan_model.py` đều chọn ứng viên độc lập, không truy cập nhãn test.
3. **Các quy ước giao thức hiện tại cần ghi rõ khi đối chiếu bài báo:**
   - Tập ứng viên dùng `clip_k=50`, `ec_k=20`, `candidate_k=100` (khác với bản cũ `top_k=10`, `candidate_pool_k=12`).
   - Dữ liệu novel dùng `10-shot` (10 few-shot + 30 synthesized từ `Ec_result` sẵn có).
   - Ở CIFAR-100, `train/cifar_session_data.py` tự động loại 5 slot EC `synthesized` trỏ tới 1 ảnh trùng byte gốc giữa train và test (`cichlid_fish_s_000051.png` == `test/002.aquarium_fish/cichlid_s_000047.png`) để tập test 10.000 ảnh tách biệt hoàn toàn với EC.
