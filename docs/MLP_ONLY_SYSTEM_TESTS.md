# Kiểm thử tích hợp: giữ KAN có sẵn, chỉ train MLP

Agent 4, ngày 2026-11-20. Kết quả: **PASS** cho cả legacy checkpoint và Model-format checkpoint.

Không chạy lại full harness tạo KAN fixture và không train KAN trong lượt kiểm thử này. Các lệnh dùng `env/Scripts/python.exe -X utf8`, CUDA RTX 3050 Ti, `HF_HUB_OFFLINE=1`, hai CPU threads; mỗi thời điểm chỉ có một công việc GPU.

## Hai checkpoint reference có sẵn

| Chế độ | Source | SHA256 giữ nguyên trước/sau |
|---|---|---|
| Legacy người dùng chọn | `weights/kan_fusion_ranker.pth` | `a81511a3aed40cd6bed34e87526045fd7533bad5f8321e8fc793d4c035abd6b0` |
| Model-format smoke reference có sẵn | `artifacts/model_modul_validation/kan/kan.pth` | `91bb32d166d5f54795e0b29186ebd970087a2d98edd6415398c760eb8afd1fc4` |

Mỗi source được chép nguyên byte sang thư mục output mới, không đổi source. Cả hash lẫn modification time của hai source và toàn bộ 49 file trong `artifacts/model_modul_validation/` giữ nguyên.

Nguồn query là fixture có sẵn `artifacts/model_modul_validation/fixtures/`: 10 ảnh train của 2 lớp, 4 ảnh test riêng; EC support có một ảnh mỗi lớp, tách query train/validation/test theo path và nội dung. Mỗi MLP chỉ train 1 epoch. Không dùng các accuracy này để kết luận chất lượng phương pháp.

## Lệnh thực tế

Hai lệnh train đã chạy từ root repo:

```powershell
.\env\Scripts\python.exe -X utf8 Modul/KAN_vs_MLP/compare.py train --kan_checkpoint weights/kan_fusion_ranker.pth --train_manifest artifacts/model_modul_validation/fixtures/train.json --weights weights --ec_json_dir artifacts/model_modul_validation/fixtures/kan_ec --embeddings_dir my_fscil_data/output_json/output_json/CUB200 --top_k 2 --num_segments 0 --epochs 1 --seed 29 --val_ratio 0.2 --output_dir artifacts/mlp_only_validation/legacy --device cuda

.\env\Scripts\python.exe -X utf8 Modul/KAN_vs_MLP/compare.py train --kan_checkpoint artifacts/model_modul_validation/kan/kan.pth --train_manifest artifacts/model_modul_validation/fixtures/train.json --epochs 1 --output_dir artifacts/mlp_only_validation/model --device cuda
```

Với mỗi thư mục output, chạy hai lệnh test: `test --checkpoint_dir <output> --test_manifest artifacts/model_modul_validation/fixtures/test.json --output_json <output>/test_labeled.json --device cuda` và lệnh tương ứng dùng `test_unlabeled.json`/`test_unlabeled.json` output. **Cả 6 CLI train/test exit 0.** Các đối số tuyệt đối, thời gian, exit và log chính xác của từng subprocess được lưu trong [commands.json](../artifacts/mlp_only_validation/commands.json).

Một CLI negative dùng lại `fixtures/train.json` làm test cho legacy pair: exit **1 đúng dự kiến**, báo `Test query overlaps training/validation or EC support`, không tạo prediction JSON và không đổi source checkpoint. Đây là bằng chứng guard, không phải lỗi cần bỏ qua.

## Những gì đã xác minh

- KAN nguồn và bản copy bằng nhau từng byte; tất cả state tensors khớp chính xác. Reference/copy nạp ở eval, mọi tham số `requires_grad=False`. Report ghi `trained=false` cho KAN và `trained=true` cho MLP.
- Chỉ MLP có history mới một epoch. Khởi tạo lại MLP với đúng config/seed cho thấy **57 state tensors đã thay đổi** sau train ở cả hai chế độ.
- `X_mean`/`X_std` của MLP bằng chính xác reference; không fit normalization mới.
- So original KAN và KAN copy trên cùng feature, CPU eval/frozen: xác suất khớp chính xác, max absolute difference **0**. So original CPU với CLI CUDA: legacy max **1.1920928955078125e-7**, Model-format max **2.9802322387695312e-8**, đều dưới `1e-6`. Source bytes trước/sau không đổi.
- Test có/không nhãn giữ candidate/probability cho cả KAN lẫn MLP; mỗi ảnh có tổng xác suất candidate pool bằng 1. Test không nhãn có `accuracy=null`.
- Legacy lấy candidate pool **12** và kiến trúc/normalization từ raw checkpoint; CLI top-k chỉ là 2 cho fixture 2 lớp. KAN có **29,441** tham số, MLP **31,297**. MLP tạo split mới seed **29**, 8 train + 2 validation. Report/context đều ghi `shared_inputs_verified=true`, `shared_protocol_verified=false`, `kan_training_provenance_verified=false`. Metadata KAN không bị gán history, seed hay split mới của MLP.
- Model-format kế thừa đúng seed **42**, pipeline, lineage, train/validation indices và normalization từ reference; không tạo split mới. KAN có **19,225** tham số, MLP **19,201**. Thông tin reference/split được kiểm tra và ghép cặp bằng fingerprint.

Các numerical/API/negative guards rộng hơn được Agent 3 chạy đủ **58/58 CPU tests, 0 skips** và ghi riêng trong [MLP_ONLY_ITEM_TESTS.md](MLP_ONLY_ITEM_TESTS.md). Agent 4 không chạy lại suite tạo các KAN fixture để tránh nhầm với yêu cầu không train KAN ở validation tích hợp này.

## Artifact và giới hạn

- [summary.json](../artifacts/mlp_only_validation/summary.json): assertions, hashes, invariance, số tham số và giới hạn smoke.
- [legacy](../artifacts/mlp_only_validation/legacy/): `kan.pth` copy, `kan_context.json`, MLP mới, training report và hai test reports.
- [model](../artifacts/mlp_only_validation/model/): KAN Model-format copy, MLP mới, training report và hai test reports.
- [logs](../artifacts/mlp_only_validation/logs/): stdout/stderr của 6 lệnh thành công và 1 negative case dự kiến.
- [sources_before.json](../artifacts/mlp_only_validation/sources_before.json), [prior_artifacts_before.json](../artifacts/mlp_only_validation/prior_artifacts_before.json): hash/mtime trước chạy để đối chiếu bảo toàn file.

Accuracy fixture 4 ảnh: legacy KAN 4/4, MLP 3/4; Model-format KAN 2/4, MLP 2/4. Những con số này chỉ đối chiếu output, không chứng minh ưu thế, không phải benchmark đầy đủ. Hai kiến trúc cũng không có số tham số bằng nhau.

Pipeline khai báo cho legacy chỉ được xác nhận là đầu vào dùng chung của lần so sánh mới. Raw legacy checkpoint không chứa lịch sử ảnh, split hoặc tài nguyên train KAN; không thể xác minh provenance lịch sử hay tuyên bố protocol lịch sử giống nhau từ file đó. Chưa chạy benchmark toàn bộ dataset/session/seed.
