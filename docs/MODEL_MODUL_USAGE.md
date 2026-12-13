# Cách chạy Model và Modul

Chạy từ thư mục gốc repo, dùng `env/Scripts/python.exe`. Các đường dẫn ví dụ cần thay bằng dữ liệu thực tế. Chỉ chạy một công việc CUDA tại một thời điểm.

## FuzzyModel

```python
from Model.FuzzyModel import FuzzyModel

model = FuzzyModel.load("weights", device="cpu", profile="predict")
features = model.extract(images)  # tensor ảnh đã resize/normalize như caller cũ
scores = model.score_features(query_triplet, support_triplet)
```

Ba checkpoint `backbone_full.pth`, `relation_full.pth`, `score_combiner_full.pth` giữ tên/key cũ. Profile `train` giữ công thức `train/main.py`; profile `predict` giữ công thức `predict_all.py`/`Ec_synthesizer.py`. Không tự thay profile khi so với kết quả cũ.

## KAN: train một lần, test trực tiếp từ ảnh

Manifest train là JSON list, mỗi phần tử có `image_path` và `true_class`; đường dẫn tương đối được tính từ thư mục chứa manifest:

```json
[
  {"image_path": "ranker_train/001.Black_footed_Albatross/a.jpg", "true_class": "001.Black_footed_Albatross"},
  {"image_path": "ranker_train/002.Laysan_Albatross/b.jpg", "true_class": "002.Laysan_Albatross"}
]
```

Ví dụ trên chỉ minh họa schema; train cần ít nhất 5 ảnh. Dùng tập query train riêng, EC support từ dữ liệu train, và ảnh test tách biệt. Query dùng train/validation ranker phải tách khỏi EC support để validation không tự so với chính ảnh đó. Script chặn trùng theo đường dẫn và SHA256, kể cả ảnh copy; dùng manifest query riêng nếu thư mục train chứa cả ảnh support. Candidate class lấy từ EC/embedding đã cấu hình; giới hạn query không giới hạn danh sách class dự đoán. CLIP model/pretrained phải khớp nguồn tạo embedding JSON.

```powershell
.\env\Scripts\python.exe Model/Kan-model.py train --train_manifest "data/ranker_train.json" --weights weights --ec_json_dir Ec_result --embeddings_dir "my_fscil_data/output_json/output_json/CUB200" --checkpoint "weights/model_modul_kan.pth" --report "output_json/model_modul_train.json" --device cpu

.\env\Scripts\python.exe Model/Kan-model.py test --checkpoint "weights/model_modul_kan.pth" --test_image "data/query.jpg" --output_json "output_json/model_modul_prediction.json" --device cpu
```

Train/test tự mã hóa CLIP, tạo top-k CLIP, gọi FuzzyModel lấy top-k fuzzy, tạo feature và chạy KAN trong cùng lệnh. Không phải chạy ba script cũ trước mỗi lần dự đoán. Train có thể dùng `--train_dir` thay manifest; test có thể dùng `--test_dir` hoặc `--test_manifest`. Với test directory có thư mục class, thêm `--labeled` để tính accuracy từ tên thư mục; nhãn chỉ dùng cho metrics. Một ảnh không cần nhãn.

Các tùy chọn train hữu ích: `--epochs`, `--top_k`, `--candidate_pool_k`, `--image_per_ec`, `--num_segments`, `--ec_class_limit`. `--class_limit` và `--images_per_class` chỉ chọn query để kiểm tra nhanh. Test dùng cấu hình tạo tín hiệu đã lưu trong checkpoint.

Đầu ra gồm prediction, candidate keys, xác suất trên **toàn bộ candidate pool**, top-k và tín hiệu CLIP/fuzzy. Tổng xác suất toàn pool bằng 1; riêng danh sách top-k bị cắt có thể có tổng nhỏ hơn 1. Đây là softmax ranker, không phải xác suất đã calibration trên toàn bộ class ngoài pool.

Checkpoint wrapper mới lưu cả chuẩn hóa, cấu hình pipeline và nguồn ảnh để phát hiện ảnh test trùng train/support theo đường dẫn hoặc nội dung. Checkpoint KAN cũ vẫn dành cho script gốc `train/kan_fusion_ranker.py`; wrapper mới cần checkpoint có metadata do lệnh train mới tạo.

## KAN vs MLP

```powershell
.\env\Scripts\python.exe -X utf8 Modul/KAN_vs_MLP/compare.py train --kan_checkpoint "weights/kan_fusion_ranker.pth" --train_manifest "data/ranker_train.json" --weights weights --ec_json_dir Ec_result --embeddings_dir "my_fscil_data/output_json/output_json/CUB200" --output_dir "weights/kan_vs_mlp" --epochs 50

.\env\Scripts\python.exe Modul/KAN_vs_MLP/compare.py test --test_dir "data/test" --labeled --checkpoint_dir "weights/kan_vs_mlp" --output_json "output_json/kan_vs_mlp_test.json"
```

Theo yêu cầu bổ sung ngày 2026-11-20, chế độ `train` **chỉ train MLP**. `--kan_checkpoint` bắt buộc và trỏ tới KAN đã train; KAN được nạp ở eval, giữ nguyên tham số. CLIP/Fuzzy tạo feature dùng chung và không được cập nhật trong lượt này. Module chép nguyên byte checkpoint KAN thành `kan.pth`, lưu MLP mới thành `mlp.pth`, đồng thời ghi fingerprint để phát hiện ghép nhầm KAN/MLP. File KAN đầu vào không bị ghi đè. Chọn một thư mục output mới và tách khỏi checkpoint nguồn; chương trình từ chối ghi đè các file kết quả đã có.

Với weight KAN cũ như ví dụ trên, chương trình lấy kiến trúc, candidate pool và `X_mean`/`X_std` từ checkpoint. Người dùng khai báo Fuzzy/EC/embedding để tái tạo đầu vào; hãy dùng đúng các tài nguyên tương ứng với KAN đó. Split train/validation cho MLP được tạo từ dữ liệu train được cung cấp. Checkpoint cũ thiếu lịch sử split/pipeline nên báo cáo ghi rõ **không xác minh được protocol train KAN cũ**, không tự gán split MLP thành split lịch sử của KAN. Thông tin bổ sung được lưu trong `kan_context.json`; giữ file này cùng hai checkpoint khi test.

Nếu KAN được train bằng `Model/Kan-model.py` mới, chỉ cần chỉ định checkpoint và cung cấp lại đúng tập query train:

```powershell
.\env\Scripts\python.exe -X utf8 Modul/KAN_vs_MLP/compare.py train --kan_checkpoint "weights/model_modul_kan.pth" --train_manifest "data/ranker_train.json" --output_dir "weights/kan_vs_mlp"
```

Trong trường hợp này, pipeline, kiến trúc, chuẩn hóa và split được kế thừa từ checkpoint KAN. Thứ tự query được đối chiếu theo path/nội dung để dùng đúng split, ảnh support cũng được kiểm tra. Tham số train MLP mặc định kế thừa các thiết lập được lưu; thay đổi ngân sách train MLP được ghi riêng, KAN giữ nguyên.

KAN là chính class từ Model; MLP giữ frontend tương đương revised và head Linear/SiLU/Dropout. Module báo số tham số và kết quả từng nhánh; không giả định hai nhánh có cùng số tham số. Test hỗ trợ một ảnh hoặc manifest không nhãn. Xem `Modul/KAN_vs_MLP/README.md` và `docs/KAN_IMPLEMENTATION_AUDIT.md`.

Luồng chỉ train MLP đã được kiểm thử với weight legacy thật và checkpoint Model-format trên GPU. Xem `docs/MLP_ONLY_REPORT.md` và `docs/MLP_ONLY_SYSTEM_TESTS.md` cho kết quả mới nhất; các báo cáo ngày 2026-11-19 mô tả phiên bản train cả hai trước khi thay đổi này.

## t-SNE

```powershell
.\env\Scripts\python.exe Modul/Tsne/plot_exemplars.py --synth_ec_dir "data/novel_ec" --weights weights --feature final --output_dir "output_json/tsne"
```

Đầu vào là các JSON EC của `train/Ec_synthesizer.py`, theo thư mục, một file mỗi class, hoặc JSON gộp. Group A hiển thị từng ảnh trong EC (ghi nguồn `fewshot`/`synthesized`); group B là một vector trung bình mỗi class từ **các ảnh few-shot của lớp đó**, theo lựa chọn người dùng. Donor/synthesized không được đưa vào baseline. Mỗi feature ảnh được L2-normalize; centroid là arithmetic mean và không normalize lại. Hai nhóm được ghép rồi fit **một** t-SNE.

Nếu cần cung cấp riêng danh sách few-shot, dùng `--average_ec_dir` với JSON EC chỉ rõ nguồn few-shot. Đầu vào mặc định cần có các entry `source=fewshot`; thiếu thông tin đó thì báo lỗi thay vì average toàn bộ EC. Giới hạn số điểm EC để vẽ không cắt bớt số ảnh few-shot dùng cho baseline. `--feature` chọn `final`, `global` hoặc `patch` của cùng backbone; không trộn CLIP và backbone. Đầu ra gồm `exemplars_tsne.png`, `coordinates.csv` và `metadata.json` ghi đường dẫn ảnh, nguồn EC, công thức, seed và perplexity. Xem `Modul/Tsne/README.md` để biết chi tiết.

## Cosine: chọn EC và dự đoán query

```powershell
.\env\Scripts\python.exe Modul/Cosine/Ec_synthesizer_cosine.py --base_ec_dir Ec_result --base_class_limit 100 --fewshot_dir "data/novel_train_fewshot" --n_shots 10 --backbone_pth "weights/backbone_full.pth" --output_dir "output_json/cosine_ec"

.\env\Scripts\python.exe Modul/Cosine/test_cosine.py --ec_json_dir Ec_result --ec_class_limit 100 --novel_ec_dir "output_json/cosine_ec" --test_dir "data/test" --labeled --backbone_pth "weights/backbone_full.pth" --output_json "output_json/cosine_predictions.json"
```

File thứ nhất thay fuzzy bằng cosine trong lựa chọn EC, tái sử dụng cách segment/vote/hybrid/dedup của synthesizer gốc. Related class dùng cosine trên final feature so với centroid; EC và query dùng helper có sẵn `(mean(cos(final), cos(global), cos(patch)) + 1) / 2`. Chỉ load backbone checkpoint.

File thứ hai xếp lại tập candidate EC bằng cosine trước khi lấy giới hạn/representative, rồi dùng cosine cho query. Rank fuzzy cũ trong JSON không quyết định việc chọn representative. Các ảnh candidate đã bị loại khỏi EC nguồn không thể tự khôi phục: muốn chọn lại từ toàn bộ train thì cần cung cấp đầy đủ tập candidate train. `--ec_class_limit 100` chọn các file lớp base theo thứ tự prefix số trước khi đọc đường dẫn; không lấy universe từ nhãn test.

Hai script giữ nguyên script fuzzy gốc. Test từ chối query trùng ảnh EC theo path hoặc SHA256. Xem `Modul/Cosine/README.md` cho manifest, công thức và provenance đầu ra.

## Tài liệu kiểm chứng

- Chạy bộ kiểm thử riêng trên CPU:

  ```powershell
  .\env\Scripts\python.exe -X utf8 -m unittest discover -s tests -p "test_model_modul_*.py" -v
  ```

- Chạy lại smoke tích hợp với dataset/checkpoint hiện có trên máy này (tuần tự trên GPU):

  ```powershell
  .\env\Scripts\python.exe -X utf8 tests/run_model_modul_system.py --device cuda --data_root "E:/DATASET-FSCIL/CUB_200_2011/building model"
  ```

  Dùng `--output_dir` để chọn thư mục artifact khác, `--device cpu` nếu cần. Kiểm tra bảo toàn file dùng snapshot trước triển khai, có thể chỉ định thư mục hoặc ZIP bằng `--baseline_dir`. Mặc định ưu tiên `artifacts/model_modul_baseline_20261119.zip`; archive này được khôi phục có đối chiếu từ Git và diff trước triển khai, không lấy code mới làm chuẩn. Dataset root, checkpoint và CLIP cache cần tồn tại; đây là smoke của môi trường hiện tại.

- `docs/MODEL_MODUL_PLAN.md`: phạm vi, phụ thuộc, tiêu chí.
- `docs/KAN_IMPLEMENTATION_AUDIT.md`: khác biệt KAN gốc và revised.
- `docs/MODEL_MODUL_ITEM_TESTS.md`: bằng chứng kiểm thử từng mục.
- `docs/MODEL_MODUL_SYSTEM_TESTS.md`: bằng chứng kiểm thử tích hợp.

Smoke test không thay thế benchmark CUB đầy đủ. Xem báo cáo tích hợp để biết các lệnh và dữ liệu thực sự đã chạy.
