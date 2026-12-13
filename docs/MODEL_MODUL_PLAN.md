# Model và Modul — kế hoạch triển khai

Ngày: 2026-11-19. Phạm vi: toàn bộ yêu cầu trong `TEAM_SUBAGENT_MODEL_MODUL.md`, được người dùng xác nhận trong chat.

Cập nhật 2026-11-20: người dùng yêu cầu KAN vs MLP chỉ train MLP, nạp và giữ weight KAN có sẵn; đã chọn weight legacy `weights/kan_fusion_ranker*.pth`. Kế hoạch bổ sung: nạp KAN read-only, giữ chuẩn hóa, train MLP riêng, đối chiếu fingerprint và kiểm thử cả legacy/Model format. Không tự suy ra lịch sử train KAN legacy; ghi rõ nguồn đầu vào được khai báo cho lượt chạy mới. Xem `docs/MLP_ONLY_REPORT.md`.

## Nguyên tắc

- Giữ nguyên thư mục backbone và các thay đổi có sẵn của người dùng.
- Giữ ba script gốc `train/clip_topk_from_json_fixed.py`, `train/predict_all.py`, `train/kan_fusion_ranker.py`; chỉ thay API fuzzy khi cần tương thích.
- Không dùng ảnh test cho train, chuẩn hóa, chọn checkpoint hoặc tham số.
- Tối đa một công việc GPU. Các kiểm thử riêng mặc định CPU.
- Agent 2 code từng mục; Agent 3 review và kiểm thử từng mục; lỗi được trả Agent 2. Agent 4 chỉ kiểm thử tích hợp sau khi mọi mục PASS riêng.

## Thứ tự và tiêu chí

| Mục | Phụ thuộc | File dự kiến | Điều kiện kiểm thử |
|---|---|---|---|
| 1. FuzzyModel | Không | `Model/FuzzyModel.py`, caller scoring cần thiết | Checkpoint cũ load được, score khớp công thức gốc; giữ profile combiner train/inference; không sửa backbone |
| 2. KAN từ ảnh | 1 | `Model/Kan-model.py`, API hỗ trợ trong Model | Tự tạo CLIP/fuzzy top-k trong tiến trình; train/test chạy riêng; xác suất hợp lệ; không cần chạy thủ công ba script cũ |
| 3. KAN vs MLP | 2 | `Modul/KAN_vs_MLP/` | Nhánh KAN dùng chính implementation Model; MLP giữ được; cùng dữ liệu, split và chuẩn hóa; báo khác biệt revised |
| 4. t-SNE | 1 + xác định baseline average | `Modul/Tsne/` | Hai nhóm trong cùng không gian đặc trưng, cùng phép chiếu; ghi rõ nguồn ảnh và cách average |
| 5. Cosine | 1 | Hai script trong `Modul/Cosine/` | Related class và EC selection dùng cosine; query prediction cũng cosine; không thêm biến thể fuzzy/cosine khác |
| 6. Tích hợp | 1–5 đều PASS Agent 3 | Báo cáo, kiểm thử | Đối chiếu CLI, checkpoint, luồng từ ảnh, bảo toàn file; ghi riêng smoke và benchmark |

## Môi trường và hiện trạng

- Python dùng cho repo: `env/Scripts/python.exe`; torch 2.9.1+cu130, torchvision 0.24.1+cu130, có CUDA, sklearn, matplotlib, open_clip.
- Python global thiếu dependency; không dùng cho runtime của công việc này.
- Checkpoint fuzzy/KAN hiện có trong `weights/`; dữ liệu CUB hiện có tại `E:/DATASET-FSCIL/CUB_200_2011/`.
- Snapshot các caller và diff có sẵn trước khi triển khai ở `%TEMP%/fscil-model-modul-before-20261119/`, gồm hash toàn bộ file trực tiếp trong backbone.
- `train/main.py` dùng combiner temperature 1.0/dropout 0.3; `predict_all.py` và `Ec_synthesizer.py` dùng temperature 0.5/dropout 0.2. Giữ từng profile để không đổi kết quả cũ.
- Người dùng đã trả lời câu hỏi baseline t-SNE: **trung bình đặc trưng các ảnh few-shot của từng lớp**. Đây là định nghĩa cuối cùng, thay cho giả định tạm thời average toàn bộ EC. Loại donor/synthesized khỏi baseline; ghi rõ provenance và kiểm thử lại trước khi kiểm thử tích hợp t-SNE.

## Báo cáo

Ghi file thay đổi, cách chạy, lệnh kiểm thử, kết quả và phần chưa kiểm chứng. Không coi smoke test hay dữ liệu tổng hợp là kết quả benchmark đầy đủ.
