# Model và Modul — bàn giao

Ngày triển khai: 2026-11-19. Phạm vi theo `TEAM_SUBAGENT_MODEL_MODUL.md` và xác nhận thực hiện toàn bộ của người dùng.

**Cập nhật 2026-11-20:** theo yêu cầu mới, module KAN vs MLP nạp weight KAN đã train và **chỉ train MLP**. Hỗ trợ cả checkpoint KAN legacy người dùng chọn và checkpoint Model mới; KAN legacy cần cấu hình đầu vào khai báo thêm và không có đủ lịch sử để xác minh split KAN cũ. Xem [luồng mới và kiểm chứng riêng](MLP_ONLY_REPORT.md). Các số kiểm thử ngày 2026-11-19 bên dưới là bằng chứng của phiên bản ban đầu.

## Các phần đã triển khai

| Yêu cầu | Điểm vào |
|---|---|
| FuzzyModel thống nhất | `Model/FuzzyModel.py` |
| KAN train/test trực tiếp từ ảnh | `Model/Kan-model.py`, API `Model/kan_model.py` |
| KAN vs MLP | `Modul/KAN_vs_MLP/compare.py` |
| t-SNE exemplar và baseline average | `Modul/Tsne/plot_exemplars.py` |
| Cosine chọn class/EC | `Modul/Cosine/Ec_synthesizer_cosine.py` |
| Cosine chọn EC và dự đoán query | `Modul/Cosine/test_cosine.py` |

Lệnh train/test và schema đầu vào nằm trong [hướng dẫn tổng](MODEL_MODUL_USAGE.md); README ở từng thư mục mô tả API và công thức.

## File đã sửa

- `train/main.py`: tạo/call FuzzyModel; giữ optimizer, train math và checkpoint riêng từng thành phần.
- `train/predict_all.py`: load/score qua FuzzyModel, giữ CLI và nhánh cosine cũ.
- `train/Ec_generate.py`: fuzzy scoring qua FuzzyModel; giữ random/cosine và fallback không combiner.
- `train/Ec_synthesizer.py`: ECScorer dùng FuzzyModel, giữ chuẩn hóa và quy trình synthesizer.
- `test.py`: pair score qua FuzzyModel; thiếu combiner checkpoint thì báo lỗi, tránh dự đoán bằng combiner ngẫu nhiên.
- `README.md`: thêm đường dẫn hướng dẫn mới, giữ nội dung có sẵn.
- `requirements.txt`: khai báo matplotlib cho t-SNE.

File mới gồm các điểm vào/API/README trong `Model/`, `Modul/KAN_vs_MLP/`, `Modul/Tsne/`, `Modul/Cosine/`; bộ kiểm thử `tests/test_model_modul_*.py`; và tài liệu `docs/MODEL_MODUL_*.md`, `docs/KAN_IMPLEMENTATION_AUDIT.md`.

Các thay đổi chưa commit có sẵn của người dùng được giữ lại. Hash backbone và hai script CLIP/KAN gốc được đối chiếu với snapshot trước triển khai trong kiểm thử.

## Quyết định tính toán

- Giữ profile combiner cũ theo caller, kể cả khác biệt temperature train 1.0 và inference 0.5.
- Candidate/41 feature của KAN không đọc nhãn test; nhãn chỉ dùng loss/metrics. Không chèn ground truth vào candidate khi dự đoán.
- Query train/validation phải tách EC support; test phải tách query train/validation và EC support theo đường dẫn lẫn SHA256.
- KAN module so sánh dùng chính class KAN của Model. Bản revised có cùng phép tính KAN nhưng khác prefix key frontend do `FusionBackbone`; MLP giữ phép tính revised. Xem [audit](KAN_IMPLEMENTATION_AUDIT.md).
- Người dùng xác nhận average t-SNE là arithmetic mean của **các ảnh few-shot từng lớp** sau L2-normalize từng feature; centroid không normalize lại. Loại donor/synthesized khỏi baseline; danh sách few-shot riêng phải được chỉ rõ qua đầu vào. Hai nhóm dùng một lần fit t-SNE chung. Định nghĩa này thay cho giả định tạm thời trước khi người dùng trả lời, và được kiểm thử lại.
- Cosine EC/query giữ helper `(mean cosine ba nhánh + 1) / 2`; related class dùng cosine final feature/centroid theo nhánh no-CLIP có sẵn. Không thêm biến thể fuzzy/cosine khác.

## Kiểm thử và giới hạn

Bằng chứng từng mục, bao gồm lỗi phát hiện và kiểm thử lại sau sửa, nằm trong [báo cáo Agent 3](MODEL_MODUL_ITEM_TESTS.md). Tất cả mục 1–5 đã PASS với 39/39 kiểm thử độc lập trên CPU (9 FuzzyModel, 9 KAN, 6 KAN vs MLP, 9 t-SNE, 6 Cosine), kèm các CLI chạy ảnh/checkpoint thật. t-SNE đã được kiểm thử lại sau câu trả lời của người dùng, với baseline chỉ từ few-shot. `git diff --check` trả exit 0.

Agent 4 xác nhận **PASS cả 6 yêu cầu** qua kiểm thử tích hợp: 39/39 unit tests CPU không skip; KAN train/test có và không nhãn, KAN vs MLP, tạo EC fuzzy thật → t-SNE few-shot average, và hai CLI Cosine đều chạy thành công trên CUDA. Xác suất toàn candidate pool hợp lệ; nhãn không đổi dự đoán; checkpoint reload giữ kết quả. Hash 7 file backbone và byte của hai script CLIP/KAN gốc giữ nguyên so snapshot trước triển khai.

Xem [báo cáo tích hợp và lệnh đã chạy](MODEL_MODUL_SYSTEM_TESTS.md), [summary assertions](../artifacts/model_modul_validation/summary.json), [commands/log paths](../artifacts/model_modul_validation/commands.json) và [biểu đồ t-SNE](../artifacts/model_modul_validation/tsne/exemplars_tsne.png). Artifact nằm trong `artifacts/model_modul_validation/`, tách khỏi checkpoint và kết quả có sẵn. Harness tái lập là `tests/run_model_modul_system.py`.

Biểu đồ smoke gồm 8 exemplar của hai lớp novel trong fixture và 2 centroid, mỗi centroid tính từ đúng 2 ảnh few-shot của lớp đó. Donor có trong nhóm exemplar, không có trong baseline. Fixture train KAN/MLP chỉ một epoch với 10 query và test 4 ảnh; không diễn giải kết quả này thành benchmark.

Kiểm thử số học/API, CLI và smoke trên dữ liệu/checkpoint thật không phải benchmark CUB đầy đủ. Không dùng accuracy của fixture nhỏ để kết luận KAN/MLP hoặc fuzzy/cosine tốt hơn. Pipeline bảo vệ nguồn ảnh của lần chạy mới; lịch sử train của các checkpoint đã có sẵn vẫn cần được người dùng bảo đảm không dùng ảnh test.
