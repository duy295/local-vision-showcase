# Kiểm thử riêng: nạp KAN có sẵn, chỉ train MLP

Agent 3, ngày 2026-11-20. Phạm vi: yêu cầu mới thay thế luồng so sánh train cả hai nhánh. Không sửa production code trong quá trình kiểm thử.

## Kết quả: PASS

```powershell
.\env\Scripts\python.exe -X utf8 tests/test_model_modul_comparison.py
.\env\Scripts\python.exe -X utf8 tests/test_model_modul_kan.py
.\env\Scripts\python.exe -X utf8 -m unittest discover -s tests -p 'test_model_modul_*.py' -v
.\env\Scripts\python.exe -X utf8 Modul/KAN_vs_MLP/compare.py train --help
```

- Comparison: **25/25 kiểm thử CPU PASS**; standalone KAN: **9/9 PASS**. CLI help trả exit 0.
- Sau khôi phục baseline gốc, toàn bộ suite **58/58 PASS, 0 skips**, exit 0, khoảng 7.889 giây test runtime: comparison 25, fuzzy 9, KAN 9, Cosine 6, t-SNE 9.
- Lệnh legacy không cung cấp pipeline được chạy riêng và trả lỗi dự kiến `Legacy KAN requires explicit --weights` trước khi tạo kết quả. Parser bắt buộc `--kan_checkpoint`.
- Không dùng GPU, không sửa checkpoint gốc, không dùng benchmark accuracy để kết luận chất lượng mô hình.

## KAN có sẵn được giữ nguyên; MLP được học thật

- Spy trên lời gọi `train_ranker` của comparison chỉ ghi nhận `model_type="mlp"`; không gọi train KAN.
- Checkpoint nguồn và bản `kan.pth` trong output bằng nhau từng byte. State tensors và predictions KAN khớp trước/sau; model reference ở eval và mọi tham số đều `requires_grad=False`.
- Tham số MLP sau training khác khởi tạo cùng seed; có history mới. Đổi epochs/lr/weight decay/patience chỉ đổi ngân sách MLP và được ghi lại, không sửa metadata/ngân sách của KAN nguồn.
- Fixture Model-format tạo KAN nguồn trước khi gọi comparison. Fixture legacy dùng raw checkpoint bốn key riêng để kiểm thử adapter. Việc dựng các fixture này không phải hành vi train KAN của luồng comparison.

## Model-format reference

- Kế thừa nguyên model settings, seed **73**, train/validation indices và mean/std của reference.
- Mock chặn `_split_train_val` và `_compute_norm_stats` không bị gọi trong comparison Model-format; không chia lại dữ liệu hoặc fit normalization.
- Queries đảo thứ tự được đưa về đúng thứ tự cũ; bản sao khác path chỉ được nhận khi hash nội dung khớp và mapping được lưu. Direct API từ chối groups sai thứ tự.
- Thiếu query, duplicate queries, query hash đổi, support hash/set khác, source checkpoint thay đổi trong lúc train đều bị từ chối.
- Sai split partition, normalization không hữu hạn/std không dương hoặc feature dimension khác đều bị từ chối.

## Legacy `weights/kan_fusion_ranker*.pth`

- Adapter nhận raw `model_state`, `X_mean`, `X_std`, `config`; giữ nguyên normalization NumPy và kiến trúc cũ. Không tự suy luận pipeline lịch sử.
- Legacy yêu cầu khai báo weights/EC/embedding inputs; candidate pool phải khớp checkpoint.
- MLP dùng split mới với seed **29**, validation ratio **0.34** trong fixture, và chỉ chia một lần. Mean/std không được fit lại.
- Report/context ghi `shared_inputs_verified=true`, `shared_protocol_verified=false`, `kan_training_provenance_verified=false`. Không tạo history, best validation, train/validation indices giả cho KAN legacy. Evaluation exclusions chỉ mô tả queries/support hiện được khai báo; lịch sử train KAN vẫn chưa biết.
- Nạp thật `weights/kan_fusion_ranker.pth` trên CPU: 63 state tensors khớp chính xác loader gốc, file SHA256 không đổi. Logits khớp chính xác khi cả hai model cùng eval/frozen. So với loader cũ còn bật `requires_grad`, CPU dispatch của attention có sai khác tối đa khoảng `2.38e-7`; kiểm thử riêng giới hạn `1e-6`, không cho phép sai khác weights.

## Ghép cặp và bảo vệ file

- KAN có cùng config/norm nhưng khác weights không ghép được với MLP của reference cũ.
- Sửa context legacy, kể cả chỉ đổi bytes của JSON, bị phát hiện qua hash.
- Input alias với `mlp.pth`, report hoặc `kan_context.json`, kể cả hard link, bị từ chối trước khi ghi.
- Prediction JSON cũng không được ghi đè/alias checkpoint hoặc context của comparison.
- Negative tests không làm đổi checkpoint nguồn. Labels khi đánh giá chỉ ảnh hưởng metrics; candidates/probabilities giữ nguyên.

## Khôi phục baseline kiểm thử gốc

Lượt full-suite đầu tiên có ba lỗi vì các file source trong TEMP baseline cũ đã mất, không phải lỗi production. Đã khôi phục bảy file gốc trong TEMP riêng từ Git commit `3d4b8430eca8de2107165a4563120e3d2d343647` cộng đúng `preexisting.diff` lưu **trước** lần sửa Model/Modul. Không dùng caller đã migrate làm baseline.

- Mỗi Git-clean blob sau khi áp patch khớp post-image index trong patch cũ, hoặc HEAD nếu file vốn không thay đổi. Áp dụng chính sách newline khi checkout của Git.
- Hai script CLIP/KAN gốc khớp cả bytes với working tree không đổi; hash backbone cũng vẫn khớp bản ghi gốc.
- Nguồn baseline, patch gốc, hash backbone và `PROVENANCE.json` được lưu bền trong [model_modul_baseline_20261119.zip](../artifacts/model_modul_baseline_20261119.zip), 67,429 bytes. Hash SHA256 của patch: `1792de9617a962c64aaedaba3c5998c5fffafb774889781a6a456e16e67d6a30`.
- Fuzzy tests ưu tiên archive này và hỗ trợ `FSCIL_BASELINE_DIR` trỏ directory hoặc ZIP. Directory TEMP tồn tại nhưng thiếu file không còn gây lỗi đọc giữa suite; kiểm tra riêng partial-directory guard và explicit archive override đều PASS. Lượt 58/58 trên máy này chạy đủ, không bỏ qua test nào.

Tài liệu [comparison usage](../Modul/KAN_vs_MLP/README.md) đã được đối chiếu với hai chế độ thực tế. Kiểm thử này xác nhận core/API/numerical guards và CLI validation; Agent 4 tiếp tục kiểm thử tích hợp CLI từ ảnh thật cho cả legacy và Model-format. Đây chưa phải benchmark đầy đủ.
