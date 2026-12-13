# Nạp KAN đã train, chỉ train MLP

Yêu cầu bổ sung ngày 2026-11-20: giữ weight KAN có sẵn, chỉ học weight MLP để so sánh. Người dùng chọn checkpoint KAN cũ trong `weights/kan_fusion_ranker*.pth`.

## Luồng sử dụng

```powershell
.\env\Scripts\python.exe -X utf8 Modul/KAN_vs_MLP/compare.py train --kan_checkpoint "weights/kan_fusion_ranker.pth" --train_manifest "data/ranker_train.json" --weights weights --ec_json_dir Ec_result --embeddings_dir "my_fscil_data/output_json/output_json/CUB200" --output_dir "weights/kan_vs_mlp" --epochs 50 --device cuda

.\env\Scripts\python.exe -X utf8 Modul/KAN_vs_MLP/compare.py test --checkpoint_dir "weights/kan_vs_mlp" --test_dir "data/test" --labeled --output_json "output_json/kan_vs_mlp_test.json" --device cuda
```

Thay manifest, EC và embedding bằng dữ liệu train và các tài nguyên tương ứng với checkpoint KAN cần so sánh. Manifest gồm các record `image_path`, `true_class`; ảnh query dùng train/validation MLP phải tách khỏi EC support. Test phải tách khỏi các ảnh train/validation/support của lượt chạy mới, kể cả bản sao nội dung. Chọn thư mục output mới, không chứa checkpoint KAN nguồn; chương trình không ghi đè các checkpoint/kết quả đã tồn tại.

- KAN được nạp từ `--kan_checkpoint`, đưa về eval và giữ nguyên tham số. Không có bước train KAN trong module so sánh.
- CLIP và Fuzzy nạp weight sẵn để tạo feature; không được cập nhật trong lượt train MLP.
- Chỉ MLP được khởi tạo và đưa vào optimizer.
- `X_mean`/`X_std` của KAN được dùng lại, không fit chuẩn hóa mới.
- Thư mục kết quả chứa bản chép nguyên byte `kan.pth`, checkpoint MLP mới `mlp.pth` và báo cáo. Với KAN legacy cần giữ thêm `kan_context.json` để test biết các tài nguyên đã khai báo.
- Fingerprint của KAN liên kết với checkpoint MLP để phát hiện ghép nhầm model có cùng kiến trúc nhưng khác weight.

## Hai loại checkpoint KAN

**Weight cũ từ `train/kan_fusion_ranker.py`:** lấy kiến trúc, candidate pool, chuẩn hóa và các hệ số loss có lưu trong checkpoint. Cần khai báo Fuzzy/CLIP/EC/embedding để tạo đầu vào. Split train/validation được tạo mới cho MLP từ dữ liệu người dùng cung cấp. Không tự gán split này thành lịch sử train của KAN. Báo cáo phân biệt việc kiểm tra đầu vào dùng chung với việc xác minh protocol lịch sử KAN; thông tin lịch sử bị thiếu được ghi là chưa xác minh.

**Checkpoint từ `Model/Kan-model.py`:** kế thừa pipeline, kiến trúc, chuẩn hóa, seed và split đã lưu. Cung cấp lại đúng tập query train để đối chiếu nguồn ảnh và giữ đúng thứ tự split. Có thể thay đổi ngân sách train MLP được hỗ trợ; thay đổi được ghi riêng, không sửa KAN.

Không cập nhật kiến trúc backbone, công thức fuzzy, thuật toán cosine hoặc t-SNE trong yêu cầu bổ sung này. Các kết quả kiểm thử ngày 2026-11-19 mô tả phiên bản trước khi đổi sang luồng chỉ train MLP.

## Kiểm chứng

Agent 3 xác nhận **58/58 kiểm thử CPU PASS, không skip**, gồm 25 kiểm thử comparison, 9 standalone KAN, 9 FuzzyModel, 9 t-SNE và 6 Cosine. Bộ comparison kiểm tra lời gọi train chỉ có MLP, tham số MLP thực sự học, KAN giữ byte/state, mean/std không fit lại, query/split/context/fingerprint và các trường hợp từ chối đầu vào sai. Xem [kiểm thử riêng](MLP_ONLY_ITEM_TESTS.md).

File baseline tạm cũ bị thiếu đã được khôi phục từ commit Git và diff trước triển khai, đối chiếu hash rồi đóng gói tại `artifacts/model_modul_baseline_20261119.zip`. Không dùng production code mới làm chuẩn hồi quy. Kiểm thử hỗ trợ archive này để không phụ thuộc các file Python trong thư mục tạm.

Các file thay đổi chính trong yêu cầu bổ sung: `Modul/KAN_vs_MLP/compare.py`, `Model/kan_model.py` (thêm protocol tham chiếu tùy chọn, giữ luồng standalone), README/hướng dẫn liên quan và kiểm thử hồi quy. Harness hệ thống được cập nhật để nạp KAN đã tạo sẵn cho bước comparison thay vì train KAN lần nữa.

Agent 4 xác nhận **PASS tích hợp cả legacy và Model-format**: 6 lệnh CUDA train MLP/test có và không nhãn đều exit 0. Một lệnh cố dùng ảnh train làm test bị từ chối đúng exit 1, không tạo prediction JSON. Không có bước train KAN trong kiểm thử tích hợp này.

Hash/bytes và state tensors của KAN nguồn/copy giữ nguyên; KAN ở eval/frozen. Mean/std MLP bằng chính xác checkpoint KAN. MLP có history mới một epoch và 57 state tensors thay đổi so với khởi tạo cùng seed. KAN source và copy có prediction CPU giống nhau; sai số CPU so với CLI CUDA dưới `1e-6`. Các checkpoint nguồn và 49 artifact kiểm thử cũ không bị thay đổi.

Xem [báo cáo tích hợp và lệnh thực tế](MLP_ONLY_SYSTEM_TESTS.md), [summary](../artifacts/mlp_only_validation/summary.json), [commands/logs](../artifacts/mlp_only_validation/commands.json). Kết quả mới nằm trong `artifacts/mlp_only_validation/legacy/` và `artifacts/mlp_only_validation/model/`. `git diff --check` trả exit 0.

Các lượt train MLP này chỉ dùng 10 query train, 4 query test và một epoch để xác nhận luồng. **Chưa chạy benchmark đầy đủ**. Với weight legacy, lịch sử train KAN vẫn chưa xác minh được vì checkpoint không lưu thông tin đó; module không tự suy đoán.
