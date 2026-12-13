# Kiểm thử toàn hệ thống — Agent 4

Ngày: 2026-11-19. Môi trường: `env/Scripts/python.exe`, PyTorch 2.9.1+cu130, RTX 3050 Ti Laptop 4 GiB. CLIP `ViT-B-32` / `laion2b_s34b_b79k` nạp offline từ cache thật. Mỗi thời điểm chỉ chạy một subprocess dùng CUDA; unit tests chạy CPU.

## Phạm vi và dữ liệu

Đây là kiểm thử số học/API/CLI và **smoke tích hợp trên ảnh/checkpoint thật**, không phải benchmark CUB đầy đủ.

- Root ảnh: `E:/DATASET-FSCIL/CUB_200_2011/building model/{train,test}`.
- Hai lớp base của fixture: `001.Black_footed_Albatross`, `002.Laysan_Albatross`.
- KAN/MLP: 10 query train, chia 8 train + 2 validation; một EC support mỗi lớp, tách khỏi các query. Test có 4 ảnh từ thư mục test, tách path và SHA256 khỏi train/validation/support.
- Synthesizer: 3 donor ảnh train mỗi lớp base; hai lớp novel tương đối với fixture là `003.Sooty_Albatross`, `004.Groove_billed_Ani`, mỗi lớp 2 ảnh few-shot train. Đây là fixture nhỏ để kiểm tra luồng, không phải protocol benchmark base100/novel100.
- Tạo mới EC fuzzy bằng chính `train.Ec_synthesizer.ECSynthesizer`, `no_clip=True`, checkpoint fuzzy thật. Mỗi lớp novel xuất 2 few-shot + 2 synthesized donor. Không dùng metadata source gán giả hoặc sửa đường dẫn trong EC cũ.
- t-SNE dùng 8 ảnh EC thật vừa tạo và 2 vector average. Theo lựa chọn mới nhất của người dùng, **mỗi average chỉ lấy 2 ảnh few-shot của lớp tương ứng, loại mọi donor/synthesized image**.
- Cosine tạo EC mới trên cùng nguồn donor/few-shot; test trên 4 ảnh test riêng của hai lớp novel, universe gồm 4 lớp EC cấu hình.

## Kết quả theo yêu cầu

| Yêu cầu | Kết quả | Bằng chứng |
|---|---|---|
| Giữ backbone | PASS | SHA256 khớp snapshot trước triển khai; không so với HEAD vốn đã có thay đổi người dùng |
| FuzzyModel thống nhất | PASS | Numerical/gradient/checkpoint regression tests và pipeline CUDA load/call thật; giữ từng profile combiner |
| KAN train/test từ ảnh | PASS | CLI CUDA train 1 epoch, lưu/reload checkpoint, test có/không nhãn; top-k CLIP/fuzzy tự tạo; xác suất toàn candidate pool tổng bằng 1; nhãn không đổi candidate/probability |
| KAN vs MLP | PASS | Cả hai CLI train/test CUDA; shared split/settings/normalization được kiểm tra; canonical KAN class và MLP revised parity có unit evidence |
| t-SNE | PASS | EC fuzzy tạo thật → feature final512 → joint t-SNE; baseline few-shot-only; PNG/CSV/provenance hợp lệ; đã mở PNG kiểm tra title/axis/legend/marker rõ, không cắt nhãn |
| Hai file Cosine | PASS | Synthesis/query CUDA exit 0, cosine chọn EC và score query; unit guard cấm fuzzy/CLIP loading; nguyên hai script mới, giữ fuzzy gốc |

Suite cuối gồm **39/39 tests CPU PASS, không skip**: 9 FuzzyModel + 9 KAN + 6 comparison + 9 t-SNE + 6 Cosine. Bảy CLI `--help` cũng exit 0. Hash cả 7 file backbone khớp snapshot. File `train/clip_topk_from_json_fixed.py` và `train/kan_fusion_ranker.py` giữ nguyên byte so snapshot trước triển khai; `predict_all.py` giữ script và chỉ đổi API fuzzy. `git diff --check` exit 0.

## Lệnh và artifact

Harness tái lập từ đầu:

```powershell
.\env\Scripts\python.exe -X utf8 tests/run_model_modul_system.py --device cuda --data_root "E:/DATASET-FSCIL/CUB_200_2011/building model"
```

Harness hỗ trợ đổi `--output_dir`, `--baseline_dir` và `--device cpu`. `--baseline_dir` phải trỏ tới snapshot thực; không có baseline thì không thể kết luận bảo toàn file theo hash. Unit test cũng nhận đường dẫn này qua `FSCIL_BASELINE_DIR`.

Các đối số **thực sự đã chạy**, exit code, thời gian và đường dẫn log của từng subprocess nằm trong [commands.json](../artifacts/model_modul_validation/commands.json). Các tên bước:

| Bước | Exit |
|---|---|
| `unit_tests`, 7 bước `help_*` | 0 |
| `kan_train`, `kan_test`, `kan_unlabeled` | 0 |
| `comparison_train`, `comparison_test` | 0 |
| `cosine_synthesis`, `cosine_test` | 0 |
| `fuzzy_synthesis_verified` | 0 |
| `tsne_fewshot_baseline`, `unit_tests_final` | 0 |

- [summary.json](../artifacts/model_modul_validation/summary.json): kết quả assertions, preservation, số ảnh, số tham số và cờ smoke-only.
- [KAN train/test](../artifacts/model_modul_validation/kan/): checkpoint, signals, probabilities và reports.
- [KAN/MLP](../artifacts/model_modul_validation/comparison/): hai checkpoint, protocol và report test.
- [EC fuzzy tạo thật](../artifacts/model_modul_validation/fuzzy_ec/): nguồn cho t-SNE.
- [t-SNE PNG](../artifacts/model_modul_validation/tsne/exemplars_tsne.png), [CSV](../artifacts/model_modul_validation/tsne/coordinates.csv), [metadata](../artifacts/model_modul_validation/tsne/metadata.json).
- [Cosine](../artifacts/model_modul_validation/cosine/): EC mới và prediction report.
- [logs](../artifacts/model_modul_validation/logs/): stdout/stderr từng lệnh.

Harness ban đầu được dừng trước bước t-SNE khi người dùng xác định lại baseline là few-shot-only. KAN/MLP đã xong không chạy lại. Fuzzy child đang chạy hoàn tất dữ liệu nhưng outer không capture exit; bước fuzzy riêng sau đó được chạy lại và capture exit 0. Sau Agent 3 re-PASS baseline mới, Agent 4 chạy t-SNE mới và toàn bộ suite cuối. [interruption.json](../artifacts/model_modul_validation/interruption.json) lưu diễn biến này; không coi lần outer bị dừng là một lần full harness thành công.

## Diễn giải và giới hạn

Fixture một epoch cho KAN, MLP và Cosine mỗi loại đúng 2/4 ảnh trong tập test tương ứng. Đây chỉ là số để đối chiếu output chạy, **không** là bằng chứng chất lượng hoặc so sánh phương pháp. Cả KAN và MLP dùng hidden dimension 8/grid 4 trong fixture; số tham số tương ứng 19,225 và 19,201, không phải ngân sách bằng nhau.

Chưa chạy train backbone hoặc benchmark toàn bộ dataset/session/seed. Không kết luận ưu thế thống kê, accuracy tổng quát hay calibration từ các smoke results này. Lịch sử train của checkpoint có sẵn ngoài lần chạy mới không được suy ra từ tên file; người chạy benchmark cần bảo đảm nguồn pretrained resources/EC không dùng ảnh test.
