# Kiểm tra đã chạy (2026-10-01)

Ngày 18/10/2026 đã chạy lại 9 test: vẫn pass. [Audit chuẩn bị paper](PAPER_SUBMISSION_CHECKLIST.md) và các probe mới xác nhận bộ test này chưa bao phủ các blocker toàn pipeline; log mới nằm trong `submission_audit_2026-10-18/`. Không dùng test pass như bằng chứng các thí nghiệm reviewer đã hoàn thành.

| Kiểm tra | Kết quả |
| --- | --- |
| `python -m unittest discover -s tests -v` | 9 test pass sau khi thêm E10 selection; chạy lại lúc bàn giao để xác nhận. |
| `verify_bundle.py` + `git diff --quiet` | 69 file code/config hash khớp manifest; 3 module FCET import từ bundle; tracked source gốc không đổi. |
| Baseline regression 3 JSON thật | Candidate IDs, 41-feature tensor, logits legacy khớp source gốc. |
| `final_E00_20` / `final_E01_20` | 20 query đầu JSON CUB s9, 90% / 80%; cùng `candidate_cache_hash=accd4bdb06e0cc390fc391bfde54567a581c400c120f73e9f42735b06053038b`. Manifest/code hashes có trong cả hai run. Đây là smoke subset. |
| `smoke_E02_synthetic` / `smoke_E03_synthetic` | 2 epoch trên fixture tổng hợp, luồng train/checkpoint/eval thành công; 100% synthetic, không báo benchmark. |
| `smoke_E08_cub_s1` | 10 novel classes, 10 support/class, 0 transferred; support chọn `first` để smoke, không phải fixed official support IDs. |
| `smoke_E09_cub_tiny` | 2 donor classes, 1 novel class, 2 support + 2 transferred = cap4; visual construction không nhận CLIP top-k. |
| `smoke_E10_cub_subset` | 2 class x 4 train images trong manifest, chọn 2 unique/class, tất cả thuộc manifest. |
| `fcet_memory_manifest.py` | E08: 100 memberships/100 unique images/0 transferred; E09: 4/4/2; E10: 4/4/0. Tất cả ảnh nằm dưới train root và không vượt cap. |
| E04 cosine matching tiny | Một query CUB thật được score với 2 class EC; không tải relation/combiner checkpoint. Chưa phải accuracy. |
| E04 cosine base selection tiny | EC JSON được tạo từ 8 train image của manifest. |
| `fcet_profile.py` E00 smoke | `final_E00_20/cost.json`, scope cached candidate/refiner. Không phải runtime toàn pipeline. |
| `fcet_analysis.py summarize --allow-smoke` | Xuất `results/final_smoke_summary/`; cột std để NA khi chỉ có 1 seed. |
| `fcet_runner.py --resume` | Trên `final_E00_20`, trả `resumed=true`, không ghi đè run đã hoàn tất. |
| `fcet_sweep.py` | 17 hàng one-at-a-time; chỉ dry run, không train. |
| `fcet_provenance.py` | Trả exit code 1 đúng dự kiến: chưa có số literature có nguồn và chưa có controlled measured run; không điền số giả. |

Một lần thử E00 bằng Python hệ thống thất bại vì checkpoint NumPy 2 chứa `numpy._core` nhưng Python hệ thống có NumPy 1.24.4. Dùng `env/Scripts/python.exe` trong lệnh bàn giao thì thành công. Một lần `--help` trên PowerShell code page cp1252 lỗi Unicode; đặt `PYTHONIOENCODING=utf-8` thì thành công. Không có benchmark Full mới được chạy.
