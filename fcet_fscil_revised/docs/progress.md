# Trạng thái T01–T10 và E00–E11

**Cập nhật 18/10/2026:** trạng thái dưới đây mô tả implementation/smoke của lần bàn giao đầu, không phải mức đáp ứng reviewer để submit. [Audit mới](PAPER_SUBMISSION_CHECKLIST.md) xác nhận 12 run metadata đều là smoke, cùng các blocker về candidate leakage ở baseline cũ, 5-shot/10-shot, frozen backbone, công thức FRL/selection, common refiner training và seen-class memory loader. Chưa có benchmark measured hợp lệ.

`smoke_passed` chỉ là kiểm tra nhỏ. Không có dòng nào được coi là `measured` benchmark hoặc `analyzed` từ measured runs.

| Task | Trạng thái | Bằng chứng / phần còn thiếu |
| --- | --- | --- |
| T01 | smoke_passed | E00/E01 trên 20 query JSON cũ; E02/E03 trên fixture synthetic; cùng candidate cache hash E00/E01. Chưa có paired train cache thật E02. |
| T02 | smoke_passed | Cosine adapter trong base selection, novel scoring và matching; tiny E04 base EC + matching chạy. Chưa có E04 end-to-end và refiner retrain. |
| T03 | smoke_passed | Loss original khớp source gốc trên fixed batch; hard/soft/margin switches và curve logging. Chưa train lại scorer E05–E07 trên protocol thật. |
| T04 | smoke_passed | E08: 10 CUB novel class support-only, 0 transferred; E09 visual construction tiny 2 donor/1 novel, 2 transferred; E10 random chọn đúng cap/pool. Chưa có paired full pipeline. E11 chưa có switch đầy đủ cho cả description banks tính trước và nhánh class-name online. |
| T05 | implemented | Dry-run one-at-a-time 17 rows; chưa có valid full parent run hoặc sweep measurement. M_tr riêng chưa có trong implementation gốc; chỉ có novel total cap. |
| T06 | implemented | Paired analysis script kiểm tra cùng query IDs/protocol/seed; chưa có E00/E08 paired measured runs, relevance groups/gallery chưa có. |
| T07 | smoke_passed | Count-based all/base/novel, candidate recall, PD, accuracy matrix, NA cho session0; fixture tính tay và smoke s9. Chưa có prediction từng session đủ protocol. |
| T08 | implemented | Provenance/controlled/literature schemas; manuscript/baseline source chưa được xác minh. Chưa có controlled measurement. |
| T09 | implemented | Audit, default mapping, README, command thực; cần xác minh protocol chính thức và checkpoint provenance. |
| T10 | smoke_passed | Cached-refiner profiler E00 s9 20 query; chưa đo decode/backbone/matching/construction hoặc memory toàn pipeline. |

| Experiment | Trạng thái | Ghi chú |
| --- | --- | --- |
| E00 | smoke_passed | KAN checkpoint cũ, strict eval 20 query; 90% chỉ là smoke. |
| E01 | smoke_passed | Argmax raw EC score cùng 20 query; 80% chỉ là smoke. |
| E02 | smoke_passed | MLP train/eval trên fixture tổng hợp, không phải benchmark. |
| E03 | smoke_passed | Linear train/eval trên fixture tổng hợp, không phải benchmark. |
| E04 | smoke_passed | Cosine base EC và matching tiny; chưa full pipeline. |
| E05 | implemented | Hard/no-margin loss switch; chưa train full. |
| E06 | implemented | Soft/no-margin loss switch; chưa train full. |
| E07 | implemented | Hard/with-margin switch; chưa train full. |
| E08 | smoke_passed | Memory construction support-only; chưa paired prediction. |
| E09 | smoke_passed | Visual construction tiny; chưa paired prediction. |
| E10 | smoke_passed | Random base EC 2 classes x 2 selected; chưa downstream. |
| E11 | todo | Chưa audit xong các nhánh description bank và class-name prompt cùng tham gia construction; chưa triển khai full description-vs-class-name control. |

Thiếu để đo benchmark: protocol file chính thức, support manifests theo seed/session, train/validation refiner cache hợp lệ, full run E00 strict theo từng session, lineage của checkpoint cũ và downstream rebuild cho từng ablation. Ảnh/weights có trên máy nhưng chưa đủ để gán kết quả paper.
