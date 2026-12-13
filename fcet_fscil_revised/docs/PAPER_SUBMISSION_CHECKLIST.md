# Đối chiếu reviewer và kế hoạch hoàn thiện paper FCET FSCIL

Ngày kiểm tra: 18/10/2026. **Bộ kết quả trong thư mục revised hiện chưa đủ để đưa vào paper như benchmark đã tái lập.** Có 12 run metadata, tất cả là smoke; các thư mục E04/E08/E09/E10 mới chứa artifact kiểm tra từng stage. Chín test hiện có vẫn pass, nhưng chưa kiểm tra các bất nhất giữa manuscript, protocol và toàn pipeline dưới đây.

## 1. Nguồn và cách hiểu yêu cầu

Đã đọc đầy đủ phần reviewer trong `D:/SteamLibrary/Reviewer idea.docx`, đối chiếu bản `Reviewer%20idea.docx`, checklist triển khai và code/artifact hiện tại. Bản thứ hai chứa thêm **Thẻ 2 là kế hoạch tổng hợp**, không phải toàn bộ lời reviewer. Các dòng tiếng Việt sau dấu mũi tên là ghi chú tác giả; chúng không phải kết luận đã được chứng minh bằng thí nghiệm. Grid, số seed và các biến thể bổ sung trong kế hoạch dưới đây là khuyến nghị thực hiện, trừ khi ghi rõ reviewer yêu cầu.

Tìm thấy bốn PDF tên `ACML_jounal*.pdf`. Báo cáo này đối chiếu **`D:/SteamLibrary/ACML_jounal (2).pdf`**, 20 trang, vì nội dung và các số CUB 71.23/60.30 khớp reviewer. Chưa có xác nhận đây là bản cuối cùng tác giả muốn submit. Đã đọc text toàn bộ và kiểm tra hình ảnh các trang 8–14 chứa công thức, protocol và Tables 1–5. Hash nguồn và bằng chứng kiểm tra ở `submission_audit_2026-10-18/`.

## 2. Các vấn đề phải xử lý trước khi chạy benchmark dài

### B01 Candidate dùng nhãn đúng trong baseline cũ

`train/kan_fusion_ranker.py` gốc gọi candidate builder với `force_include_key=true_key` trong cả train và evaluate. Đây là truy cập nhãn query để thay đổi không gian prediction. Trong JSON CUB s9 có **938/5.494 query (17,07%)** thay candidate list khi bật cách làm cũ; với JSON base s0 được kiểm tra là **210/2.864 (7,33%)**. Candidate recall strict tương ứng là 82,93% và 92,67%; đây chỉ là diagnostic về candidate, **không phải accuracy model**.

Bản revised đã bỏ việc ép nhãn ở strict evaluation. Tuy nhiên, checkpoint cũ có thể đã train/eval theo cách cũ và chưa có provenance để chứng minh bảng paper không bị ảnh hưởng. Phải truy lại nguồn từng con số; evaluate lại tất cả session theo candidate hợp lệ và train lại refiner nếu cache training/split không hợp lệ. Không gộp strict E00 mới và legacy E00 thành cùng baseline. Test regression hiện chỉ so candidate feature cũ/mới rồi chạy **cùng một model đã load** trên hai tensor bằng nhau; chưa chứng minh image → scorer → memory → prediction toàn pipeline tương đương.

### B02 Protocol paper là 5 shot còn script mặc định là 10 shot

PDF trang 11 ghi CIFAR: 60 base, 8 session × 5 novel, 5-shot; CUB/ImageNet-R: 100 base, 10 session × 10 novel, **5-shot**. `Ec_synthesizer.py` mặc định `n_shots=10`; các smoke E08 đã chạy cũng dùng 10 ảnh. Không được dùng chúng làm bằng chứng 5-shot. Phải khóa class order và support IDs chính thức, truyền `--n_shots 5`, dùng cùng IDs cho các cặp ablation. Map CUB sinh từ thứ tự tên folder hiện có chưa tự chứng minh đúng class order nghiên cứu.

Trang 12 còn ghi Adam 80 epochs, LR 1e-4 cho CIFAR/CUB và 1e-6 cho ImageNet-R, batch 100/64/64. CLI hiện mặc định batch 1024 và LR 1e-4, không tự resolve default theo dataset. Tham số có thể đã được override trong run cũ, nên cần config/log thật để xác minh; không coi default source là bằng chứng setting đã dùng trong paper.

### B03 Paper mô tả frozen extractor nhưng scorer training cập nhật backbone

PDF trang 4, 6–7 mô tả frozen encoder và chỉ train relation head. `backbone/feature_extract.py` hiện để **22.063.104 parameter ResNet trainable**, cộng projector **1.049.088 parameter**. `train/main.py` đưa các parameter này vào optimizer. Khi train E05/E06 theo code hiện tại, backbone có thể thay theo loss; vì vậy không thể quy toàn bộ gain cho fuzzy objective trên cùng features.

Phải xác định phương pháp thực sự đã tạo bảng cũ. Nếu chọn frozen features để thực hiện controlled scorer ablation, cố định cùng backbone checkpoint và kiểm tra cả gradient, optimizer và BatchNorm running statistics. Chỉ đặt `requires_grad=False` chưa đủ nếu backbone vẫn ở `.train()`. Nếu giữ base fine-tuning trong phương pháp chính, mô tả đúng và có đối chứng cố định features riêng. Không âm thầm thay protocol chỉ để khớp mô tả.

### B04 FRL trong code chưa khớp Eq. 10

PDF dùng negative margin `0.5*relu(score-alpha_max)^2`. `backbone/loss.py` dùng **`alpha`** làm ngưỡng penalty. Soft target code có dạng `alpha + alpha_soft * hybrid`; để khớp Eq. 6 cần mapping `alpha_max = alpha + alpha_soft`, còn positive upper target đang hardcode `gamma=0.987`.

Với default CLI alpha=0.05, alpha_soft=0.2, alpha_max theo target là 0.25 nhưng code penalty bắt đầu ở 0.05. Đây là khác biệt công thức thật, không phải chỉ khác tên config. Phải chọn phiên bản khớp phương pháp, lưu legacy và phiên bản sửa riêng, rồi retrain scorer/downstream tương ứng. Gamma của **loss weighting KAN** không phải gamma upper target của FRL. E05 hiện là **hard-target MSE/no-margin**, không phải BCE comparator.

### B05 Base selection chưa triển khai đúng công thức paper

PDF Eq. 12–15 chọn theo `Rep(x) * Sup(x)` với threshold tau. `Ec_generate.py::compute_class_rankings` hiện chỉ xếp theo mean intra-class similarity (Rep); chưa có support-ratio factor. Nếu paper tiếp tục claim công thức Rep×Sup, phải có implementation và run tương ứng; nếu method thực tế chỉ dùng Rep, phải sửa Method và mô tả ablation. E10 random phải đối chiếu đúng selection thật, cùng pool và M_c.

### B06 Novel construction khác Eq. 17–21 và prior không chỉ có một nhánh

PDF mô tả U là mean similarity support-image ↔ base-description và transfer score U×R. Synthesizer thật dùng text/image blend, voting, segments, magnitude/Borda z-score và dedup. Mỗi phần phải được mô tả đúng hoặc đưa code về đúng phương pháp muốn báo cáo.

Quan trọng: kết luận cũ rằng “Full đã dùng class-name nên E11 không áp dụng” **chưa đầy đủ**. `src/process_embeddings.py` dùng global/part descriptions; `clip_topk_incre_class.py` đọc các bank `_final.json`/`_global.json`; đồng thời `Ec_synthesizer.CLIPExtractor.get_text_feat` có nhánh class-name prompt. Tùy đường chạy, construction có thể dùng cả prior description đã tính trước và class-name text. E11 phải thay đúng tất cả nhánh description đang active, cùng checkpoint CLIP và cùng rule retrieval; chưa có switch hoàn chỉnh hiện nay.

### B07 Cùng checkpoint nhưng scorer khác giữa các stage

Combiner ở train/base selection dùng sigmoid(z), còn query/novel dùng sigmoid(z/0.5). Probe cùng `score_combiner_full.pth` và cùng ba input scores xác nhận output lệch tối đa **0.07006** trong fixed fixture. Novel EC scorer còn L2-normalize ba stream feature, trong khi base selection/matching hiện không đồng nhất normalization.

Cần một scorer/preprocessing contract rõ và regression với cùng fixed image batch qua từng stage. Nếu đây là thiết kế có chủ đích, phải công bố và dùng nhất quán ở mọi ablation; nếu là bug, tách kết quả cũ với kết quả sửa. Không dùng checkpoint khớp shape để suy ra score khớp.

### B08 KAN MLP chưa là đối chứng công bằng về training

`train_kan_ranker` dùng label smoothing 0.1, sample weights, modality auxiliary loss, gradient accumulation/clip, scheduler và chọn best validation accuracy. `fcet_runner.train_refiner` cho MLP/Linear dùng CE thường, không các thành phần trên, optimizer step từng sample và chọn best validation loss. Runner hiện chỉ load KAN cũ, không train KAN qua cùng interface đó.

Cần train mới KAN/MLP/Linear với cùng eligible train IDs, validation IDs, normalization, update policy và ngân sách; dùng objective/scheduler chung nếu khả thi. Regularizer riêng cho kiến trúc phải là override được ghi, tuning budget tương đương, không quy mọi khác biệt cho kiến trúc. Cần held-out base classes/pseudo-novel episodes để chứng minh generalization sang class mới. KAN thật xử lý feature **từng candidate**, attention nằm giữa modalities của candidate đó; input không chỉ là vector top-K raw matching scores như Eq. 24–25 đang mô tả.

### B09 Loader có thể bỏ qua novel EC

`predict_all.get_class_exemplars_from_ec_json` đọc `Ec_all_classes.json` và return ngay nếu file tồn tại. Probe tạo cả file tổng hợp base và file novel riêng: loader chỉ trả về base. Vì vậy thêm novel JSON vào thư mục base không đủ để tạo seen-class memory. Phải tạo snapshot EC đầy đủ theo session, xác nhận class IDs bằng toàn bộ seen classes và loader thực sự nạp snapshot ấy.

Trong inference, JSON được chuyển thành path rồi lấy segment representatives; các trường `weight`/few-shot emphasis không được dùng làm trọng số matching. Khi báo budget phải ghi cả stored memberships và số exemplar thật được score, thay vì coi hai số này bằng nhau.

Ví dụ EC có 30 ảnh lưu nhưng `num_segments=5` có thể chỉ lấy tối đa 15 representatives để score. Một nhãn “size=15” trong Table 3 chưa cho biết đó là stored memory hay số ảnh được match; cần đối chiếu run của hàng đó.

### B10 README và runner chưa nối thành pipeline benchmark hoàn chỉnh

Runner hiện chỉ nhận E00–E03; E04–E10 mới có stage switches. E08 construction chưa tự sinh `run.json`/predictions hợp đồng để chạy paired analysis. Ngoài ra `predict_all.py` khi không cấp CLIP JSON xuất `top_k` ở top level, còn candidate builder đòi `final_topk`/`global_topk`: probe một record hợp lệ kiểu này bị loại, không tạo group. Các lệnh matching không CLIP trong README chưa tự nối được vào refiner runner.

Đường dẫn cũng khác quy ước: `fcet_runner.resolve`/`fcet_lineage.resolve` hiểu relative từ repo root, còn stage scripts thường hiểu từ CWD. Probe `../../weights/backbone_full.pth` trong lineage resolve ra `C:/Users/FPT SHOP/weights/...`, sai checkpoint thật. Dùng đường dẫn tuyệt đối trong command chuẩn bị paper. Không chạy nguyên cụm lệnh stage cũ rồi xem đó là complete benchmark.

### B11 Benchmark metadata chưa phải validator protocol

`status=protocol_verified`/`verified` hiện là giá trị JSON do người dùng điền. Hash chỉ chứng minh nội dung file không đổi, không chứng minh split đúng. Runner có thể bỏ record không tạo được group; `predict_all` bỏ query lỗi rồi tính accuracy trên số còn lại. Phải fail hoặc báo coverage so với **query manifest đầy đủ**, kiểm tra duplicate IDs, support/test overlap, seen label space và missing samples trước khi gán run measured. Scorer CLI chưa có seed đầy đủ hoặc resume optimizer/scheduler; resume hiện chỉ bỏ qua refiner run đã hoàn thành. Chưa sẵn sàng chạy ma trận dài có thể tái lập/resume.

### B12 Budget của bản revised đã đổi so với code cũ

Code cũ cho tối đa 30 donor ảnh rồi cộng support; bản revised áp 30 là **total novel cap**. Đây là một sửa đổi phương pháp/budget cần tên rõ. Với paper phải khóa riêng M_c, M_tr và M_total; không so E00 cũ và E08 mới khi đồng thời thay cả cap rule. Cần ghi unique images, logical memberships, actual scored pairs và fallback.

## 3. Những lỗi bảng và claim phải sửa

Đây là kiểm tra nội bộ PDF đã nêu, chưa xác thực từng số baseline với paper gốc:

| Vị trí | Phát hiện đã xác nhận | Việc cần làm |
| --- | --- | --- |
| Table 1 CUB | Dòng FCET A_avg ghi 64.72; mean 11 session in trong bảng = **64.35545 ≈ 64.36** | Tính lại từ predictions/counts, đồng bộ abstract/table/figure; chênh lệch này lớn hơn sai số làm tròn 0.01 |
| Table 4 | Caption ghi CIFAR-100/10 session, discussion nói CUB; dòng Full trùng CUB Table 1 | Xác minh dataset gốc và đổi caption/row data tương ứng |
| Table 4 CLIP | 52.03 − 39.16 = **12.87 pp**, bảng ghi 12.05 | Truy artifact, sửa cả curve và PD |
| Table 4 claim | Có CLIP zero-shot và Full, không có Full without CLIP construction | Chạy E09; không gọi zero-shot-vs-Full là ablation prior |
| Table 3 | Hàng prototype là TOPIC method khác; không phải prototype nội bộ cùng backbone/protocol. Không có hàng no-transfer | Bổ sung prototype controlled và E08; không suy gain representation/transfer từ bảng hiện có |
| Tables 2 và 5 | FACT trên CIFAR là 74.60/52.10 ở Table 2 nhưng 77.10/56.94 ở Table 5 | Xác minh nguồn/setting từng dòng và thống nhất hoặc đánh dấu khác protocol |
| Tables 1–2/related work | Có CLOSER (2024) và Flexi-FSCIL (2025) trong bản PDF | Không tự kết luận reviewer đúng rằng không có bài 2024–2025; chỉ rõ bài nào đã có, kiểm chứng nguồn, xem còn baseline phù hợp bị thiếu |
| Results/Conclusion | PD nhỏ được diễn giải như reduced catastrophic forgetting; chưa có base-retention trajectory | Thêm base/novel metrics và R[t,j], giới hạn claim theo kết quả thật |
| Efficiency | Paper ghi RTX 3090; smoke mới chạy trên máy RTX 3050 Ti và profiler chủ yếu CPU | Ghi đúng máy của từng phép đo, không chuyển số timing giữa hai máy |

Các số 90%/80% từ 20 query và 100% synthetic **không đi vào bảng paper**. Số cũ reviewer nhắc (PD 7.35/10.93/7.70) chỉ được giữ sau khi truy được đúng run, split, version và tính lại metric.

## 4. Những thí nghiệm cần chạy để có bằng chứng submit

### Bộ chính

| Nhóm | Cấu hình | Câu hỏi reviewer | Việc phải chạy |
| --- | --- | --- | --- |
| Full | E00 | Mốc tái lập và accuracy/stability | Ba dataset, toàn bộ session, protocol 5-shot đúng paper, lưu predictions/memory/checkpoint |
| Refiner | E01 none, E02 MLP; E03 Linear ưu tiên thêm | Gain của KAN, generalization và giá tính toán | Cùng candidate cache với E00; train cùng policy; evaluate mọi seen class ở mỗi session |
| Scorer | E04 cosine | Learned scorer hơn metric đơn giản bao nhiêu | Cùng backbone/features; không train learned loss ở E04; tạo lại memory/matching/candidate caches phụ thuộc |
| FRL | E05 hard/no-margin, E06 soft/no-margin; E07 hard/margin thêm | Soft target và margin đóng góp độc lập | Cùng architecture/scorer initialization/sampler/features; train lại scorer rồi các dependency thực sự đổi |
| Transfer | E08 no transferred exemplars | Mượn ảnh có giúp hay gây hại | Cùng support IDs; novel memory support-only; evaluate và so paired E00/E08 |
| Prior | E09 visual construction | CLIP trong xây memory đóng góp gì | Tắt mọi nguồn CLIP ở stage construction được claim; giữ các cap/rules và audit call/dependency |
| Selection | E10 random | Lợi ích selection thật | Cùng base pool/M_c; xây lại memory phụ thuộc và prediction |
| Representation | Prototype mean-feature nội bộ | Gain do exemplar representation hay backbone/prior | Cùng features/protocol, ghi actual bytes; prototype không phải lưu ảnh cho bằng exemplar |

E03/E07/E11 là P1 theo checklist triển khai; nhiều reviewer vẫn hỏi Linear và prompt nên nên đưa vào nếu giữ các claim đó. E11 class-name vs description chỉ có nghĩa sau khi biết Full dùng prior nào. Một comparator **cùng architecture nhưng BCE** rất hữu ích cho R7.1; nếu chạy thì đặt tên riêng, vì E05 hiện vẫn MSE. Margin-only, random-donor, medoid, segment/diversity off là mở rộng của kế hoạch Thẻ 2, không tự động trở thành tất cả yêu cầu bắt buộc của reviewer.

### Số seed và khối lượng

Khuyến nghị **3 seed độc lập**, ví dụ 0/1/2; đây là kế hoạch đề xuất, không phải số seed reviewer đã quy định. Fixed backbone/checkpoint và support draw phải trùng giữa các variant trong từng seed. Một seed không báo std=0 như bằng chứng ổn định.

- P0 theo checklist: **E00/E01/E02/E04/E05/E06/E08/E09/E10 = 9 cấu hình**.
- Nếu phủ đủ 3 dataset × 3 seed: **81 campaign cấu hình–dataset–seed**; 9 session CIFAR + 11 CUB + 11 ImageNet-R tạo **837 session evaluations**. Không phải 837 lần train backbone và không chạy lại E00 cho từng reviewer.
- Thêm E03/E07/E11 toàn bộ: tổng **108 campaign, 1.116 session evaluations**. Prototype/BCE/sensitivity là nhóm khác, không nằm trong số này.
- Reviewer không ấn định mọi ablation phải phủ cả ba dataset. Có thể làm ablation sâu trên CUB và xác nhận kết luận chính trên hai dataset còn lại, nhưng phải nêu phạm vi bằng chứng, không claim khái quát vượt phần đã đo.

File `submission_audit_2026-10-18/experiment_campaigns.csv` liệt kê kế hoạch 81 P0 + 27 P1, đều là planned/blocked; không phải kết quả. Chạy một GPU tuần tự sau khi các blocker được xử lý và một campaign pilot đúng protocol đã pass.

### Dependency và thứ tự chạy

1. Chốt phiên bản Method và protocol từ B01–B12, khóa class order, base train/validation/query manifests, 5 support IDs/class/session/seed và checksum checkpoint.
2. Tái lập E00 strict một seed trên **tất cả session** của CUB. Xác nhận candidate recall, query coverage và class/memory set trước khi nhân seed/dataset.
3. Xây candidate train/validation cache từ base train/validation/pseudo-novel hợp lệ. Train KAN/MLP/Linear từ cùng cache/policy. Tuyệt đối không train refiner từ `output_json/session/test/`.
4. Chạy E01/E02/E03 từ upstream E00. Scorer/loss đổi thì scorer/memory/matching/candidate/refiner dependencies phải tạo lại; backbone cache chỉ tái dùng khi checkpoint và preprocessing giữ nguyên.
5. Chạy E08/E09/E10 và prototype; lưu membership manifest. Với refiner base-only, giữ đúng update policy: chỉ retrain khi training cache theo policy đó đổi, không thích nghi bằng novel-test labels.
6. Từ predictions paired E00/E08 tính negative transfer theo novel class, semantic relevance nhóm **xác định trước khi xem test gain**, donor confusion cả novel→base và base→novel, gallery query/support/donor thật.
7. Sweep one-at-a-time M_c, M_tr, K_rel, K_cls, tau và tham số FRL đã mapping đúng. Thấp/default/cao; M_tr có 0; K_cls có 1; không lấy test để chọn final hyperparameter. Tau vote-count, tau consistency và dedup threshold không được gộp thành một biến.
8. Đo tài nguyên trong các run: decode/backbone/matching/refiner/construction riêng; end-to-end và cached-feature; batch1 và throughput batch cố định; warmup/synchronize, RAM/GPU peaks, actual bytes. Lấy E00/E02/prototype và các budget/session đại diện.
9. Aggregate theo seed/protocol, tạo bảng/hình và cập nhật manuscript/response matrix theo artifact thật.

## 5. Bảng và hình cần có trong bản submit

| Deliverable | Nội dung tối thiểu | Nguồn số liệu |
| --- | --- | --- |
| Main benchmark table | A0, từng session, A_T, A_avg, PD; mean/std và n_seeds; 3 dataset | Predictions + correct/query counts |
| Refiner table | None/Linear/MLP/KAN; all/base/novel, candidate recall, accuracy conditional, params và latency | Cùng candidate-cache hash và train lineage |
| Scorer/FRL table | Full/cosine/hard-no-margin/soft-no-margin; hard-margin/BCE nếu chạy | Scorer checkpoints + pair/loss logs + downstream runs |
| Transfer/selection table | Full/E08/E09/E10; actual M_c/M_tr/caps/fallbacks | Memory manifests + predictions |
| Controlled representation table | Prototype và exemplar/random/Full trên cùng features/protocol | Actual image/feature/model bytes |
| Sensitivity plots | Accuracy/PD và realized memory/latency theo từng parameter | Sweep manifest và valid runs |
| Retention plots | All/base/novel theo session; R[t,j], base decline | Cùng seen label space, không đánh giá riêng base label space để thay metric chính |
| Failure analysis | Per-class delta, relevance, confusion donor, gain/harm counts và gallery | E00/E08 cùng query set/seed/support |
| Efficiency table/plots | Latency/scalability/storage theo session và budget | Cùng hardware/precision/batch/protocol đo |
| Baseline provenance | Nguồn/table/year, reported/reproduced, backbone/pretraining/resolution/memory/prior/protocol | Paper hoặc run thật của từng method |

Runtime profiler hiện chỉ đo cached refiner; p50/p95 đang tính trên **mean latency của các pass**, chưa phải tail latency từng query. `storage_cost.json` mới đếm byte ảnh, chưa bao phủ toàn deployable state. Không dùng chúng như số toàn pipeline. UMAP/t-SNE chỉ là hình phụ, không chứng minh distribution reconstruction hoặc không có negative transfer.

## 6. Các việc sửa manuscript không cần thêm training

- Mở rộng abstract từ bằng chứng đã xác minh; phân biệt absolute recognition và retention. PD dùng đơn vị **percentage points**.
- Viết đúng architecture, actual 41-feature KAN inputs, preprocessing, normalization, train/frozen policy, loss và symbol mapping; ghi train/update policy của refiner.
- Thay câu ngụ ý đã chạy lại baseline nếu số thực tế được trích từ paper. Tách literature table và controlled experiments. Không cần ép mọi SOTA memory-free phải lưu ảnh như FCET.
- Figure 1/2 captions giải thích stage, dữ liệu train/query, frozen/trainable và nơi chuyển base→novel; Figure 3 phải khớp construction thật.
- Sửa Table 4 và Table 3 theo mục 3; đồng bộ Table 2/Table 5, references và số lấy trong abstract/conclusion.
- Rà các citation reviewer đề xuất theo độ liên quan, xác minh paper/DOI khi thực hiện vòng related work. Không tự tạo thêm benchmark Re-ID, segmentation, restoration hay diffusion để đáp ứng đề nghị bàn luận tài liệu. Không kết luận mọi citation đề xuất đều không liên quan khi chưa đọc.
- Nếu giữ claim output là likelihood/probability hoặc calibrated uncertainty, thêm calibration trên validation hợp lệ (ví dụ reliability/ECE/Brier hoặc phương pháp phù hợp); nếu chỉ fuzzy consistency thì mô tả đúng phạm vi và không gọi calibrated probability. R7 mô tả BCE chưa khớp code hiện có, cần giải thích bằng công thức thực.
- Sửa paper organization, câu dưới Eq. 13/24, typo, caption và các câu kết luận nguyên nhân global CLIP/local feature khi chưa có đối chứng. Việc loài chim giống nhau không tự chứng minh nguyên nhân của lỗi model.

`reviewer_requirement_matrix.csv` trong thư mục audit ánh xạ từng mục reviewer sang task, bằng chứng còn thiếu và loại công việc; dùng làm response matrix nội bộ. Các yêu cầu trùng chỉ cần một thí nghiệm tốt, rồi viện dẫn nó ở nhiều câu trả lời.

## 7. Lệnh đang chạy được và điều kiện trước benchmark

Các đường dẫn dưới đây là tuyệt đối để tránh lỗi quy ước CWD/repo root. Chúng chỉ kiểm tra tính toàn vẹn, tests và kết quả smoke sẵn có.

```powershell
$paperRepo = 'C:\Users\FPT SHOP\CODING PROBLEM\LLM via FSCIL'
$paperBundle = Join-Path $paperRepo 'fcet_fscil_revised'
$paperCode = Join-Path $paperBundle 'code'
$paperPython = Join-Path $paperRepo 'env\Scripts\python.exe'
$env:PYTHONIOENCODING = 'utf-8'
Set-Location $paperCode
& $paperPython verify_bundle.py
& $paperPython -m unittest discover -s tests -v
& $paperPython fcet_provenance.py
```

`fcet_provenance.py` hiện phải báo chưa có literature/controlled measurements đủ nguồn; exit 1 ở bước này là bằng chứng bảng còn trống, không phải lý do để đổi status thủ công.

Có thể inspect smoke hoặc chạy lại E00/E01 theo README, nhưng thêm `--purpose benchmark` chưa giải quyết B01–B12. **Chưa có command một lệnh hợp lệ nối E04–E10 thành full benchmark, chưa có common KAN/MLP trainer và resume training dài**. Không cung cấp command giả cho các module chưa có. Phần triển khai này phải hoàn thiện trước khi khởi động danh sách campaign.

## 8. Điều kiện chốt số cho paper

- [ ] Bản manuscript được xác nhận và tất cả công thức khớp đúng source dùng để đo.
- [ ] Protocol/class order/support IDs/seed được khóa; 5-shot khớp paper; không có query leakage.
- [ ] E00 legacy/strict và các bug-fix variants được định danh riêng, có provenance cho từng số cũ dùng lại.
- [ ] Scorer, normalization, memory cap và seen-class snapshot thống nhất qua các stage.
- [ ] KAN–MLP dùng cùng train/cache/update/tuning policy; chưa lấy synthetic làm kết quả thật.
- [ ] Từng cặp ablation chỉ thay yếu tố đang kiểm tra, dependencies đúng và query coverage đầy đủ.
- [ ] Có main benchmark, P0 ablations, controlled prototype, negative-transfer, sensitivity và efficiency theo claim giữ trong paper.
- [ ] Có mean/std theo seed độc lập hoặc công bố rõ giới hạn một seed; NA đúng ở subset rỗng.
- [ ] Mỗi table/figure có run ID hoặc source chính xác, không trộn reported với reproduced.
- [ ] Các phép tính A_avg/PD đúng và nhất quán giữa tables/text/abstract.
- [ ] Claim novelty, stability, accuracy và lightweight phù hợp bằng chứng; related work/captions/proofreading hoàn tất.

Trạng thái ngày 18/10/2026: **chưa đạt các điều kiện chốt benchmark**. Công việc tiếp theo là giải quyết các blocker về tính đúng và khả năng tái lập, sau đó mới chạy campaign theo thứ tự ở mục 4.
