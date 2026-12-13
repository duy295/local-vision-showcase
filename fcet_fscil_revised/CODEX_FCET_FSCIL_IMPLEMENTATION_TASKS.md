# Danh mục triển khai code và thí nghiệm cho FCET FSCIL

## Hướng dẫn giao việc cho Codex

Hãy tạo folder mới `fcet_fscil_revised/` tại root của repository FCET-FSCIL hiện tại và triển khai các yêu cầu trong file này vào bản code riêng bên trong `fcet_fscil_revised/code/`. Bắt đầu bằng việc đọc hướng dẫn của repo, tìm các module đang chạy thật, kiểm tra baseline và các ablation đã có. Sau đó sửa bản code trong folder mới, bổ sung cấu hình, logging, evaluation và các phép kiểm tra cần thiết. Giữ nguyên các file code gốc. Hoàn thành code có thể chạy cùng lệnh tái lập; không chỉ trả lại một kế hoạch.

File gồm **10 danh mục đã gộp yêu cầu trùng của 9 reviewer**. Đây là đặc tả triển khai; các tên config, output và interface dưới đây là đề xuất để ánh xạ vào repo, không phải khẳng định repo đã có chúng. Công thức hiện tại, tensor shapes, checkpoint và protocol phải lấy từ implementation thật.

Ưu tiên giữ phương pháp hiện tại: feature extractor frozen theo cấu hình gốc, scorer nhẹ, exemplar memory, CLIP prior và KAN refinement. Thêm đối chứng qua config. Mỗi thay đổi có thể kiểm tra độc lập và giữ được đường chạy Full cũ.

**Chế độ mặc định khi nhận file:** triển khai, chạy các kiểm tra phù hợp, chạy smoke test nhỏ nếu đủ dữ liệu, và tạo lệnh cùng manifest cho thí nghiệm đầy đủ. Không tự khởi chạy toàn bộ ma trận training dài. Khi được yêu cầu chạy thí nghiệm đầy đủ, dùng cùng manifest, chạy tuần tự trên một GPU và hỗ trợ resume.

### Ba loại việc phải phân biệt

| Loại | Codex cần làm | Bằng chứng hoàn thành |
| --- | --- | --- |
| Triển khai | Sửa code và config, giữ backward compatibility | Diff, kiểm tra, lệnh chạy |
| Đo thực nghiệm | Train hoặc evaluate đúng biến thể trên dữ liệu thật | Config, checkpoint, predictions và metrics |
| Phân tích | Tính lại metric, ghép run, xuất bảng và hình | Input run IDs, script và output |

Không đánh dấu một thí nghiệm đã đo chỉ vì config đã được tạo. Kết quả synthetic hoặc smoke test phải nằm ngoài bảng benchmark.

## 0 Kiểm tra repo và baseline trước khi sửa

### Việc cần làm

1. Đọc `AGENTS.md` và hướng dẫn dự án nếu có. Kiểm tra git status; giữ nguyên các sửa đổi sẵn có của người dùng. Ghi hash các source files cần dùng trước khi tạo bản chỉnh sửa riêng.
2. Tìm entrypoint train và evaluate; module feature extraction, pair representation, fuzzy scorer, FRL, sampler, memory construction, CLIP retrieval và KAN.
3. Xác định đường dữ liệu từ image tới feature, pair score, class score, candidate inputs, refiner output và class prediction.
4. Tìm KAN–MLP runs và các ablation đã có. Kiểm tra config, seed, support IDs, checkpoint, candidate inputs và metric trước khi tái dùng.
5. Ghi default thật theo dataset; kiểm tra parameter nào hardcoded, tên nào đang dùng khác ký hiệu paper.
6. Ghi rõ module nào được train, frozen hoặc cập nhật ở mỗi session; xác định ảnh mượn có được dùng để train với nhãn novel hay chỉ dùng làm evidence.
7. Kiểm tra dataset, checkpoint, CLIP weights và description files có sẵn. Nếu thiếu, ghi rõ mục bị thiếu và tiếp tục phần triển khai không phụ thuộc vào nó.
8. Tạo folder bàn giao theo mục 1.0; copy source code và dependencies nội bộ cần thiết từ trạng thái working tree hiện tại, rồi chỉ chỉnh sửa bản copy. Không chỉ copy từ git HEAD nếu người dùng có sửa đổi chưa commit.

### Đầu ra

- `docs/implementation_audit.md`: bản đồ module thật, công thức và tensor shapes, defaults, vấn đề cần xử lý.
- `docs/existing_runs.csv`: run ID, dataset, seed, biến thể, artifact tìm được, mức có thể dùng lại và lý do.
- `configs/full_resolved_<dataset>.yaml` hoặc định dạng tương đương: baseline thật đã resolve.

### Tiêu chí hoàn thành

Có một batch kiểm tra cho thấy đường chạy Full trước và sau refactor cho cùng score, candidate IDs và prediction trong tolerance đã công bố. Giữ nguyên checkpoint, chế độ eval, preprocessing và precision khi kiểm tra. Nếu phát hiện bug trong baseline, ghi rõ và tách kết quả baseline cũ với kết quả sau sửa; không thay ngầm số liệu E00.

## 1 Hợp đồng chung cho mọi danh mục

### 1.0 Folder riêng chứa phiên bản code đã chỉnh sửa

**Yêu cầu bắt buộc:** toàn bộ code đã sửa hoặc thêm mới phải nằm trong `fcet_fscil_revised/code/`. Folder này giữ cấu trúc đường dẫn tương đối của repo gốc để đối chiếu từng file. Bản gốc dùng làm baseline và nguồn đọc; không ghi đè source code gốc khi triển khai các danh mục T01–T10.

| Đường dẫn từ root của repo gốc | Nội dung |
| --- | --- |
| `fcet_fscil_revised/README.md` | Hướng dẫn cài dependencies, đường dẫn dữ liệu, chạy bản mới và đối chiếu baseline |
| `fcet_fscil_revised/CODEX_FCET_FSCIL_IMPLEMENTATION_TASKS.md` | Bản yêu cầu đang thực hiện |
| `fcet_fscil_revised/code/` | Phiên bản source code đã chỉnh sửa cùng các module nội bộ cần để chạy |
| `fcet_fscil_revised/code/configs/` | Full và ablation configs nếu repo dùng thư mục configs; tên khác thì giữ cấu trúc thật |
| `fcet_fscil_revised/code/tests/` | Các kiểm tra của bản mới nếu phù hợp cấu trúc repo |
| `fcet_fscil_revised/docs/` | Audit, implementation details, reproduction commands và kết quả kiểm tra |
| `fcet_fscil_revised/runs/` | Checkpoints mới, predictions, resolved configs và log theo run ID |
| `fcet_fscil_revised/results/` | Bảng CSV, hình, summary và các phân tích thực nghiệm |
| `fcet_fscil_revised/changes_manifest.csv` | Danh sách file modified, added và dependency copied unchanged |
| `fcet_fscil_revised/patches/changes.diff` | Diff giữa source gốc và bản mới, chỉ gồm code/config thay đổi |

**Quy tắc copy và chỉnh sửa**

1. Copy các source files, package metadata, config, scripts và dependencies nội bộ cần để chạy; giữ nguyên relative path. Ví dụ file gốc `models/scorer.py` có bản chỉnh sửa tại `fcet_fscil_revised/code/models/scorer.py`. Đây là ví dụ đường dẫn, không giả định repo có module này.
2. Folder `code/` phải là bản code chạy được khi dependencies và dữ liệu được cung cấp. Nếu chỉ copy các file bị sửa làm thiếu module, copy thêm các module không đổi cần thiết và đánh dấu `copied_unchanged` trong manifest.
3. Không copy đệ quy chính folder bàn giao, git metadata, virtual environment, datasets, checkpoint lớn hoặc run outputs cũ vào `code/`. Dùng đường dẫn dữ liệu/checkpoint ngoài folder qua config đã resolve. Run outputs mới chỉ ghi vào `runs/` hoặc `results/` của bản mới.
4. Giữ E00 original để đối chiếu; E00 trong bản mới phải vượt baseline regression check trước khi kết luận các ablation tương đương về điều kiện upstream.
5. Nếu folder mới đã tồn tại, kiểm tra README, manifest và source hashes để resume đúng phiên bản. Không ghi đè các run đã hoàn tất hoặc các file có thay đổi không thuộc lượt triển khai hiện tại.
6. Không chia source thành mười bản copy theo T01–T10. Các danh mục dùng chung một bản code mới, còn khác biệt E00–E11 được điều khiển bằng config.

**Manifest của các file**

`changes_manifest.csv` có các cột `source_relative_path`, `revised_relative_path`, `action`, `task_ids`, `reason`, `source_sha256`, `revised_sha256`, `verification_status`.

- `modified`: có file tương ứng trong repo gốc và nội dung bản mới đã thay đổi.
- `added`: file code/config mới, source hash để trống.
- `copied_unchanged`: module hoặc dependency nội bộ cần chạy nhưng không chỉnh sửa.
- Một file có thể phục vụ nhiều task IDs; không nhân bản file để ghi riêng từng task.

`changes.diff` phục vụ đối chiếu và áp dụng thủ công sau này; không tự apply patch lên repo gốc trong task này. Manifest và diff phải phản ánh nội dung thật đang bàn giao.

**Quy tắc đường dẫn trong phần còn lại của file**

- Mọi đường dẫn source, config và tests chưa ghi prefix được hiểu nằm trong `fcet_fscil_revised/code/`.
- `docs/...` được hiểu nằm trong `fcet_fscil_revised/docs/`.
- Artifact theo từng run nằm trong `fcet_fscil_revised/runs/<run_id>/`; các bảng/hình tổng hợp nằm trong `fcet_fscil_revised/results/`.
- Resolve đường dẫn dựa trên repo root và bundle root đã xác định, không dựa tùy ý vào current working directory. File dữ liệu hoặc checkpoint cũ ngoài bundle chỉ được đọc; không ghi log hoặc cache mới vào thư mục source gốc.

**Kiểm tra bản code mới**

Chạy từ `fcet_fscil_revised/code/` với entrypoint thật của bản mới. Kiểm tra các module thuộc FCET-FSCIL được import từ bản này, không âm thầm dùng source gốc do PYTHONPATH, editable install hoặc sys.path cũ. Ghi CWD, entrypoint và module paths vào kết quả kiểm tra. Đối chiếu source hashes trước và sau để xác nhận các file code gốc giữ nguyên.

README phải chỉ rõ lệnh nào chạy baseline gốc và lệnh nào chạy bản chỉnh sửa. Nếu thiếu dataset hoặc checkpoint, vẫn hoàn thành cấu trúc folder, code, configs và các kiểm tra có thể chạy; ghi trạng thái thật cho phần thực nghiệm chưa chạy.

### 1.1 Protocol và giới hạn dữ liệu

- Dùng CIFAR-100, CUB-200 và ImageNet-R theo protocol thật của nghiên cứu. Giữ nguyên class order, base và incremental splits, số shot và support IDs của mỗi cặp đối chứng.
- Dữ liệu train, validation và test có sample IDs rõ ràng. Query test không được dùng để chọn memory, tạo target huấn luyện, train refiner, chọn threshold hoặc tuning hyperparameter.
- Validation và pseudo novel episodes lấy từ phần dữ liệu base được phép. Novel test chỉ được dùng để đánh giá.
- Giữ đúng giới hạn truy cập dữ liệu qua session. Cache tất cả feature lúc preprocessing không cho phép dùng toàn bộ base training data ở incremental inference nếu protocol chỉ cho phép memory.
- Không dùng tên class trong ví dụ chó, sói và cáo như dữ liệu thực nghiệm nếu chúng không có trong split.
- Với so sánh paired, cố định dữ liệu và seed tương ứng. Thay kiến trúc có thể cần hyperparameter riêng, nhưng ngân sách tuning phải được ghi và so sánh công bằng.

### 1.2 Config và runner

Tách config thành các nhóm chức năng. Không tạo bản sao cả pipeline cho mỗi ablation. Giữ các module đang chạy thật khi có thể; thêm factory hoặc adapter ở nơi phù hợp.

```yaml
# Minh họa interface sau khi audit, KHÔNG phải config sẵn chạy.
# Các giá trị null phải được resolve từ implementation hoặc sweep plan.
experiment:
  id: E00
  purpose: smoke                 # smoke | benchmark | sensitivity | diagnostic
  seed: 0

data:
  dataset: cub200
  protocol_file: null
  support_manifest: null

features:
  checkpoint: null
  frozen: true                  # Đối chiếu baseline thật trước khi resolve.
  preprocessing: null

scorer:
  type: learned_pairwise        # learned_pairwise | cosine | squared_euclidean

loss:
  target_mode: soft             # soft | hard; chỉ active với learned_pairwise
  use_margin: true
  balance_mode: original        # original | group_mean
  positive_weight: null
  negative_weight: null
  margin_weight: null
  alpha: null
  alpha_max: null
  beta: null
  gamma: null

memory:
  base_selection: original      # original | random | herding
  M_c: null
  M_tr: null
  novel_total_cap: null          # Resolve cả ý nghĩa cap, không chỉ con số.

transfer:
  enabled: true
  related_retrieval: clip        # clip | visual | random
  clip_in_construction: true
  K_rel: null
  threshold: null
  prompt_mode: original         # original | class_name
  descriptions_file: null

refiner:
  type: kan                    # none | linear | mlp | kan
  K_cls: null
  update_policy: null

execution:
  mode: implement_and_smoke      # full_runs khi được yêu cầu chạy đầy đủ
  max_concurrent_gpu_runs: 1
  resume: true

delivery:
  bundle_dir: fcet_fscil_revised
  code_dir: fcet_fscil_revised/code
  runs_dir: fcet_fscil_revised/runs
  results_dir: fcet_fscil_revised/results
  preserve_original_source: true
  mirror_repo_relative_paths: true
  write_change_manifest: true
```

Ghi rõ config không active ở từng biến thể. Scorer cosine không cần train FRL; không âm thầm train scorer learned rồi vẫn gọi E04 là cosine ablation. Khi một tham số có tên hoặc ý nghĩa khác trong repo, tạo mapping rõ và xuất giá trị thực đã resolve. Các đường dẫn delivery trên được resolve từ repo gốc, kể cả khi chạy lệnh bên trong `code/`.

### 1.3 Danh sách các cấu hình cần có

Mỗi cấu hình là override của Full đã audit. Các thay đổi downstream cần thiết không được coi là ablation thứ hai; phải ghi lý do và lineage.

| ID | Thay đổi so với Full | Mức | Đầu ra chính |
| --- | --- | --- | --- |
| E00 | Full hiện tại | P0 | Mốc chung cho mỗi dataset và seed |
| E01 | Refiner = none | P0 | Lợi ích của refinement |
| E02 | Refiner = MLP, cùng candidate inputs | P0 | KAN so với MLP |
| E03 | Refiner = Linear, cùng candidate inputs | P1 | Đối chứng refinement đơn giản |
| E04 | Scorer = cosine, loss learned không active | P0 | Lợi ích của learned fuzzy scorer |
| E05 | Cùng learned scorer, hard target, margin off | P0 | Pairwise comparator thông thường |
| E06 | Cùng learned scorer, soft target, margin off | P0 | Lợi ích margin và soft target |
| E07 | Cùng learned scorer, hard target, margin on nếu tương thích | P1 | Tương tác giữa target và margin |
| E08 | Transfer disabled | P0 | Lợi ích và rủi ro exemplar transfer |
| E09 | CLIP off trong construction, retrieval visual | P0 | Lợi ích CLIP trong xây memory |
| E10 | Base exemplar selection random, cùng M_c | P0 | Lợi ích selection hiện tại |
| E11 | CLIP class-name prompt thay description | P1 | Đóng góp của description prior |

`P0` là ưu tiên triển khai và đo chính; `P1` là phân tích thêm. E05 dùng chung cho T02 và T03; E08 dùng chung cho T04 và T06. E00 không chạy riêng lại cho từng danh mục. Khi E00 thật không khớp giả định soft target cộng margin, sửa mô tả manifest cho đúng implementation và ghi discrepancy.

### 1.4 Khi nào được dùng lại cache

| Thành phần thay đổi | Thành phần phải kiểm tra hoặc tạo lại |
| --- | --- |
| Refiner | Train refiner mới; tái dùng upstream memory và candidate input cache giống nhau |
| Scorer hoặc loss train scorer | Scorer checkpoint, selected memory, matching scores, candidate inputs và train refiner |
| Memory selection, transfer, prior hoặc threshold | Memory, matching scores, candidate inputs và train refiner nếu phân bố đầu vào thay đổi |
| K_cls | Candidate inputs; kiến trúc hoặc training refiner khi shape thay đổi |
| Backbone hoặc preprocessing | Feature cache và toàn bộ các thành phần phụ thuộc |

Cache phải có dependency hashes. Không dùng cache chỉ vì filename giống nhau. E01 và E02 phải dùng cùng upstream snapshot của E00; trong các biến thể upstream khác, dùng lại cùng **quy tắc** tạo dữ liệu train refiner từ train hoặc validation hợp lệ, không dùng query test để thích nghi refiner.

## 2 T01 So sánh KAN với MLP Linear và không refinement

**Reviewer gộp:** R1.2, R5 ablation, R6.1, R7.3, R9.2 và R9.4.

### Mục tiêu

Đo phần cải thiện do refiner khi mọi thành phần upstream và candidate inputs giữ nguyên. Kiểm tra cách refiner hoạt động với novel class IDs.

### Code cần triển khai

- Một interface refiner thống nhất cho `none`, `linear`, `mlp`, `kan`.
- Một hàm tạo candidate duy nhất trả về candidate IDs, matching scores và đầy đủ feature inputs mà KAN thật đang sử dụng.
- Candidate inputs cho các đối chứng phải có cùng shape, cùng thứ tự và cùng nội dung. Nếu KAN dùng thuộc tính ngoài matching scores, MLP và Linear nhận cùng thuộc tính đó.
- Với `none`, chọn candidate có matching score cao nhất; giữ nguyên tie-breaking của baseline.
- Refiner trả về score hoặc lựa chọn theo vị trí candidate, rồi ánh xạ về class ID thật. Không giả định class IDs liên tục từ 0 hoặc cố định là base classes.
- MLP phải có kiến trúc được công bố. Chọn mức capacity gần KAN hoặc báo rõ chênh lệch; lưu trainable parameters và ngân sách tuning.
- Policy train hoặc update refiner phải giống nhau giữa các đối chứng, trừ override có tên rõ. Không tự bổ sung incremental retraining chỉ cho một refiner.

### Dữ liệu cần lưu

`sample_id`, `session_id`, `candidate_class_ids`, `raw_matching_scores`, `refiner_inputs`, `true_class_id`, `true_candidate_position`, `predicted_class_id`, `seed`, `upstream_cache_hash`, `refiner_checkpoint`.

Train cache và eval cache tách rõ. Trong train, nếu class đúng không có trong candidate list, ghi `true_candidate_position = -1` và thống kê. Audit cách baseline xử lý trường hợp đó; không truyền -1 vào supervised loss như một class hợp lệ. Không ép nhét class đúng vào candidate list lúc evaluate.

### Kết quả cần xuất

- `refiner_comparison.csv`: accuracy_all, base, novel, candidate_recall_at_k, conditional_accuracy_given_candidate_present, parameters, refiner_latency_ms.
- Accuracy từng session và thống kê mean, standard deviation theo seed.
- `refiner_generalization.md`: input và output shapes, train labels, mapping candidate position về class ID, train/update policy và kết quả trên novel thật.

### Kiểm tra và tiêu chí hoàn thành

- Cùng cached input đi vào MLP và KAN; hashes hoặc tensor equality xác nhận điều đó.
- E01 cho cùng prediction với argmax raw matching scores.
- Một fixture có class IDs không liên tục và novel IDs chạy đúng; đổi tên IDs rồi ánh xạ lại không thay prediction.
- Nếu refiner chỉ có thể chọn trong candidate set thì accuracy_all không vượt candidate recall, trong tolerance số học.
- Có lệnh train/evaluate E00, E01, E02; E03 bổ sung sau. Nếu chưa có dữ liệu để đo, status là implemented hoặc blocked_data, chưa phải measured.

## 3 T02 Fuzzy scorer so với cosine và pairwise network thông thường

**Reviewer gộp:** R5 scorer, R7.1, phần scorer trong R6.1 và R9.4.

### Mục tiêu

Tách lợi ích của fuzzy formulation khỏi việc dùng feature extractor tốt hoặc một mạng pairwise có thể học.

### Code cần triển khai

- Factory hoặc adapter cho learned scorer và cosine; squared Euclidean là kiểm tra phụ.
- E04 dùng cùng backbone checkpoint, preprocessing và normalization đã công bố.
- E05 dùng **cùng pair representation và kiến trúc learned scorer** với Full, chỉ thay training target và margin như T03. Không tạo một mạng khác rồi coi toàn bộ chênh lệch là lợi ích của fuzzy loss.
- Định nghĩa score mapping dùng tại matching, selection và filtering. Ví dụ cosine có thể map bằng `(cos + 1) / 2` khi cần miền [0, 1]. Ghi rõ mapping thực; mọi threshold điều chỉnh theo cùng validation policy.
- Với cosine, thay các call sites thuộc scorer đang ablate; audit selection, filtering và matching. Nếu một nhánh vẫn dùng learned scorer, đặt tên biến thể hẹp hơn và ghi rõ.
- Xây lại memory và refiner training inputs khi scorer thay đổi. Backbone và feature cache không đổi thì được tái dùng.

### Dữ liệu và kết quả

- Pair validation IDs dùng chung, distributions same và different, score mapping, threshold và nguồn chọn threshold.
- `scorer_comparison.csv`: accuracy_all/base/novel, PD, budget thực tế, matching time.
- Pair diagnostics từ T03, histogram scorer và pipeline predictions từ các run E00, E04, E05.

### Kiểm tra và tiêu chí hoàn thành

- E04 không phụ thuộc learned scorer checkpoint ở các nhánh được tuyên bố đã thay bằng cosine.
- Các score là finite và có miền đúng với adapter đã mô tả.
- E04 và E05 chạy được end to end với downstream artifacts đúng lineage.
- Nếu feature L2-normalized, kiểm tra quan hệ `squared_distance = 2 - 2 * cosine`. Không diễn giải hai metric này như hai nguồn evidence độc lập; aggregation hoặc mapping khác vẫn phải được ghi.

## 4 T03 Tách soft target margin và pair balance trong FRL

**Reviewer gộp:** R3.4, R3.7, R5 ablation, R7.1 và R8.3.

### Mục tiêu

Xác định gain đến từ soft targets, margin hay cách phân phối trọng số giữa các nhóm pair. Giữ lại công thức FRL gốc dưới chế độ `original`.

### Code cần triển khai

1. Tách các loss terms: positive, negative, positive margin, negative margin và total; lưu mean, count và weight của từng term.
2. Thêm `target_mode = hard | soft` và `use_margin = true | false` cho cùng learned scorer.
3. Hard target dùng same = 1, different = 0. Soft target dùng công thức hiện có đã audit; không suy đoán rho, phi và kappa từ tên gọi.
4. Thiết lập E05 = hard/no margin; E06 = soft/no margin; E00 = Full; E07 = hard/with margin chỉ khi định nghĩa margin tương thích.
5. Giữ nguyên sampler, optimizer policy và các training settings ngoài tham số đang kiểm tra. Tuning riêng, nếu có, dùng cùng ngân sách và dữ liệu validation.
6. Audit reduction: global mean, sum theo pair hay mean theo nhóm. Log positive, related-negative và random-negative counts nếu sampler có các nhóm này.
7. Thêm `group_mean` như chế độ đối chứng khi cần: lấy mean riêng nhóm same và different, rồi nhân trọng số rõ ràng. Margin weight tách riêng; log cả weighted và unweighted losses.

### Cách cân bằng đề xuất

```text
L_pair = lambda * mean(L_same)
       + (1 - lambda) * mean(L_diff)
L_total = L_pair + margin_weight * L_margin
```

`lambda = 0.5` chỉ là cấu hình khởi đầu cho đối chứng mới. Nếu baseline đang cộng hai group means, việc lấy nửa mỗi nhóm đổi scale loss; phải ghi và kiểm soát scale hoặc learning rate để không gán mọi gain cho pair balance. Nếu một batch không có nhóm pair cần tính mean, xử lý bằng policy rõ ràng, không sinh NaN hoặc âm thầm đổi normalization.

Không thêm balance mode mới vào E00 mặc định. Nếu baseline đã cân bằng đúng, giữ nó và xuất bằng chứng từ code. Các thử nghiệm balance dùng ID riêng ngoài E00–E11.

### Dữ liệu và đầu ra

- `pair_diagnostics`: pair IDs, labels, rho/phi/kappa, target, score, raw losses và weighted losses.
- `loss_training_curves.csv`: epoch, step, counts, mỗi loss term và total.
- `loss_ablation.csv`: E00/E05/E06 và E07 nếu triển khai; metric pipeline và training stability.
- `pair_sampling_summary.csv`: tỷ lệ thực, phân bố class và số lần sample mỗi nhóm.

### Kiểm tra và tiêu chí hoàn thành

- Margin off loại đúng margin terms, không thay soft target.
- Hard/no margin không còn dùng fuzzy target components trong supervised target.
- Total loss bằng tổ hợp terms và weights đã log; các score, targets, losses và gradients finite trên batch kiểm tra.
- FRL original reproduces output trước refactor trên batch cố định.
- E05 được dùng chung cho T02 và T03; không tạo hai bản training cùng nội dung.

## 5 T04 Tách CLIP exemplar transfer và exemplar selection

**Reviewer gộp:** R1.1, R5 ablation, R6.1, R8.2 và R9.4.

### Mục tiêu

Đo riêng lợi ích của mượn exemplar, prior CLIP trong construction, selection và description. Tắt CLIP trong construction và tắt transfer là hai biến thể khác nhau.

### Code cần triển khai

- Tách `transfer.enabled`, `related_retrieval`, `clip_in_construction`, `prompt_mode` và `base_selection`.
- E08: novel memory chỉ dùng support được phép; M_tr thực nhận bằng 0. Không nhân bản support để giả tạo cùng số ảnh khác nhau.
- E09: giữ transfer và các cap; thay **mọi nguồn CLIP score trong nhánh construction được ablate** bằng nguồn visual đã định nghĩa. Không chỉ bỏ text retrieval nhưng vẫn dùng CLIP image-text scoring để chọn exemplar trong cùng nhánh.
- Một lựa chọn visual có thể triển khai: tạo normalized mean feature từ novel support; tạo đại diện donor từ base exemplar memory được phép; dùng cosine để xếp hạng donor classes và support-to-exemplar compatibility. Ghi rõ cách mapping hoặc kết hợp score khi thuật toán selection cần miền khác. Không đọc thêm toàn bộ base training data ngoài memory ở incremental stage.
- Giữ K_rel, cap M_tr và candidate pool rules. Giá trị score phụ thuộc prior được thay bằng visual counterpart; tham số của counterpart được chọn từ base validation.
- E10: random selection trong cùng base training pool và cùng M_c, có seed. Giữ cách xây novel memory như Full, nhưng xây lại downstream scores và refiner đúng dependencies.
- E11: dùng template class-name cố định thay description; CLIP checkpoint và nhánh construction khác giữ nguyên. Lưu cả prompt templates và descriptions để tái lập.
- Nếu CLIP còn dùng tạo training targets hoặc ở stage khác trong E09, ghi rõ tên biến thể là “CLIP off in construction”; không gọi là “no CLIP anywhere”.

### Memory manifest bắt buộc

Mỗi membership có `owner_class_id`, `source_class_id`, `exemplar_id`, `source_session`, `is_transferred`, `selection_method`, `retrieval_source`, `retrieval_score`, `fuzzy_agreement`, `rank`, `threshold`, `feature_key` hoặc đường tham chiếu.

Audit xem transferred image được dùng làm evidence trong memory hay thành training sample mang nhãn novel. Giữ source label và owner label riêng; nếu có relabel để train, mô tả và tạo phân tích riêng. Không xóa donor identity khỏi manifest.

### Kết quả và tiêu chí hoàn thành

- `transfer_ablation.csv`: E00/E08/E09/E10; E11 bổ sung, kèm realized exemplar counts.
- `construction_stats.csv`: candidate counts, accepted counts, thời gian, số donor và tỷ lệ fallback theo session.
- E08 không có transferred membership; E09 không gọi CLIP trong nhánh construction đang kiểm tra. Có instrumentation hoặc dependency check để xác nhận.
- Mọi exemplar của novel có nguồn train/support hợp lệ và không lấy từ query test.
- Số exemplar thực nhận không vượt cap; thiếu exemplar thì dùng policy được log thay vì nhân bản ảnh hoặc đổi threshold âm thầm.
- Đối chiếu Table 4 nếu manuscript có trong repo. Tách rõ đổi backbone sang CLIP với tắt CLIP ở construction.

## 6 T05 Độ nhạy memory top K threshold và tham số loss

**Reviewer gộp:** R1.5, R3.1, R3.2, R4.5, R6.3 và R8.2.

### Code cần triển khai

- Một sweep manifest dùng chung runner; mỗi row nêu dataset, seed, parent Full run, nhóm tham số, giá trị, stages cần tạo lại và output directory.
- Defaults lấy từ audit. Không điền giá trị “phổ biến” rồi thay defaults cũ.
- One-at-a-time sweep trước; không tạo Cartesian product mọi tham số.
- Dedupe các row trùng cấu hình. Full default ở sweep tham chiếu E00 tương ứng.

| Nhóm | Mức cần khảo sát | Log thêm |
| --- | --- | --- |
| M_c | Nhỏ, default, lớn; M_c = 1 nếu hợp lệ | Realized memory, storage, latency |
| M_tr | 0, nhỏ, default, lớn | Số exemplar nhận, total novel budget, negative transfer |
| K_rel | Ít donor, default, nhiều donor | Donor counts và construction time |
| K_cls | 1, default, lớn hơn | Candidate recall, refiner shape và latency |
| Transfer threshold | default - delta, default, default + delta | Acceptance rate, realized memory |
| alpha, alpha_max, beta, gamma | Thấp, default, cao trong miền hợp lệ | Targets, losses, score distributions |

### Ràng buộc

- Derive quan hệ giữa alpha, alpha_max, beta và gamma từ công thức thật; validate miền target và margin trước khi train.
- K_rel không vượt số donor classes hợp lệ. K_cls không vượt số seen classes; nếu clamp K theo session, log K thực.
- M_tr không vượt pool unique exemplar hợp lệ. Ghi ý nghĩa M_c, M_tr và novel_total_cap; cùng tên không bảo đảm cùng loại budget.
- Thay K_cls cần rebuild inputs và train lại refiner khi shape thay đổi; không coi padding tùy ý là refiner đã được train cho K mới.
- Khi K_cls = 1, đánh giá đúng chế độ chọn duy nhất; không bắt buộc train một refiner không còn tác dụng.
- Tuning bằng base validation hoặc pseudo novel episodes. Test sweep là phân tích sau lựa chọn cấu hình, không dùng để chọn final hyperparameter rồi báo như test độc lập.

### Đầu ra và tiêu chí hoàn thành

`sweep_manifest.csv`, `sensitivity_results.csv`, `default_hyperparameters.csv`, plots cho metric theo parameter và accuracy theo memory/latency. Có dry run liệt kê đúng stages sẽ chạy, config resolved, cache dependencies và số run sau dedupe. Invalid config bị báo rõ trước khi khởi động training.

## 7 T06 Negative transfer và failure cases

**Reviewer gộp:** R2.2, R3.5, R3.8 và R6.2.

### Code và phân tích cần triển khai

1. Ghép E00 và E08 theo dataset, protocol, session, seed và sample ID. Yêu cầu hai run có cùng query set; không inner join âm thầm bỏ query thiếu.
2. Tính từng novel class: `delta_acc_pp = accuracy_full_pct - accuracy_no_transfer_pct`.
3. Xuất số class được lợi, bằng nhau hoặc bị hại; tỷ lệ có delta âm; số query đúng/sai và phân bố qua seed. Một delta nhỏ trong một seed không tự chứng minh khác biệt ổn định.
4. Tạo nhóm semantic relevance thấp, giữa, cao từ prior hoặc support training trước khi nhìn test gain. Dùng cùng group assignment cho E00 và E08 của cặp so sánh.
5. Nếu tiện, thêm visual relevance từ frozen feature và support để phân tích không chỉ dựa vào CLIP prior.
6. Ghép donor IDs với confusion của novel query: kiểm tra prediction có rơi vào donor base class và thay đổi ra sao khi tắt transfer.
7. Xuất gallery các class gain cao và gain âm với query, support, transferred exemplar, source label, score và prediction thật. Tiêu chí chọn gallery phải rõ.
8. t-SNE hoặc UMAP là hình phụ: dùng cùng feature set, phép chiếu và seed cho các nhóm so sánh; không dùng vị trí trên projection làm metric negative transfer.

### Phần bổ sung sau P0

- Support corruption có config cố định cho blur hoặc occlusion, giữ nhãn và số shot; E00 và E08 nhận cùng corruption realization.
- Stress test class order xa nhau báo riêng, không thay protocol benchmark chính.
- Phân tích local parts chỉ là chẩn đoán hoặc hướng mở rộng. Không mặc định triển khai attribution classifier mới trong task này.

### Đầu ra và tiêu chí hoàn thành

`transfer_class_effects.csv`, `transfer_relevance_groups.csv`, `donor_confusion.csv`, gallery và `failure_cases.md`. Relevance assignment không dùng test correctness để tạo nhóm. Gallery lấy từ prediction thật. Báo rõ hạn chế của phân tích tương quan; không kết luận global CLIP là nguyên nhân nếu chưa có đối chứng global versus local.

## 8 T07 Metric tách base novel và performance drop

**Reviewer gộp:** R1.3, R6.4 và R8.1.

### Code cần triển khai

- Evaluate sau mỗi session t trên query test của mọi class đã thấy, với candidate label space là toàn bộ seen classes.
- Tách query subset để tính base hoặc novel accuracy nhưng vẫn dự đoán giữa toàn bộ seen classes.
- Novel nghĩa là mọi incremental class đã học; nếu thêm “current-session accuracy”, đặt tên riêng.
- Dùng train-session mapping cho từng class để xuất accuracy matrix R[t, j].
- Nếu đã có predictions đầy đủ thì tính thêm metrics, không train lại. Nếu chỉ còn aggregate A_t thì cần evaluate checkpoint và memory snapshots từng session.

### Metric và đơn vị

```text
accuracy_all_pct[t] = 100 * correct_seen_queries / number_seen_queries
accuracy_base_pct[t] = 100 * correct_base_queries / number_base_queries
accuracy_novel_pct[t] = 100 * correct_novel_queries / number_novel_queries
average_session_accuracy_pct = mean(accuracy_all_pct[0:T+1])
PD_pp = accuracy_all_pct[0] - accuracy_all_pct[T]
R_pct[t, j] = accuracy của query nhóm học ở j, dự đoán giữa C_seen(t)
base_decline_pp = R_pct[0, 0] - R_pct[T, 0]
candidate_recall_at_k_pct = 100 * count(true_class in candidates) / count(queries)
```

Ở session 0, novel query subset rỗng: lưu null hoặc NA, không ghi 0%. CSV có cả correct_count và query_count để kiểm tra và tính lại metric. Nếu xuất macro accuracy theo class, dùng tên khác với accuracy tính theo query.

### Chẩn đoán bổ sung

`base_accuracy_restricted_pct`: dùng cùng test base và label space chỉ gồm base ở các mốc. Đây là phép chẩn đoán cạnh tranh class, không thay metric FSCIL chính và không tự chứng minh model không quên. Nếu muốn gAcc, dùng định nghĩa và implementation chính thức đã được kiểm tra; không tự gán tên gAcc cho weighted accuracy bất kỳ.

### Đầu ra và tiêu chí hoàn thành

- `metrics_session.csv`, `accuracy_matrix.csv`, `metrics_summary.csv`, plots accuracy_all/base/novel theo session.
- Lưu percentages thống nhất và PD bằng điểm phần trăm.
- Metric khớp correct counts trên fixture tính tay, kể cả class IDs không liên tục và novel subset rỗng.
- Với cùng prediction, evaluator mới giữ metric tổng của evaluator cũ theo đúng averaging definition.
- Mean và standard deviation tính trên run seeds độc lập; chỉ có một seed thì std là NA, không báo ±0 như kết quả nhiều seed.

## 9 T08 Nguồn số liệu và đối chứng cùng điều kiện

**Reviewer gộp:** R2.1, R3.3, R5 memory và R8.4.

### Dữ liệu và code cần chuẩn bị

- Tạo `baseline_provenance.csv`: method, year, dataset, source URL hoặc file, source table, reported/reproduced, backbone, checkpoint/pretraining, resolution, protocol, image memory, feature memory, external CLIP/LLM knowledge, tuning budget và ghi chú.
- Mục chưa được kiểm tra lưu unknown, không tự điền bằng điều kiện của FCET.
- Tách bảng as-reported literature với bảng controlled experiments. Không đánh dấu một số copied từ paper là reproduced.
- Trong controlled table, có cùng feature extractor, protocol và cap. Dùng E10 random selection để đối chứng selection và thêm prototype từ cùng allowed features nếu thiếu.
- Prototype có thể dùng ít bytes hơn cap; ghi đúng tài nguyên sử dụng. Không ép phương pháp prototype lưu thêm ảnh giả hoặc đổi thành exemplar để đạt cùng lượng bộ nhớ.
- Đối chiếu năm baseline đã có trước khi bổ sung paper mới. Chưa yêu cầu chạy lại toàn bộ phương pháp SOTA dưới backbone mới.

### Đầu ra và tiêu chí hoàn thành

`literature_comparison.csv`, `controlled_comparison.csv`, `baseline_provenance.csv`, ghi chú về khác biệt protocol. Mỗi con số có source hoặc run ID. Bảng controlled có actual memory và external prior của từng biến thể; không gán gain của backbone/prior thành gain thuần của exemplar representation.

Nếu không có manuscript hoặc baseline source trong repo, tạo schema và script kiểm tra completeness; ghi các trường cần người dùng bổ sung, không bịa số liệu.

## 10 T09 Tài liệu implementation có thể tái lập

**Reviewer gộp:** R1.4, R6.3, R8.3 và R9.1.

### Việc cần làm

- Feature extractor: module thật, checkpoint và nguồn, preprocess, feature dimension, normalization, frozen/update policy.
- Pair representation: từng phép biến đổi, shapes, scorer architecture, activation, score range và symmetry nếu được claim.
- rho, phi và kappa: công thức thực, function/module thật, inputs, normalization, clamp, detach và value range; xuất diagnostic sample để đối chiếu.
- FRL: exact terms, margin constraints, weights, reduction, target sources và defaults theo dataset. Đối chiếu việc reviewer gọi loss là BCE với implementation thật.
- Sampler: positive và negative groups, tỷ lệ thực, class balancing, self-pairs, hard negatives nếu có, số pair mỗi epoch và seed.
- Base memory: agreement, representativeness, ranking hoặc segment selection nếu repo có; capacity và tie-breaking.
- Novel memory: prior, related-class retrieval, candidate filtering, diversity, cap, fallback và source labels.
- Refiner: inputs, candidate labels, train split, update policy và mapping output về class ID.

### Đầu ra và tiêu chí hoàn thành

`docs/implementation_details.md`, `docs/default_hyperparameters.csv`, `docs/reproduction_commands.md`. Mỗi mô tả kỹ thuật có module/function đối chiếu được trong repo. Không sáng tác công thức từ tên ký hiệu. Ghi riêng khác biệt giữa manuscript, config và implementation nếu phát hiện.

Tài liệu có lệnh cho Full, các P0 ablation, resume, evaluate, summary và profiling. Lệnh dùng entrypoint thật, không giao lại command giả với module chưa tồn tại.

## 11 T10 Đo bộ nhớ runtime và scalability

**Reviewer gộp:** R5 memory, R8.5 và R9.5.

### Code cần triển khai

- Profiler theo stage: feature extraction, matching, refinement, memory construction hoặc retrieval.
- Đo inference batch 1 và throughput ở batch cố định; cùng device, precision và measurement protocol giữa biến thể.
- Tách end-to-end pipeline với cached-feature matching. Ghi có tính image decode, host-to-device transfer và I/O hay không.
- Warm up trước measurement; đồng bộ CUDA khi timing GPU. Ghi số lượt, mean hoặc p50/p95 và dispersion.
- Đo peak GPU memory sau reset counters; tách baseline resident memory và peak nếu cần. Ghi RAM measurement method, không coi delta RSS là toàn bộ RAM.
- Đo construction cost của CLIP/LLM riêng nếu chạy offline; nếu còn online phải tính trong pipeline latency.
- Đo tại các session và budgets của T05 để thấy số class, exemplar và chi phí tăng ra sao.

### Storage cần báo

1. Actual persisted image bytes nếu có; ảnh nén theo byte file thực.
2. Feature tensors, dtype, dimension và unique count; có thể đối chiếu `N_unique * dimension * bytes_per_value`.
3. Logical memory memberships, indices và metadata; tách unique storage với copy dữ liệu cho nhiều owner.
4. Model weights: backbone, scorer, refiner và external models thật cần dùng.
5. Preprocessing caches, training logs và experiment outputs báo riêng với deployable model state. Nếu một cache lớn vẫn là điều kiện bắt buộc để inference hoặc construction hợp lệ, phải tính và mô tả truy cập của nó.

Không giả sử matching cost chỉ tỷ lệ với unique exemplar count: log số pair evaluation thật khi một exemplar có nhiều memberships, chunking, batching hoặc query-dependent operations.

### Đầu ra và tiêu chí hoàn thành

`cost.json`, `efficiency_by_session.csv`, `accuracy_resource_tradeoff.csv`, plots accuracy versus latency/storage. Có E00, E02 và prototype nếu triển khai; đo phần refiner cho KAN–MLP từ T01. Đơn vị rõ `ms`, `images_per_second`, `bytes` hoặc `MiB`. Không suy số đo runtime chỉ từ FLOPs hoặc kích thước file.

## 12 Schema output dùng chung

Có thể dùng CSV/JSON/NPZ/Parquet theo dependencies sẵn có. Các field là hợp đồng dữ liệu; tên file tương đương được chấp nhận nếu mapping rõ.

### 12.1 Run metadata

`run_id`, `experiment_id`, `purpose`, `dataset`, `seed`, `protocol_hash`, `support_hash`, `resolved_config_hash`, `code_revision`, `bundle_code_hash`, `change_manifest_hash`, `backbone_checkpoint_hash`, `scorer_checkpoint_hash`, `memory_hash`, `candidate_cache_hash`, `refiner_checkpoint_hash`, `parent_run_id`, `started_at`, `completed_at`, `status`.

`code_revision` đối chiếu revision gốc nếu có; `bundle_code_hash` mô tả đúng nội dung code trong folder mới. Không dùng riêng revision gốc để nhận diện code đã sửa.

Không dùng experiment ID làm duy nhất run ID. Một ID có nhiều dataset và seed; output phải ở thư mục riêng để không ghi đè kết quả.

### 12.2 Predictions

`run_id`, `session_id`, `sample_id`, `true_class_id`, `predicted_class_id`, `class_train_session`, `candidate_class_ids`, `raw_candidate_scores`, `refined_candidate_scores` nếu có, `candidate_count`, `correct`, `true_class_in_candidates`.

Ghi scores hoặc input cache đủ để phân tích T01. Không dùng test label trong cache cho bất kỳ bước training nào.

### 12.3 Memory và construction

`run_id`, `session_id`, `owner_class_id`, `source_class_id`, `exemplar_id`, `is_transferred`, `feature_reference`, `retrieval_source`, `retrieval_score`, `fuzzy_agreement` khi active, `selection_rank`, `threshold`, `selection_method`.

Thêm thống kê unique exemplars, memberships, candidate counts, accepted counts, actual caps và fallbacks.

### 12.4 Metrics

`run_id`, `session_id`, `seen_class_count`, `seen_query_count`, `correct_all`, `accuracy_all_pct`, `base_query_count`, `correct_base`, `accuracy_base_pct`, `novel_query_count`, `correct_novel`, `accuracy_novel_pct`, `candidate_recall_at_k_pct`, `realized_K_cls` hoặc phân bố K thực.

Summary có `average_session_accuracy_pct`, `final_accuracy_pct`, `PD_pp`, `base_decline_pp`, `n_seeds`, mean/std và parent run IDs. R[t, j] giữ riêng với correct/query counts của từng cell.

### 12.5 Trạng thái tiến độ

| Status | Điều kiện |
| --- | --- |
| todo | Chưa triển khai |
| implemented | Code và config đã có |
| smoke_passed | Đã kiểm tra nhỏ, chưa phải benchmark |
| measured | Thí nghiệm thật đã chạy đủ và artifact hợp lệ |
| analyzed | Có phân tích tái lập từ các measured runs |
| blocked_data | Thiếu dataset, checkpoint hoặc thông tin cần thiết; ghi tên cụ thể |
| failed | Run hoặc kiểm tra thất bại; có log và nguyên nhân |

## 13 Thứ tự thực hiện và lệnh giao từng danh mục

### Thứ tự ưu tiên

1. Audit repo, lấy lại run đã có, tạo `fcet_fscil_revised/` và bản copy source theo mục 1.0, rồi chạy baseline regression check. Các bước sửa code tiếp theo thực hiện trong folder mới.
2. Hạ tầng config, artifact hashes, predictions và metrics T07; documentation T09 cập nhật theo code.
3. T01 với E01/E02; T04 với E08/E09. Tích hợp T10 để đo cùng các run.
4. T02/T03 với E04/E05/E06; T04 với E10.
5. T06 phân tích E00/E08; T08 lập provenance và controlled tables.
6. T05 dry run và sweep chọn lọc; E03/E07/E11 cùng các phân tích P1 sau khi P0 ổn.

### Các câu giao việc có thể dùng riêng

| Phạm vi | Chỉ dẫn ngắn cho Codex |
| --- | --- |
| Nền tảng | Thực hiện mục 0 và mục 1; giữ baseline và tạo resolved config, run metadata, cache lineage. |
| KAN và MLP | Thực hiện T01; tạo E01/E02/E03, dùng cùng candidate inputs và kiểm tra class ID mapping. |
| Scorer và FRL | Thực hiện T02/T03; tạo E04/E05/E06 và E07 nếu tương thích, log loss terms và sampler. |
| CLIP và transfer | Thực hiện T04; tạo E08/E09/E10/E11, lưu donor manifest và xác nhận CLIP off đúng stage. |
| Evaluation | Thực hiện T07 và T06; xuất metric theo session và negative transfer từ paired predictions. |
| Tài nguyên và sensitivity | Thực hiện T10/T05; profiler, storage accounting, sweep manifest và dedupe. |
| Tái lập và báo cáo | Thực hiện T08/T09; provenance, documentation và lệnh chạy đúng repo. |

Mỗi danh mục có thể triển khai riêng, nhưng phải kiểm tra dependencies của nó. Không tái tạo một task chỉ vì reviewer khác yêu cầu cùng đối chứng.

## 14 Các kiểm tra quan trọng trước khi bàn giao

- Full giữ nguyên kết quả trên fixed batch sau refactor; mọi bug fix làm thay baseline có tên và log riêng.
- E01 khớp argmax matching; E02 và KAN dùng cùng input cache.
- Candidate mapping đúng với class IDs không liên tục và novel IDs.
- E08 không có transferred members; E09 không gọi CLIP ở construction đang ablate.
- Mọi selected exemplar hợp lệ theo stage và split; test query không vào memory hoặc train cache.
- Memory caps và dedup counts đúng với physical storage và logical memberships.
- Margin/target toggles thay đúng thành phần; loss original và balance modes có scale đã mô tả.
- Metrics đúng count, averaging, NA ở session 0 và đơn vị percentage/percentage point.
- Cache invalidation hoạt động khi thay backbone, preprocessing, scorer, memory hoặc K_cls.
- Resume không ghi đè completed runs; summary không trộn smoke với benchmark, reported với reproduced, hoặc protocol khác nhau.
- Tất cả code/config mới hoặc đã sửa nằm trong folder bàn giao; source files gốc giữ nguyên hash.
- Bản mới chạy bằng entrypoint và module paths trong `fcet_fscil_revised/code/`; không vô tình import source gốc.
- Manifest và diff khớp file thực; configs, checkpoints và results mới ghi đúng folder của phiên bản mới.

Không cần test mọi helper nhỏ; ưu tiên các invariant ảnh hưởng tính đúng và giá trị của đối chứng. Nếu GPU hoặc dữ liệu chưa sẵn có, chạy kiểm tra không phụ thuộc GPU và ghi chính xác phần chưa kiểm chứng.

## 15 Kết quả Codex phải bàn giao

1. Folder `fcet_fscil_revised/` chứa code/config đã triển khai trong `code/`, README, manifest và diff; danh sách module thật đã sửa kèm lý do.
2. Bảng tiến độ T01–T10 và E00–E11 với status thực.
3. Kiểm tra đã chạy, kết quả và phần chưa chạy do thiếu dữ liệu hoặc runtime.
4. Lệnh train/evaluate, resume, aggregate, profile và sweep đúng entrypoint của repo.
5. Run manifest và artifact schema để sử dụng lâu dài.
6. Bảng và hình từ kết quả thật nếu đã đo; không tạo số liệu placeholder trông như benchmark.
7. Ghi rõ việc đã dùng lại KAN–MLP hoặc ablation cũ và điều kiện tái dùng.
8. Xác nhận source gốc giữ nguyên và chỉ rõ entrypoint chạy bản mới. Khi đóng gói, tạo archive của folder bàn giao, giữ cấu trúc relative paths và các artifact cần tái lập; không nhét dataset/checkpoint bên ngoài vào archive.

### Phần bản thảo chưa cần biến thành task training

Caption, abstract, claim, proofreading và citation liên quan được gom thành một lượt sửa manuscript sau khi có bằng chứng. Không tạo thêm mô hình Re-ID, segmentation, restoration, diffusion hoặc attribution chỉ vì review đề xuất bàn luận các hướng đó. Không thay backbone hàng loạt để hoàn thành bộ đối chứng hiện tại.

### Nguồn nội dung

Reviewer idea.docx và bản tổng hợp FCET_FSCIL_Code_Experiment_Checklist. Các ký hiệu Rn.m chỉ reviewer n và mục m; review R5 dùng tên đoạn vì không đánh số. Tên module, đường dẫn, công thức và defaults cần được Codex xác minh trong repo trước khi triển khai.
