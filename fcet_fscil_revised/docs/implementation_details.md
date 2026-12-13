# Chi tiết implementation và mapping paper → code

Đọc cùng `implementation_audit.md`. Mọi công thức dưới đây lấy từ module thật; chưa có bản thảo đối chiếu để định danh rho/phi/kappa.

## Scorer và FRL

`backbone/relation_net.py::BilinearRelationNet.forward` nhận từng cặp `[B,512]`. Projector của relation tạo `[B,128]`, ghép product/distance/sum thành `[B,384]`, trộn cosine và learned branch, cuối cùng `0.98*sigmoid(2*mixture)`. Ba stream final/global/patch được đưa vào combiner 3→64→32→1. Các implementation combiner hiện không hoàn toàn đồng nhất về temperature/dropout; xem audit.

`backbone/loss.py::StructureAwareClipLoss.forward` định nghĩa:

```text
rank_sim = clamp(1 - abs(rank1-rank2)/max_rank_diff, 0, 1)
feature_sim = clamp(cosine(feat1,feat2), 0, 1).detach()
positive_soft_target = beta + (0.987-beta)*(rank_sim+feature_sim)/2
negative_soft_target = alpha + alpha_soft*(CLIP_class_cosine+feature_sim)/2
positive_mse = (score-positive_target)^2
negative_mse = (score-negative_target)^2
positive_margin = 0.5*relu(beta-score)^2
negative_margin = 0.5*relu(score-alpha)^2
original_total = mean(positive_mse+positive_margin over positive pairs)
               + mean(negative_mse+negative_margin over negative pairs)
```

Score clamp `[1e-4,1-1e-4]`; feature và CLIP similarities clamp `[0,1]`. Rank similarity clamp `[0,1]`. Missing CLIP embedding ở bản mới báo lỗi; bản gốc dùng vector zero và có thể tạo embedding random. Hard target = 1 cho positive, 0 cho negative; hard/no-margin không tải CLIP target. `use_margin=false` bỏ đúng hai margin terms. `balance_mode=group_mean` là đối chứng với `positive_weight`, `negative_weight`, `margin_weight`; default `original` giữ scale gốc. Với nhóm rỗng, denominator clamp tối thiểu 1 nên term = 0. `last_terms` có count, raw means và total mỗi batch; `train/main.py` ghi `loss_training_curves.csv`.

Sampler `utils/samplers.py::HybridHardRelationSampler`: phase 2 dùng `pos_fraction=0.65`, `hard_neg_fraction=0.7`, phase 3 dùng 0.5/0.5, mỗi phase 200 batch/epoch. Positive pair chọn 2 index khác nhau cùng class; negative class khác nhau, hard branch lấy map JSON khi có. Phase 1 dùng `ClassSpecificBatchSampler`. Comment trong `train/main.py` có các tỷ lệ cũ mâu thuẫn với tham số thực; tham số truyền vào constructor là nguồn đúng. Pair count thực `batch_size//2`, phần dư nếu batch lẻ bị bỏ ở training loop. Chưa có log pair IDs và group related/random per-step.

## Memory và prior

Base EC `train/Ec_generate.py::compute_class_rankings` so sánh từng ảnh với các ảnh cùng class, bỏ self pair khi class có >1 ảnh, xếp giảm theo mean score; giữ top `ec_size`. `--selection random` chọn không lặp từ cùng pool train manifest, seed `seed+class_id`. Không có prototype baseline ở bản mới.

Novel EC `train/Ec_synthesizer.py` dùng support images và top donor base EC. Full: CLIP text/image để chọn related class, KMeans segment trên CLIP image embeddings, sau đó scorer backbone/relation/combiner xếp segments và exemplar, dedup backbone cosine khi có. E08 bỏ donor hoàn toàn, lưu support-only. E09 thay toàn bộ CLIP feature và donor retrieval **trong construction** bằng normalized backbone feature của support và base EC hợp lệ; cosine giữa support và donor mean, vote top K rồi rank tổng similarity. Segment và dedup dùng backbone features. E09 không nhận CLIP top-k input. E04 thay learned pair score ở base ranking, novel segment agreement và query matching bằng mean của ba `(cosine+1)/2` stream; phải tạo lại memory và refiner để đo end-to-end.

Trong novel EC JSON, `owner_class_id` là class novel và `source_class_id` là donor class key hoặc owner nếu support, `is_transferred` phân biệt hai loại. Bản mới áp `ec_size_requested` là **total novel cap**; support chiếm chỗ trước. Điều này sửa khác biệt với source gốc, nên cần tách baseline lịch sử.

`fcet_memory_manifest.py` xuất mỗi membership và đếm số ảnh unique, byte thật của file ảnh nén. Nó từ chối đường dẫn ngoài train/support root hoặc vượt cap. Feature tensor/model weight bytes đang để null vì profiler hiện chỉ bao phủ cached refiner; không suy số đó từ số membership.

## Refiner và evaluation

`train/kan_fusion_ranker.py::_build_group_sample` là một candidate builder duy nhất cho KAN/MLP/Linear/None trong `fcet_runner.py`. Candidate được hợp từ EC final/global và CLIP final/global theo best rank/score, giới hạn K=12; input `[K_actual,41]`. 4 nhóm 6 feature gồm score, reciprocal rank, zero-based rank, present flag, score-relative-to-top1 và source top1 margin. Các phần còn lại là votes/stats, relative score, confidence ratio, min rank và rank-weighted score. Train sample có nhãn ngoài candidate được đếm rồi bỏ trước loss; eval không thêm nhãn thật. KAN/MLP/Linear xuất logit theo vị trí, ánh xạ lại `candidate_keys[position]`, không giả định class ID liên tục. None chọn argmax EC final score, tie theo thứ tự candidate.

`fcet_runner.py` từ chối train/eval sample ID overlap, tách candidate cache khỏi predictions, ghi SHA-256 của cả hai, config, input JSON, checkpoint, source module và code bundle. `fcet_analysis.py` chỉ ghép benchmark measured cùng dataset/protocol/seed và transfer analysis yêu cầu query set bằng nhau chính xác. `fcet_profile.py` chỉ đo cached candidate/refiner path; đơn vị ms, images/s, bytes. Kết quả synthetic/smoke nằm ngoài benchmark.

## Chưa xác minh

Ký hiệu rho/phi/kappa, nguồn checkpoint ResNet pretrained, support IDs chính thức, E11 description-prior đối chứng, E04–E10 downstream paired training, prototype controlled baseline, toàn bộ GPU/RAM stage profiling, gallery và relevance groups T06. Không dùng số lịch sử để lấp chỗ trống.
