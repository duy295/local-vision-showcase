# Audit source gốc trước khi chỉnh bản riêng

Audit này ghi trạng thái lần triển khai đầu. [Đối chiếu ngày 18/10/2026](PAPER_SUBMISSION_CHECKLIST.md) đã đọc thêm reviewer gốc và PDF manuscript, xác nhận các bất nhất cụ thể về công thức, 5-shot, prior description và số liệu bảng. Dùng báo cáo mới để chuẩn bị paper.

## Phạm vi và dữ liệu tìm thấy

- `git status --short` ban đầu sạch trên nhánh `main`; không tìm thấy `AGENTS.md` trong repo. Sau triển khai, git chỉ báo thư mục `fcet_fscil_revised/` mới. Source gốc được giữ nguyên và hash SHA-256 của từng file đối chiếu nằm trong `changes_manifest.csv`.
- Có ảnh CUB tại `E:\DATASET-FSCIL\CUB_200_2011\building model\train` và `test`; cũng có thư mục CIFAR 100, ImageNet-R. Chưa xác minh support IDs chính thức, class order và split benchmark của cả ba dataset. CUB có 200 thư mục đánh số; `Ec_result/` có 200 EC JSON. 100 base + 10/session là default của `train/Ec_synthesizer.py`, chưa phải chứng minh protocol paper.
- Có backbone/relation/combiner checkpoints ở `weights/` và `weights/cifar100/`, nhiều KAN checkpoint s1–s9, CLIP embeddings và description files. `output_json/session/test/` có JSON kết quả cũ. Không tìm thấy MLP paired checkpoint hoặc train/validation candidate JSON được xác nhận có cùng support IDs, seed và upstream snapshot.

## Bản đồ đường chạy thực

| Stage | Source thật | Input/Output chính |
| --- | --- | --- |
| Scorer train | `train/main.py`, `utils/data_loader.py`, `utils/samplers.py`, `backbone/feature_extract.py`, `backbone/relation_net.py`, `backbone/loss.py` | ảnh -> 3 feature 512 chiều -> 3 relation score -> ScoreCombiner -> fuzzy score; checkpoint |
| Base EC | `train/Ec_generate.py` | ảnh train -> intra-class pair score -> ranked EC JSON |
| Novel EC | `train/clip_topk_incre_class.py`, `train/Ec_synthesizer.py` | support + base EC + CLIP -> donor classes/segments -> transferred exemplar EC JSON |
| Query candidate | `train/clip_topk_from_json_fixed.py`, `train/predict_all.py` | query + EC + CLIP top-k -> per-class EC score JSON |
| Refiner | `train/kan_fusion_ranker.py` | EC final/global + CLIP final/global lists -> candidate list + 41 features -> KAN logits -> class name |
| Analysis cũ | `ec_full_analysis.py`, `compare_ec_ablation.py`, `plot_ec_profiles.py` | JSON cũ và aggregate; thiếu paired provenance để coi là đo mới |

`backbone/exemplar_synthetic.py` có ma trận `ExemplarMemory` nhưng đường chạy EC chính nêu trên xây JSON ở `Ec_generate.py`/`Ec_synthesizer.py`; không dùng tên class đó để suy ra memory selection đang hoạt động.

## Tensor và công thức đã đối chiếu

- `HybridResNetBackbone`: ảnh `[B,3,224,224]` vào ResNet50, global `[B,512]`; 9 patch 74x74 qua cùng backbone tạo `[B,9,512]`; `combined_patch = mean(row)+max(row)+mean(column)+max(column)` và `final=(global+combined_patch)/2`, đều `[B,512]`. `mean(row)` và `mean(column)` có cùng giá trị số; tương tự max, nên mô tả “bốn hướng” trong comment không đồng nghĩa bốn đặc trưng độc lập.
- `BilinearRelationNet`: mỗi cặp `[B,512]` chiếu xuống `[B,128]`. `s_math=(cosine(h1,h2)+1)/2`. Nối `h1*h2`, `abs(h1-h2)`, `h1+h2` thành `[B,384]`; MLP ra `s_learn=sigmoid(MLP(...))`. Score trả về `0.98*sigmoid(2*(alpha*s_math+beta*s_learn))`. Alpha/beta ở relation là trainable, khởi tạo 0.75/0.25, không bị clamp thành tổng 1.
- `ScoreCombinerNet` nhận 3 relation scores, nhưng định nghĩa **không thống nhất**: `train/main.py`, `train/Ec_generate.py`, `train/predict_all.py`, `train/Ec_synthesizer.py` có dropout/temperature khác nhau. Checkpoint tương thích shape nhưng cùng state không bảo đảm cùng số score. Cần kiểm tra đúng class/weight provenance trước khi kết luận E00 end-to-end tương đương.
- `StructureAwareClipLoss` gốc là MSE theo nhóm và penalty bình phương, **không phải BCE**. Positive soft target `beta+(0.987-beta)*(0.5*rank_sim+0.5*clamped_feature_cosine)`; negative soft target `alpha+alpha_soft*(0.5*clamped_CLIP_cosine+0.5*clamped_feature_cosine)`. Penalty positive `0.5*relu(beta-score)^2`, negative `0.5*relu(score-alpha)^2`. Mỗi nhóm lấy sum chia count đã clamp tối thiểu 1; total cộng hai group means. Không thấy rho/phi/kappa là tên hàm trong code; không gán công thức cho ký hiệu paper khi chưa có bản thảo.
- `train/kan_fusion_ranker.py` gộp tối đa K=12 candidate từ bốn list EC final/global và CLIP final/global. Mỗi candidate có 41 số: 6 x 4 nguồn + 7 votes/stats + 4 relative scores + 4 confidence + 2 extra. KAN output là logit theo **vị trí candidate**; ánh xạ lại class key. Source gốc ép nhãn đúng vào list candidate ngay cả lúc eval. Đây là target leakage, khiến candidate recall không đo được đúng. Bản mới dùng strict candidate list, còn legacy flag chỉ để regression.

## Policy train/frozen và vấn đề protocol

- Comment “frozen backbone” không đúng với code train: `backbone/feature_extract.py` để layer 3 và 4 trainable; `train/main.py` thêm optimizer cho mọi parameter còn trainable và projector. Base scorer train cập nhật backbone, relation, combiner. Inference gọi `.eval()` và không cập nhật. Tài liệu giao việc đề xuất frozen theo cấu hình gốc, nhưng cấu hình gốc thực không hoàn toàn frozen.
- `utils/data_loader.py` gốc sinh ảnh/nhãn giả nếu thiếu folder và thay ảnh hỏng bằng ảnh trắng. Bản mới báo lỗi thay vì tạo pseudo benchmark. `train/main.py` gốc còn tạo CLIP embedding random nếu thiếu; bản mới chỉ làm vậy khi bật flag legacy riêng.
- `train/main.py` gốc hardcode `dataset_name='cifar100'` dù dùng loader tên CUB. Bản mới thêm `--dataset`, gắn class name theo đúng index dataset và yêu cầu train sample manifest. Chưa xác minh toàn bộ training protocol/episode generation; không dùng checkpoint mới để báo số paper trước khi kiểm tra.
- Base EC gốc xếp theo mean intra-class score. Novel transfer dùng CLIP text/image cho donor retrieval, segment scoring bằng learned EC scorer nếu có, nếu không fallback CLIP cosine. Transferred ảnh được dùng làm **evidence trong EC**, không thấy loop novel-supervised training ở `Ec_synthesizer.py`.
- `train/Ec_synthesizer.py` gốc dùng `max_exemplars=30` cho **số ảnh transferred** rồi cộng support, nhưng output `ec_size_requested=30`; actual có thể >30. Bản mới áp total cap lên support + transfer. Kết quả sau sửa phải tách khỏi số baseline cũ.

## Baseline regression

`tests/test_baseline_regression.py` đọc chính source gốc, JSON thật `test_s9_10_3.json` và checkpoint KAN s9; với 3 mẫu, legacy candidate IDs, tensor 41 chiều và logits bằng nhau chính xác. Strict E00 mới không ép nhãn đúng nên không thể lấy metric lịch sử 62.63% trong `output_json/kan_fusion_eval.json` làm mốc strict. Regression này chỉ xác nhận KAN candidate/refiner refactor ở chế độ legacy; **chưa** xác nhận toàn bộ image-to-prediction Full do khác combiner và thiếu cùng fixed batch stage snapshots.
