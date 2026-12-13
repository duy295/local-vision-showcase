# Kiểm thử từng mục — Agent 3

## Mục 1: FuzzyModel — PASS (2026-11-19)

Lệnh dùng môi trường của repo, CPU, `torch.set_num_threads(2)`:

```powershell
.\env\Scripts\python.exe tests/test_model_modul_fuzzy.py
.\env\Scripts\python.exe train/predict_all.py --help
.\env\Scripts\python.exe train/Ec_generate.py --help
```

Kiểm thử so với snapshot trước sửa tại `%TEMP%/fscil-model-modul-before-20261119/`; không coi các thay đổi người dùng có sẵn là thay đổi của lần này.

Bằng chứng:

- Load được ba checkpoint thật trong `weights/`; parameter keys của từng thành phần giữ nguyên.
- Combiner của bốn profile khớp **chính xác** combiner gốc trích AST, cả eval và training với cùng RNG seed/dropout.
- Score fuzzy trên ba feature branches khớp công thức cũ với `rtol=0, atol=0`; query một ảnh và support nhiều ảnh được broadcast đúng.
- Training score, input gradients và relation parameter gradients khớp implementation cũ; không detach graph.
- `predict_all` nhánh FuzzyModel có kết quả bằng legacy components; nhánh cosine giữ công thức cũ.
- `ECScorer` và `Ec_generate.compute_class_rankings` delegate mà giữ nguyên score/ranking. Fallback không combiner giữ trung bình ba relation scores.
- Backbone extraction raw/normalized giữ đúng convention của caller.
- Missing checkpoint và yêu cầu combiner nhưng không có path trả lỗi; state_dict có tiền tố DataParallel load được.
- Hash toàn bộ file backbone khớp snapshot; hai script CLIP/KAN gốc giữ nguyên byte. Các caller đã migrate không khởi tạo trực tiếp BilinearRelationNet.
- CLI của predict_all và Ec_generate trả exit 0.

Thay đổi có chủ ý cần ghi nhận: `test.py` không còn âm thầm dự đoán bằng combiner ngẫu nhiên khi không cung cấp combiner checkpoint; thay vào đó báo lỗi. Luồng có đầy đủ checkpoint giữ nguyên kết quả.

Giới hạn: đây là kiểm thử tính tương thích/API và numerical regression, chưa phải train backbone hoặc benchmark CUB đầy đủ.

## Mục 2: KAN train/test từ ảnh — PASS sau sửa (2026-11-19)

Lệnh kiểm thử độc lập:

```powershell
.\env\Scripts\python.exe -X utf8 tests/test_model_modul_kan.py
.\env\Scripts\python.exe -X utf8 Model/Kan-model.py test --test_image <ảnh đầu tiên trong fixture test.json> --checkpoint "$env:TEMP/fscil-kan-model-item2/kan.pth" --output_json "$env:TEMP/fscil-kan-model-item2/agent3_unlabeled.json" --device cpu
```

- 9/9 kiểm thử CPU PASS: Model dùng chính class KAN gốc; 41 features giữ giá trị cũ khi cùng independent pool; đổi/xóa/thêm nhãn không đổi candidates, features hoặc probabilities; nhãn train ngoài pool bị từ chối.
- Normalization được tính riêng từ train indices; dùng outlier lớn ở validation để xác nhận không lọt vào mean/std.
- Save/reload checkpoint giữ chính xác predictions và metadata split.
- Guard train/validation/test kiểm tra canonical paths và SHA256, phát hiện cả bản sao ảnh khác tên; relative manifest và input ảnh không nhãn hoạt động.
- Review lần đầu FAIL vì training query có thể trùng EC support rồi rơi vào validation, tạo self-match ảnh hưởng chọn checkpoint. Agent 2 đã sửa `sample_lineage` để từ chối giao query/support theo path **hoặc** content trước khi train; kiểm thử hồi quy PASS.
- CLI chạy ảnh CUB thật không nhãn bằng checkpoint smoke của Agent 2: exit 0, `total_images=1`, `labeled_images=0`, `accuracy=null`; candidate universe vẫn hai EC classes. Candidates/probabilities bằng chính xác kết quả ảnh đó trong báo cáo có nhãn.
- Review fixture train/report của Agent 2: 10 queries / 2 classes / 1 epoch, 8 train + 2 validation; query/support không giao nhau. Fixture test có 4 ảnh riêng. Đây là smoke test; không diễn giải độ chính xác của fixture là benchmark.

## Mục 4: t-SNE — PASS theo baseline few-shot người dùng xác nhận (2026-11-19)

```powershell
.\env\Scripts\python.exe -X utf8 tests/test_model_modul_tsne.py
.\env\Scripts\python.exe -X utf8 Modul/Tsne/plot_exemplars.py --synth_ec_dir "$env:TEMP/fscil-tsne-item4/ec" --weights weights --feature patch --class_limit 2 --images_per_class 1 --max_iter 250 --output_dir "$env:TEMP/fscil-tsne-item4/agent3_fewshot_output" --device cpu
```

- Người dùng xác nhận baseline là **trung bình đặc trưng các ảnh few-shot của từng lớp**. Đây là định nghĩa cuối cùng, thay thế giả định average toàn bộ ảnh EC đã dùng trong kiểm thử trước.
- 9/9 kiểm thử CPU PASS: per-class/merged layouts, source/weight/rank retention, exact few-shot mean trong cùng không gian đặc trưng, finite inputs, một lần joint fit, cap perplexity, reproducibility và PNG hợp lệ.
- Kiểm thử số học với hai vector few-shot `[1,0,0]`, `[0,1,0]` và một donor `[0,0,1]` cho baseline `[0.5,0.5,0]`; khác mean toàn bộ EC. Không renormalize centroid.
- `--images_per_class` chỉ giới hạn các EC image points được vẽ. Regression cố ý đặt donor rank 1 và hai few-shots rank 2/3, cap 1: baseline vẫn dùng đủ hai few-shot vectors trước khi cap.
- Default không có `source="fewshot"` bị từ chối, không fallback sang toàn bộ EC. Explicit `--average_ec_dir` là nguồn few-shot được người dùng khai báo: tag donor/synthesized bị từ chối; entries không tag được chuyển sang fewshot với `source_original` và declaration provenance.
- Metadata ghi số few-shot của từng lớp, công thức không donor, nguồn ảnh và plot cap. Flag cùng source so selected paths thực tế.
- CLI độc lập trên ảnh CUB thật: patch features 512 chiều, cap 1 cho hai lớp, 2 EC points + 2 few-shot means = 4 points, effective perplexity 3, exit 0. CSV/metadata được kiểm tra và PNG được xem trực tiếp: title/legend nêu rõ few-shot averages, không clipping.

Fixture này dùng ảnh thật nhưng trường source fewshot/synthesized được gán để kiểm thử parser; **không** phải bằng chứng original fuzzy synthesizer đã chạy trên các lớp đó. Agent 4 kiểm thử bằng output synthesizer thật khi kiểm thử hệ thống.

## Mục 3: KAN versus MLP — PASS (2026-11-19)

```powershell
.\env\Scripts\python.exe -X utf8 tests/test_model_modul_comparison.py
.\env\Scripts\python.exe -X utf8 Modul/KAN_vs_MLP/compare.py test --test_image <ảnh đầu tiên trong fixture test.json> --checkpoint_dir "$env:TEMP/fscil-comparison-item3" --output_json "$env:TEMP/fscil-comparison-item3/agent3_unlabeled.json" --device cpu
```

- 6/6 kiểm thử CPU PASS. KAN của module là chính class `Model.kan_model.KANRanker`, không phải bản sao.
- KAN revised và Model cho logits bằng chính xác sau khi ánh xạ prefix frontend (`backbone.*`), cả training/eval và encoder bật/tắt.
- MLP mới giữ state_dict keys, logits và embeddings bằng chính xác MLP revised, cả training/eval và encoder bật/tắt.
- Hai nhánh dùng chung train routine; checkpoints lưu cùng split, normalization, seed và các thiết lập train. Thay đổi riêng seed/normalization/pipeline config bị guard từ chối khi so sánh.
- Save/reload của cả hai nhánh thành công. Đổi hoặc bỏ labels không đổi predictions/candidates/probabilities, chỉ thay metrics.
- CLI độc lập chạy cùng ảnh CUB thật không nhãn qua cả hai model, exit 0. `labeled_images=0`, `accuracy=null`; probabilities của mỗi model bằng chính xác báo cáo có nhãn của cùng ảnh. Số tham số fixture: KAN 19,225 và MLP 19,201; không khẳng định ngân sách tham số bằng nhau.
- Tài liệu đối chiếu KAN mô tả đúng khác biệt frontend container/key prefix và việc giữ phép tính đầu ra; source revised không bị sửa trong mục này.

Kiểm thử một epoch/dữ liệu nhỏ chỉ xác nhận luồng chạy và fairness của protocol, không kết luận KAN hay MLP tốt hơn trên benchmark.

## Mục 5: Cosine synthesis + cosine query prediction — PASS (2026-11-19)

```powershell
.\env\Scripts\python.exe -X utf8 tests/test_model_modul_cosine.py
.\env\Scripts\python.exe -X utf8 Modul/Cosine/test_cosine.py --ec_json_dir "$env:TEMP/fscil-kan-model-item2/ec" --novel_ec_dir "$env:TEMP/fscil-cosine-item5/agent3_ec" --test_image <ảnh đầu tiên trong fixture test.json> --backbone_pth weights/backbone_full.pth --num_segments 0 --output_json "$env:TEMP/fscil-cosine-item5/agent3_unlabeled.json" --device cpu
```

- 6/6 kiểm thử CPU PASS: cosine đối/ngang/cùng hướng cho score 0 / 0.5 / 1; mean/sum và trung bình ba branches đúng công thức helper gốc.
- Intra-class ranking bỏ self; file EC có rank fuzzy cũ không quyết định ảnh được giữ khi giới hạn top-k. Numeric class limits áp dụng trước path validation cả directory lẫn merged JSON; `001.Zebra` hợp lệ được chọn trước `101.Ant` có path lỗi.
- Test labels chỉ ảnh hưởng metrics, không đổi class universe, selection hoặc score. Guard path/content kiểm tra cả EC candidates không được chọn vào representatives.
- Frozen backbone thật load được, không có relation/combiner hoặc disk feature cache; patch để cấm FuzzyModel/CLIP loading không làm hỏng cosine flow.
- Agent 3 chạy lại cosine synthesis thực sự trên 2 base EC classes và 2 ảnh few-shot của class 003, cấm FuzzyModel/CLIP loading bằng mock guard. Kết quả exit 0, 4 EC entries = 2 fewshot + 2 synthesized donors; paths tồn tại, metadata ghi cosine/no-CLIP. Output ở `%TEMP%/fscil-cosine-item5/agent3_ec/`.
- Query CLI độc lập bằng backbone thật và EC vừa tổng hợp: exit 0, một ảnh không nhãn, ba candidate classes, `accuracy=null`. Class scores/top-k bằng chính xác báo cáo có nhãn của cùng ảnh.
- Related-class ranking dùng signed cosine final-feature centroid theo nhánh no-CLIP của original; EC/query score dùng triplet cosine trên thang [0,1]; tài liệu ghi rõ hai convention. Original segmentation/hybrid/vote/dedup stages được reuse.

Tất cả mục 1–5 đã PASS kiểm thử riêng. Đây là CPU unit/numerical/CLI smoke evidence, chưa phải benchmark train/test toàn bộ dataset; Agent 4 vẫn cần kiểm thử toàn hệ thống.
