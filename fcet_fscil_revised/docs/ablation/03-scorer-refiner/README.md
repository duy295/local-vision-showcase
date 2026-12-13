# 3 Cosine FRL và refiner

## Cosine thay fuzzy

| Chọn base exemplar | Query matching |
| --- | --- |
| Cosine | Cosine |

```powershell
$cosineBase = "$runs/cosine/base"
& $py train/Ec_generate.py @baseArgs --selection cosine --backbone_pth "$weights/backbone_full.pth" --ec_size 30 --output_dir $cosineBase
& $py train/predict_all.py --ec_json_dir $cosineBase --test_dir $testDir --test_class_limit $nBase --output_json "$runs/cosine/test_s0.json"
```

`predict_all.py` đọc `ec_config.json` trong chính thư mục base EC để dùng lại backbone và cosine. Matching dùng đủ base exemplar đã chọn. Điểm cặp là trung bình cosine của final, global và patch, chuyển sang thang [0, 1] ở cả hai bước. Với session novel, tạo novel EC từ `$cosineBase` rồi truyền thêm `--novel_ec_dir` khi test. Nếu dùng kết quả Full có sẵn để đối chiếu, giữ cùng protocol và cùng CLIP query top-k nếu Full dùng prior này.

## FRL

| Dòng | Lệnh thêm khi train |
| --- | --- |
| Full soft MSE + margin | `--target_mode soft` |
| E05 hard MSE | `--target_mode hard --no_margin` |
| E06 soft MSE | `--target_mode soft --no_margin` |
| E07 hard MSE + margin | `--target_mode hard` |

```powershell
$ranks = "$runs/cub_train_ranks.json"
$embeddings = "$repo/my_fscil_data/output_json/output_json"
New-Item -ItemType Directory -Force $runs | Out-Null
& $py backbone/sort_dataset_by_mean.py --data_dir $trainDir --output_file $ranks
& $py train/main.py --root $trainDir --dataset cub200 --num_classes $nBase --output_json_path $embeddings --sorted_json_path $ranks --seed $seed --batch_size 32 --freeze_backbone --target_mode hard --no_margin --ckpt_dir "$runs/scorer_e05"
```

Đổi switch theo bảng và lưu checkpoint riêng. Giữ chung seed, train split, backbone và ngân sách train. Mặc định giữ ngưỡng âm `alpha` của code gốc. Dùng `--negative_margin alpha_max` khi công thức đã chốt là `alpha + alpha_soft`. Sau khi đổi scorer, tạo lại EC và prediction phụ thuộc vào scorer đó.

## Refiner

Dùng cùng matching JSON, split train/validation và seed cho `train/new_train.py --model_type kan`, `mlp` và `linear`. Đặt `--lambda_aux 0` cho cả ba khi muốn cùng objective. Nhánh None lấy top-1 từ `predict_all.py`.

```powershell
# $trainEc và $testEc là hai matching JSON từ các tập ảnh tách biệt.
foreach ($head in @('kan', 'mlp', 'linear')) {
    & $py train/new_train.py --ec_json $trainEc --model_type $head --seed $seed --lambda_aux 0 --model_path "$runs/$head.pth" --output_json "$runs/${head}_train.json"
    & $py train/new_train.py --ec_json $testEc --eval_only --model_path "$runs/$head.pth" --output_json "$runs/${head}_test.json"
}
```

Đọc `evaluation.accuracy`, `candidate_recall` và `accuracy_given_candidate` từ output test. Candidate được dựng từ các bảng score. Mẫu train thiếu lớp đúng trong candidate được bỏ qua khi tối ưu refiner.
