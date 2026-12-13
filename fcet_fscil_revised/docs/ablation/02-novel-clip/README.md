# 2 CLIP khi tạo novel EC

Chạy cùng `train/Ec_synthesizer.py`. Hai nhánh dùng cùng base EC, 5 support, checkpoint scorer, cap donor và các bước vote, chấm điểm, dedup của pipeline gốc.

| Tạo novel EC | Đặc trưng tìm lớp donor và phân đoạn |
| --- | --- |
| CLIP | CLIP ảnh và prior tên lớp |
| Không CLIP | Đặc trưng ảnh từ backbone EC |

```powershell
$session = 1
& $py train/Ec_synthesizer.py @novelArgs --base_ec_dir $base --session $session --max_exemplars 25 --output_dir "$runs/with_clip/novel"
& $py train/Ec_synthesizer.py @novelArgs --base_ec_dir $base --session $session --max_exemplars 25 --output_dir "$runs/without_clip/novel" --no_clip
```

Cả hai nhánh vẫn transfer donor. `--no_clip` chỉ áp dụng khi tạo novel EC. Khi test, dùng cùng cấu hình matching và cùng CLIP query top-k nếu pipeline đang dùng prior đó.

```powershell
$seen = $nBase + $session * $nNovel
foreach ($mode in @('with_clip', 'without_clip')) {
    & $py train/predict_all.py --weights $weights --ec_json_dir $base --novel_ec_dir "$runs/$mode/novel" --test_dir $testDir --ec_class_limit $seen --test_class_limit $seen --num_segments 0 --output_json "$runs/$mode/test_s$session.json"
}
```

Tạo từng session theo thứ tự và dùng cùng thư mục novel của nhánh để giữ các lớp đã thấy. So các đường dẫn `source=fewshot` giữa hai output để xác nhận support trùng nhau.
