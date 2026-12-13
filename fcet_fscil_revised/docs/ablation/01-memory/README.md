# 1 Dung lượng và chọn exemplar

Dùng biến từ [phần 0](../00-protocol/README.md). Giữ ba thí nghiệm A01–A03.

| Mục | Thay đổi | Giữ cố định |
| --- | --- | --- |
| A01 | Base cap 5, 15, 30 | Support, donor cap, quy tắc chọn và matching |
| A02 | Donor cap 5, 15, 25 | Cùng base EC, 5 support và quy tắc transfer |
| A03 | Random base so với fuzzy | Tập train, số exemplar mỗi lớp, transfer và matching |

```powershell
foreach ($cap in @(5, 15, 30)) {
    & $py train/Ec_generate.py @baseArgs @fuzzyArgs --ec_size $cap --output_dir "$runs/base_$cap"
}
& $py train/Ec_generate.py @baseArgs --selection random --seed $seed --ec_size 30 --output_dir "$runs/base_random30"
```

Dùng `$runs/base_30` làm cặp fuzzy của `base_random30`. Sau khi đổi base EC ở A01 hoặc A03, tạo lại novel EC từ đúng thư mục base đó. Với A02, chạy cùng lệnh cho từng session đang đo.

```powershell
$session = 1
foreach ($cap in @(5, 15, 25)) {
    & $py train/Ec_synthesizer.py @novelArgs --base_ec_dir $base --session $session --max_exemplars $cap --output_dir "$runs/donor_$cap"
}
```

`--max_exemplars` là cap donor trong script gốc. Ví dụ cap 25 cùng 5 support cho tổng tối đa 30. Đọc `num_synthesized` trong từng novel EC để ghi số donor thực nhận. Khi test các mức budget, dùng `--num_segments 0` để matching sử dụng toàn bộ exemplar đã lưu.
