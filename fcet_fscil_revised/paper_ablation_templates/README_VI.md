# Mẫu bảng ablation FCET FSCIL

Các bảng nằm trong `tables/` và được ghép qua `main.tex`. Điền số đo từ [pipeline gốc](../docs/ablation/README.md). Dấu gạch ngang là kết quả chưa đo.

- **Dung lượng và chọn exemplar.** Báo A01–A03 với cap, accuracy và số donor thực nhận.
- **Cosine.** Dùng một dòng cosine khi chọn base và cosine khi test trên chính base EC đã tạo.
- **CLIP.** So hai nhánh có CLIP và không CLIP trong construction của novel EC.
- **FRL và refiner.** Giữ dữ liệu, seed và điều kiện matching như ghi trong caption.

Ghi storage trong phần giới hạn của `main.tex`. Khi điền bảng, xác nhận dataset, 5-shot, số seed, accuracy theo phần trăm và PD theo điểm phần trăm.
