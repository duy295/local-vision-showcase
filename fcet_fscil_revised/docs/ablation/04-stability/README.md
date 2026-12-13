# 4 Accuracy theo session

Dùng cùng tập query và cùng tập lớp đã thấy cho các nhánh tại từng session. `predict_all.py` ghi accuracy dạng tỷ lệ từ 0 đến 1. Nếu test dùng CLIP top-k, đọc `top1_accuracy_final` cho nhánh final. Nếu dùng refiner, `new_train.py` ghi `evaluation.accuracy` theo phần trăm.

Kiểm tra `num_skipped = 0` và số query trong JSON trước khi điền bảng. Tính A₀ từ session 0, A_T từ session 10, A_avg là trung bình accuracy 11 session và PD = A₀ − A_T theo điểm phần trăm. Base accuracy và novel accuracy dùng các nhóm query tương ứng trong cùng lần prediction.
