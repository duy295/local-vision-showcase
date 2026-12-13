# Huấn luyện fuzzy trên VietForest

[Notebook Colab](../colab_vietforest_fuzzy.ipynb) dùng ảnh có nhãn trên Google Drive và các vector văn bản đã xuất trong [artifacts/vietforest/clip](../artifacts/vietforest/clip/). Trong Colab, chọn runtime GPU, sửa `REPO_URL`, `BRANCH` và `DATASET_ROOT` trong ô cấu hình rồi chạy lần lượt. Notebook ghi kết quả vào Drive.

## Chuẩn bị ảnh

Notebook mặc định đọc `/content/drive/MyDrive/anh-co-Lan`. Các thư mục `0001`, `0002`, `0003` tương ứng với ID `00001`, `00002`, `00003` trong [plants_by_class](../LLM-description/plants_by_class/). Ví dụ `0001/` được đọc theo `class_id` của [00001.json](../LLM-description/plants_by_class/00001.json), tên khoa học `Fokienia hodginsii`. Embedding được tra bằng cùng ID, ví dụ `00001_final.json`.

- Notebook dùng `TRAIN_FRACTION = 0.60` để chia khoảng **60% train và 40% test trong từng lớp** sau khi lọc trùng. Với ảnh chưa chia sẵn, train lấy ảnh đầu theo thứ tự tự nhiên của tên file. Với ảnh đã chia sẵn, chế độ tỷ lệ lấy theo thứ tự train, validation, test rồi chia lại. Có thể dùng cùng chế độ từ dòng lệnh với `--train-fraction 0.6`.
- Chế độ dòng lệnh mặc định `--train-images-per-class 50` giữ phân bổ test cũ và gộp ảnh validation vào tập train. Trainer cũng tự gộp validation vào train khi đọc manifest ba tập từ lượt cũ.
- Manifest lưu đường dẫn tương đối và SHA-256 của từng ảnh. Với chế độ tỷ lệ, manifest lưu tỷ lệ yêu cầu và số ảnh train lớn nhất quan sát được ở một lớp. Mỗi lớp cần ít nhất 2 ảnh train và 1 ảnh test sau khi bỏ bản sao chính xác. Nếu có ảnh chụp liên tiếp của cùng cây, dùng split được nhóm theo cây hoặc buổi chụp.
- Dòng lệnh mặc định chọn **100 lớp đầu theo ID `00001`–`00100`**. Notebook bỏ thêm `00008` theo `EXCLUDED_BASE_IDS`. Các lớp `00101`–`00156` dành cho những session sau. Muốn chọn một danh sách base khác, đặt `BASE_IDS_FILE` thành đường dẫn file TXT có tối đa 100 ID, mỗi dòng một ID. Có thể ghi `0001` hoặc `00001`.

## Chạy bằng dòng lệnh

Các lệnh dùng Python 3.11+, torch/torchvision có CUDA tương thích và Pillow. Chạy từ thư mục gốc repo. ResNet50 tải trọng số ImageNet V1 qua torchvision nếu cache chưa có.

```bash
python -m train.vietforest_fuzzy prepare \
  --dataset-root "/content/drive/MyDrive/anh-co-Lan" \
  --manifest "/content/drive/MyDrive/VietForest_runs/splits.json" \
  --train-fraction 0.6

python -m train.vietforest_fuzzy train \
  --dataset-root "/content/drive/MyDrive/anh-co-Lan" \
  --manifest "/content/drive/MyDrive/VietForest_runs/splits.json" \
  --run-dir "/content/drive/MyDrive/VietForest_runs/fuzzy-run-01" \
  --device cuda --batch-size 16 --epochs 30 --steps-per-epoch 200
```

## Loss fuzzy hoạt động thế nào

Trainer gọi trực tiếp [StructureAwareClipLoss](../backbone/loss.py) với điểm fuzzy của một cặp ảnh, hai vector đặc trưng ảnh, hai rank nội lớp và hai nhãn. `metrics.json` lưu các tham số loss của lượt chạy.

- **Cặp cùng lớp.** Rank được tính riêng từ các ảnh đã vào tập train. Rank 0 là ảnh gần trung tâm đặc trưng ResNet của lớp nhất. Độ gần rank là `clamp(1 - abs(rank1 - rank2) / 60, 0, 1)`. Target là `0.9 + (0.987 - 0.9) × trung_bình(độ_gần_rank, cosine_ảnh)`.
- **Cặp khác lớp.** Target là `0.05 + 0.2 × trung_bình(cosine_BioCLIP, cosine_ảnh)`. `cosine_BioCLIP` lấy từ hai embedding văn bản tương ứng với hai ID lớp. Cosine được giới hạn trong khoảng 0–1 trước khi ghép vào target.
- Loss tính MSE giữa điểm fuzzy và target, cộng penalty khi điểm cùng lớp dưới 0.9 hoặc điểm khác lớp trên 0.05. Loss lấy trung bình riêng cho từng nhóm cặp rồi cộng hai giá trị để số lượng cặp khác nhau trong batch vẫn có trọng số cân bằng.

Trainer đánh giá test một lần bằng trọng số ở epoch cuối và các exemplar từ tập train. Trong lúc huấn luyện, log hiển thị số epoch và train loss.

Thư mục run chứa `splits.json`, `ranks.json`, `support.json`, `metrics.json`, `last.pth`, `backbone_full.pth`, `relation_full.pth` và `score_combiner_full.pth`. `last.pth` chứa toàn bộ trọng số của epoch cuối. Ba tệp thành phần tương thích với `FuzzyModel.load`. Mỗi lần chạy chọn một `--run-dir` mới.

## Sinh exemplar sau khi train

Chạy [train.vietforest_exemplars](../train/vietforest_exemplars.py) từ terminal sau khi notebook đã lưu `splits.json` và ba checkpoint fuzzy. Dùng `--run-dir` trỏ tới thư mục lượt train đã hoàn tất. Các lệnh dưới đây minh họa đường dẫn khi dữ liệu Drive đã được mount. Trên Windows, dùng `.\env\Scripts\python.exe` và đường dẫn cục bộ của bộ ảnh, thư mục run và thư mục support.

1. Sinh exemplar base từ các ảnh trong phần `train` của manifest. Fuzzy xếp hạng ảnh theo độ tương đồng trung bình với các ảnh khác cùng lớp.

   ```bash
   python -m train.vietforest_exemplars base \
     --dataset-root "/content/drive/MyDrive/anh-co-Lan" \
     --run-dir "/content/drive/MyDrive/VietForest_runs/fuzzy-run-01" \
     --output-dir "output_json/vietforest/ec_base" \
     --ec-size 20 --device cuda
   ```

2. Sinh exemplar novel từ các ảnh support. Đặt `--fewshot-root` tới thư mục chứa ảnh support theo ID, ví dụ `0101/` hoặc `00101/`. Lệnh dưới đây chọn 5 ảnh đầu theo tên file trong mỗi lớp yêu cầu. Ảnh test của các lớp novel cần đặt riêng khỏi thư mục support khi chuẩn bị dữ liệu.

   ```bash
   python -m train.vietforest_exemplars novel \
     --dataset-root "/content/drive/MyDrive/anh-co-Lan" \
     --run-dir "/content/drive/MyDrive/VietForest_runs/fuzzy-run-01" \
     --base-ec-dir "output_json/vietforest/ec_base" \
     --fewshot-root "/content/drive/MyDrive/VietForest_support" \
     --novel-ids 00101 00102 \
     --output-dir "output_json/vietforest/ec_novel_session_1" \
     --shots 5 --donor-classes 10 --donor-exemplars 30 --device cuda
   ```

   Lệnh `novel` dùng bộ BioCLIP cục bộ ở `weights/bioclip/`. Xem [lệnh tải checkpoint](BIOCLIP_VIETFOREST.md#chạy-trên-google-colab) nếu cần tải trên máy chạy exemplar.

BioCLIP đọc đúng bậc `family`, `genus` và `species` từ JSON theo ID lớp base. Chuỗi được đưa thẳng vào tokenizer theo kiểu mẫu, ví dụ `Plantae Tracheophyta Pinopsida Pinales Cupressaceae Fokienia Fokienia hodginsii (fokienia hodginsii)`. Cấp chi hoặc họ là điểm dừng khi JSON thiếu định danh loài. Cosine gốc giữa ảnh few-shot và các prompt lớp base được lấy trung bình để chọn donor. Các đoạn exemplar của donor sau đó được chấm bởi fuzzy, xếp hạng và lọc trùng bằng luồng EC của repo.

Mỗi thư mục output chứa `<ID>_Ec.json`, `Ec_all_classes.json` và `ec_config.json`. JSON lớp novel lưu danh sách lớp donor, prompt đã dùng, cosine và `donor_class_id` cho từng ảnh lấy từ base.

## Xuất lại vector BioCLIP khi thay đổi prompt

Repo chứa sẵn **156 vector 512 chiều** theo ID và file `metadata.json` về prompt và checkpoint. Notebook sẽ xuất lại nếu thiếu các vector. Có thể chạy thủ công với:

```bash
python -m pip install open-clip-torch==3.2.0
python -m src.export_vietforest_embeddings --download --device cuda
```

## Đưa các file chạy lên Git

Lệnh dưới đây chọn các file cho pipeline VietForest. Kiểm tra `git diff --cached --stat` trước khi commit, sau đó dùng nhánh đã push trong ô `BRANCH` của notebook.

```bash
git add .gitignore colab_vietforest_fuzzy.ipynb docs/VIETFOREST_FUZZY.md docs/BIOCLIP_VIETFOREST.md LLM-description/plants.json LLM-description/plants_by_class/ artifacts/vietforest/clip/ src/bioclip_plants.py src/export_vietforest_embeddings.py train/vietforest_fuzzy.py utils/vietforest.py Model/__init__.py Model/FuzzyModel.py backbone/feature_extract.py backbone/loss.py
```

Giữ ảnh và kết quả huấn luyện trên Drive. `.gitignore` đã loại thư mục checkpoint BioCLIP cục bộ.
