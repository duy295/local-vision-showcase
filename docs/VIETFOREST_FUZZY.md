# Huấn luyện fuzzy trên VietForest

[Notebook Colab](../colab_vietforest_fuzzy.ipynb) dùng ảnh có nhãn trên Google Drive và các vector văn bản đã xuất trong [artifacts/vietforest/clip](../artifacts/vietforest/clip/). Trong Colab, chọn runtime GPU, sửa `REPO_URL`, `BRANCH` và `DATASET_ROOT` trong ô cấu hình rồi chạy lần lượt. Notebook ghi kết quả vào Drive.

## Chuẩn bị ảnh

Notebook mặc định đọc `/content/drive/MyDrive/anh-co-Lan`. Các thư mục `0001`, `0002`, `0003` tương ứng với ID `00001`, `00002`, `00003` trong [plants_by_class](../LLM-description/plants_by_class/). Ví dụ `0001/` được đọc theo `class_id` của [00001.json](../LLM-description/plants_by_class/00001.json), tên khoa học `Fokienia hodginsii`. Embedding được tra bằng cùng ID, ví dụ `00001_final.json`.

- Mỗi lớp dùng **tối đa 50 ảnh đầu theo thứ tự tự nhiên của tên file**. Ví dụ `img2.jpg` đứng trước `img10.jpg`. Đổi giới hạn bằng `TRAIN_IMAGES_PER_CLASS` trong Colab. Thứ tự lấy ảnh vào split cố định, còn sampler lấy cặp ảnh khi train bằng seed.
- Nếu chưa có split, chọn ảnh train trước và chừa tối thiểu một ảnh mỗi lớp cho validation và một ảnh cho test. Validation lấy khoảng 10% số ảnh của lớp trong phần còn lại, với điều kiện vẫn còn ảnh test. Test dùng các ảnh còn lại. Nếu đã chia sẵn `train`, `val` và `test`, cap 50 ảnh trong `train` và giữ hai tập đánh giá. Với `train` và `test` sẵn có, trích validation từ phần ảnh train còn lại.
- Chạy lại bước `prepare` để tạo manifest cho 100 lớp base. Manifest lưu giới hạn ảnh, ánh xạ ID sang tên khoa học, đường dẫn tương đối và SHA-256 của từng ảnh.
- Mỗi lớp được train cần ít nhất 2 ảnh train, 1 ảnh validation và 1 ảnh test sau khi bỏ bản sao chính xác. Nếu có ảnh chụp liên tiếp của cùng cây, dùng split được nhóm theo cây hoặc buổi chụp.
- Mặc định, lượt train base dùng **100 lớp đầu theo ID `00001`–`00100`**. Validation và test của lượt này cũng dùng 100 lớp base. Các lớp `00101`–`00156` dành cho những session sau. Muốn chọn một danh sách base khác, đặt `BASE_IDS_FILE` thành đường dẫn file TXT có tối đa 100 ID, mỗi dòng một ID. Có thể ghi `0001` hoặc `00001`.

## Chạy bằng dòng lệnh

Các lệnh dùng Python 3.11+, torch/torchvision có CUDA tương thích và Pillow. Chạy từ thư mục gốc repo. ResNet50 tải trọng số ImageNet V1 qua torchvision nếu cache chưa có.

```bash
python -m train.vietforest_fuzzy prepare \
  --dataset-root "/content/drive/MyDrive/anh-co-Lan" \
  --manifest "/content/drive/MyDrive/VietForest_runs/splits.json" \
  --train-images-per-class 50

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

Checkpoint được chọn theo macro top-1 validation sau giai đoạn warm-up. Điểm test được tính một lần bằng checkpoint được chọn và các exemplar từ tập train.

Thư mục run chứa `splits.json`, `ranks.json`, `support.json`, `metrics.json`, `best.pth`, `backbone_full.pth`, `relation_full.pth` và `score_combiner_full.pth`. Ba tệp cuối tương thích với `FuzzyModel.load`. Mỗi lần chạy chọn một `--run-dir` mới.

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
