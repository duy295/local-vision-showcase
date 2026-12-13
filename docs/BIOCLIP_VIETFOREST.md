# Chạy BioCLIP với VietForest

Để dùng các embedding BioCLIP huấn luyện fuzzy, xem [hướng dẫn train trên Colab](VIETFOREST_FUZZY.md).

Để chọn lớp donor bằng cosine BioCLIP và sinh exemplar bằng fuzzy, xem [luồng sinh exemplar](VIETFOREST_FUZZY.md#sinh-exemplar-sau-khi-train).

[plants.json](../LLM-description/plants.json) dùng ID gốc `00001`–`00156` làm khóa. `bioclip_name` là chuỗi đầu vào theo thứ tự `Kingdom Phylum Class Order Family Genus species (English common name)`. Ví dụ với ID `00014`, chuỗi là `Plantae Tracheophyta Magnoliopsida Sapindales Anacardiaceae Mangifera indica (mango)`.

Phần trong ngoặc xuất hiện khi có tên thường gọi tiếng Anh trong nguồn tham khảo. Với nhãn xác định đến cấp chi hoặc họ, chuỗi dừng ở cấp đó. Phân loài dùng tên loài trong chuỗi 7 bậc và giữ tên phân loài ở `scientific_name`. Các bậc cao dựa trên [GBIF Species API](https://techdocs.gbif.org/en/openapi/v1/species). Tên thường gọi được đối chiếu với GBIF, [bảng tên của BioCLIP Demo](https://huggingface.co/spaces/imageomics/bioclip-demo/blob/main/txt_emb_species.json) và [từ điển tên thực vật Việt–Anh](https://ftp.edrdg.org/pub/Nihongo/A_Translator%2Cs_Vietnamese_English_Dictionary_of_Plant_Names.pdf).

## Dùng một file JSON cho mỗi lớp

[plants_by_class](../LLM-description/plants_by_class/) chứa 156 file `<ID>.json`. `class_name` và `clip_prompt` chứa cùng chuỗi phân loại. `scientific_name` giữ danh pháp gốc từ `plants.json`. Tên tiếng Việt để đối chiếu nằm trong `_metadata["#vietnamese_name"]`. Mô tả tổng quan, thuộc tính, chi tiết bộ phận, quan hệ vị trí và chuỗi hình thái `visual_prompt` vẫn có trong mỗi file.

Thêm `--classes LLM-description/plants_by_class` để chạy với các file riêng. Trình chạy dùng chuỗi `clip_prompt` từ thư mục hoặc `bioclip_name` từ file tổng hợp, áp dụng 80 mẫu ImageNet, chuẩn hóa từng vector văn bản và lấy trung bình theo lớp. Vector trung bình được chuẩn hóa lần nữa trước khi tính điểm cosine với ảnh. [Mã nguồn BioCLIP Demo](https://huggingface.co/spaces/imageomics/bioclip-demo/blob/main/app.py)

```powershell
& .\env\Scripts\python.exe -m src.bioclip_plants "G:\My Drive\VietForest" --classes LLM-description/plants_by_class --output vietforest_split_predictions.json
```

## Chạy trên Windows

Từ thư mục gốc của dự án, truyền đường dẫn thư mục ảnh đã đồng bộ với Google Drive hoặc đường dẫn một ảnh.

```powershell
& .\env\Scripts\python.exe -m src.bioclip_plants "G:\My Drive\VietForest" --output vietforest_predictions.json
```

Môi trường `env` trên máy đã có OpenCLIP. Với môi trường mới có PyTorch và torchvision, cài `open_clip_torch==3.2.0`. BioCLIP mặc định đọc checkpoint từ `weights/bioclip` và chọn CUDA khi khả dụng. Dùng `--device cpu` để chạy CPU, hoặc giảm `--batch-size` khi bộ nhớ GPU hạn chế.

## Chạy trên Google Colab

Mount Drive rồi chuyển đến bản sao dự án trên Drive. Thay hai đường dẫn mẫu theo vị trí dự án và ảnh.

```python
from google.colab import drive
drive.mount("/content/drive")
```

```python
%cd "/content/drive/MyDrive/LLM via FSCIL"
%pip install "open_clip_torch==3.2.0"
!python -m src.bioclip_plants "/content/drive/MyDrive/VietForest" --output vietforest_predictions.json
```

Nếu bản sao dự án chưa có checkpoint, tải hai tệp từ [BioCLIP trên Hugging Face](https://huggingface.co/imageomics/bioclip).

```text
hf download imageomics/bioclip open_clip_config.json open_clip_pytorch_model.bin --local-dir weights/bioclip
```

SHA-256 của checkpoint đã kiểm tra trên máy là `e380384f0c30d425d8c6c40f24471f9dd497fbdfa734a89c461a94aee95f0ef4`. [Thông tin tệp chính thức](https://huggingface.co/imageomics/bioclip/blob/main/open_clip_pytorch_model.bin)

## Đối chiếu theo ID

Đặt ảnh trong các thư mục như `VietForest/00001/` hoặc `VietForest/00001 - Pơ mu/`. Chương trình suy ra `expected_id` từ tên thư mục, rồi ghi `predicted_id`, top-k và độ tương đồng cosine cho từng ảnh. Báo cáo tính top-1 và top-k accuracy trên ảnh có `expected_id`. Với ảnh chưa có nhãn, trường này có giá trị `null`.

- `vernacular_match` là tên khoa học suy ra từ nhãn tiếng Việt. `provisional_species` là ánh xạ cấp loài cần kiểm tra lại. `unresolved_species` dùng cấp chi hoặc họ khi tên gọi còn mơ hồ. Các ứng viên được ghi trong `other_taxa_reported_for_label` khi có căn cứ.
- Các nhóm `00023/00027`, `00080/00081/00082` và `00123/00124` có cùng tên khoa học theo cách chuẩn hóa trong file. Hai ID `00128/00132` cùng dừng ở họ Rutaceae. Các ID trong mỗi nhóm dùng cùng chuỗi phân loại và vẫn được đối chiếu riêng khi tính accuracy.
- Thứ tự và ID lấy từ `classes.txt` và khớp danh sách VietForest. Tên thực vật dựa trên nguồn lâm nghiệp Việt Nam và đối chiếu danh pháp từ Kew/GBIF. Nguồn tham khảo gồm [VietForest](https://comvis-hust.github.io/datasets/VietForest.html), [danh mục cây rừng Phú Thọ](https://thuvienphapluat.vn/van-ban/Linh-vuc-khac/Quyet-dinh-58-2025-QD-UBND-Danh-muc-loai-cay-sinh-truong-nhanh-cay-sinh-truong-cham-Phu-Tho-678658.aspx), [hệ thực vật Vườn quốc gia Ba Vì](https://vuonquocgiabavi.com.vn/khoa-hoc-va-htqt/he-thuc-vat/), [Trees of Laos and Vietnam](https://repository.naturalis.nl/pub/525995/BLUM2004049002001.pdf), [Plants of the World Online](https://powo.science.kew.org/) và [GBIF](https://www.gbif.org/species/search).
