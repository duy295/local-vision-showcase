# Đối chiếu KAN hiện có

Đối chiếu nguồn ngày 2026-11-19:

- `train/kan_fusion_ranker.py`: nguồn KAN cho luồng Model mới.
- `fcet_fscil_revised/code/train/new_train.py`: nguồn module so sánh cũ.

## Khác biệt

| Thành phần | Ranker gốc | Bản revised |
|---|---|---|
| Spline | `SplineTransform`: biến đổi từng chiều bằng nội suy tuyến tính trên grid | Cùng kiểu spline và cùng thứ tự tính |
| Trước head | Bốn `ModalityEncoder`, `CrossModalAttention`, linear fusion nằm trực tiếp trong `KANRanker` | Các thành phần này nằm trong `FusionBackbone`, thuộc tính `backbone` của ranker |
| Head KAN | `sp1 → fc1/SiLU → dropout → sp2 → fc2/SiLU → out` | Cùng thứ tự và kích thước mặc định |
| Key checkpoint frontend | `ecf_enc.*`, `cross.*`, `fusion.*`… | `backbone.ecf_enc.*`, `backbone.cross.*`, `backbone.fusion.*`… |
| Nhánh so sánh | Chỉ KAN | Có `MLPRanker` và factory `build_model` chọn KAN/MLP |
| Frontend MLP | Không có | Chia sẻ kiểu `FusionBackbone` với KAN; mỗi model có bộ tham số riêng |

Với cùng tham số và weight được ánh xạ đúng prefix, hai KAN biểu diễn cùng phép tính. Checkpoint của hai bản không thể load strict lẫn nhau chỉ bằng đổi tên class vì key frontend khác nhau. MLP revised dùng các lớp Linear/SiLU/Dropout thay cho spline; số tham số hai nhánh không được mặc định coi là bằng nhau.

## Ràng buộc cho module mới

- Nhánh KAN phải dùng trực tiếp class KAN mà `Model/Kan-model.py` cung cấp, tránh tạo bản sao kiến trúc rồi để lệch về sau.
- Giữ nhánh MLP, cùng nguồn tín hiệu CLIP/fuzzy và cùng cách chuẩn hóa/split cho so sánh.
- Từ “probabilistic” ở đầu ra chỉ xác suất softmax qua các candidate của ranker; đây không phải một phương pháp KAN mới.
- Hàm `_build_group_sample` cũ bắt buộc nhãn đúng và chèn nhãn đó vào candidate. Luồng inference mới phải tạo candidate/feature độc lập nhãn; nhãn chỉ phục vụ loss hoặc metrics.
- Không chạy `main` cũ để vừa train vừa báo test trên cùng JSON. Luồng mới cần train/test tách biệt.

Tài liệu này là đối chiếu code, không phải bằng chứng benchmark hoặc kiểm thử runtime.
