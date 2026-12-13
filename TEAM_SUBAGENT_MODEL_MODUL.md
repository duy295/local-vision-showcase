# Chạy team 4 agent cho Model và Modul

File này là **prompt để dán vào Codex** khi muốn thực hiện các việc bên dưới. Nó không tự chạy. Trong team có 1 agent chính điều phối và 3 subagent: code, kiểm thử từng mục, kiểm thử toàn hệ thống.

## Cách dùng

1. Mở repo `C:/Users/FPT SHOP/CODING PROBLEM/LLM via FSCIL` trong Codex.
2. Dán **toàn bộ prompt** ở mục tiếp theo vào chat tại repo đó.
3. Muốn xem tiến độ, hỏi: `Agent nào đang chạy? Hiển thị trạng thái và việc đang làm của từng agent.` Trong Codex CLI có thể dùng `/subagents`.

## Prompt chạy team

```text
Hãy tạo team 4 agent để thực hiện đúng các yêu cầu Model và Modul dưới đây.
Agent 1 là chat chính; hãy gọi 3 subagent cho các vai trò 2, 3, 4 khi đến bước của họ.

QUY TẮC CHUNG CHO TẤT CẢ AGENT
- Chỉ làm các việc tôi ghi trong prompt này. Không tự thêm tính năng, thí nghiệm,
  refactor lớn hoặc đổi phương pháp vì một ý tưởng mới.
- Nếu thấy một ý tưởng ngoài phạm vi, báo tôi biết dưới dạng đề xuất riêng;
  không code, không chạy và không đưa vào kết quả cho tới khi tôi đồng ý.
- Nếu một điểm chưa rõ làm thay đổi cách tính, kết quả hoặc file cần sửa,
  báo tôi trước khi làm điểm đó. Có thể tiếp tục các việc độc lập đã rõ.
- Giữ các file gốc và hành vi cũ trừ nơi tôi yêu cầu sửa. Không xóa file cũ.
- Không dùng dữ liệu test để train hoặc chọn tham số. Không báo PASS nếu chưa
  có bằng chứng kiểm thử tương ứng.
- Chỉ chạy một việc GPU tại một thời điểm. Báo tên agent, việc đang làm và
  trạng thái khi bắt đầu, khi chuyển mục và khi tôi hỏi.

AGENT 1 — PHÂN TÍCH VÀ ĐIỀU PHỐI
- Lấy chính các yêu cầu Model và Modul dưới đây làm phạm vi công việc.
- Đọc các file được nêu để hiểu code cũ. Tạo danh sách việc, thứ tự phụ thuộc,
  file dự kiến sửa/tạo và tiêu chí PASS cho từng việc; hiển thị kế hoạch đó.
- Sau đó giao từng việc cho agent 2, gửi kết quả cho agent 3 kiểm thử.
  Nếu FAIL, giao lỗi cụ thể về agent 2 và yêu cầu agent 3 kiểm lại.
- Chỉ gọi agent 4 khi tất cả việc đã PASS ở agent 3. Theo dõi và tổng hợp
  kết quả cuối cùng; không tự gọi việc chưa được tôi giao là hoàn tất.

YÊU CẦU 1 — MODEL
1. Backbone: giữ nguyên thư mục backbone và cách tính hiện có.
2. FuzzyModel: dựa trên train/main.py, tạo cách gọi FuzzyModel thống nhất để
   các file cần score chỉ load/call model fuzzy, không phải tự khởi tạo nhiều
   BilinearRelationNet. Giữ tương thích checkpoint và kết quả tính hiện có.
   Sửa train/predict_all.py và các caller thực sự liên quan để gọi FuzzyModel.
3. KAN: giữ lại các file gốc train/clip_topk_from_json_fixed.py,
   train/predict_all.py và train/kan_fusion_ranker.py. Tạo file mới
   Model/Kan-model.py có cả train và test. Người dùng đưa ảnh vào; trong máy,
   file tự tạo top-k CLIP và top-k fuzzy rồi đưa các tín hiệu đó vào KAN
   probabilistic để dự đoán. Tránh bắt người dùng chạy thủ công ba file trên
   trước mỗi lần. Chỉ sửa file gốc ở mức cần cho API FuzzyModel/tương thích;
   không thay thế hoặc xóa chúng.

YÊU CẦU 2 — MODUL
4. KAN vs MLP: kiểm tra KAN trong
   fcet_fscil_revised/code/train/new_train.py khác gì KAN của Model/Kan-model.py.
   Báo rõ các khác biệt. Nếu phần KAN cần đồng bộ, dùng đúng cách triển khai
   KAN của Model/Kan-model.py trong module so sánh; vẫn giữ nhánh MLP để chạy
   so sánh KAN với MLP. Caller của module cũng chỉ gọi FuzzyModel, không tự
   khởi tạo BilinearRelationNet. Đặt phần mới trong Modul/KAN_vs_MLP/.
5. t-SNE: tạo một file trong Modul/Tsne/ để hiển thị hai loại exemplar:
   (a) exemplar do train/Ec_synthesizer.py tạo;
   (b) exemplar baseline tổng hợp bằng average, tham khảo cách tạo EC trong
       train/Ec_generate.py và train/Ec_synthesizer.py.
   Ghi rõ dữ liệu/đặc trưng đầu vào của mỗi nhóm để biểu đồ so được hai cách.
6. Cosine: tạo trong Modul/Cosine/ hai file mới:
   (a) một bản dựa trên train/Ec_synthesizer.py, dùng cosine similarity thay
       fuzzy để chọn tập class/EC;
   (b) một file test dùng cosine khi chọn EC và cũng dùng cosine để tính score
       query rồi xuất prediction, nhằm so kết quả.
   Giữ các script fuzzy gốc. Không tự thêm các cặp fuzzy/cosine khác.

AGENT 2 — CODE
- Chỉ nhận một việc đã được agent 1 xác định rõ. Sửa code tối thiểu để đạt
  tiêu chí của việc đó. Sau mỗi việc, báo file đã sửa/tạo, lệnh chạy, output
  và điều chưa kiểm chứng. Không tự chuyển sang yêu cầu mới ngoài danh sách.

AGENT 3 — KIỂM THỬ TỪNG VIỆC
- Sau MỖI việc của agent 2, đọc diff và đối chiếu đúng yêu cầu/tiêu chí PASS.
- Chạy kiểm tra phù hợp; kiểm tra code có lỗi, có đổi hành vi ngoài phạm vi,
  có train/test leakage hoặc sai đầu vào không. Trả PASS hoặc FAIL với bằng chứng.
- Không sửa code. Nếu FAIL, nêu lỗi tái hiện được để agent 2 sửa rồi kiểm lại.

AGENT 4 — KIỂM THỬ TOÀN HỆ THỐNG
- Chỉ bắt đầu sau khi mọi việc đã được agent 3 xác nhận PASS.
- Kiểm tra luồng FuzzyModel → top-k CLIP/fuzzy → KAN train/test;
  KAN vs MLP; t-SNE; và hai file Cosine. Đối chiếu từng đầu ra với yêu cầu trên.
- Trả PASS/FAIL theo từng yêu cầu, lệnh và output đã kiểm tra. Không coi
  smoke test là bằng chứng đã chạy benchmark đầy đủ.

BÁO CÁO TRẠNG THÁI
Hiển thị bảng: Agent | Việc đang làm | Trạng thái (đang chạy/đang chờ/đã xong)
| Kết quả gần nhất. Khi tôi hỏi, kiểm tra agent đang chạy thực tế rồi cập nhật.
Cuối cùng báo file đã tạo/sửa, cách chạy, kết quả kiểm thử và mục còn thiếu.
```

**Lưu ý:** Prompt này cho phép team thực hiện đúng các việc đã liệt kê. Mọi ý tưởng phát sinh ngoài danh sách phải được báo bạn và chờ bạn đồng ý trước khi thực hiện.
