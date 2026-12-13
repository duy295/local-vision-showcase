# Cách dùng team 4 agent cho FCET FSCIL

Bạn chỉ cần mở **Codex tại thư mục repo này** và dán prompt ở dưới. Codex sẽ dùng 1 agent chính và gọi 3 subagent khi đến đúng bước. Không cần tạo file cấu hình agent.

## Bốn vai trò

1. **Agent 1 — điều phối:** lấy yêu cầu bạn gửi làm đầu vào; tự phân tích, tạo danh sách việc, thứ tự thực hiện và tiêu chí đạt cho từng mục.
2. **Agent 2 — code:** thực hiện từng mục trên code hiện có, giữ thay đổi gọn và báo file đã sửa.
3. **Agent 3 — kiểm thử từng mục:** sau mỗi mục agent 2 làm xong, kiểm tra code và chạy thử. Nếu sai, gửi lại agent 2 sửa rồi kiểm tra lại.
4. **Agent 4 — kiểm thử toàn hệ thống:** sau khi mọi mục đã đạt, chạy thử cả pipeline và đối chiếu với yêu cầu ban đầu.

Luồng làm việc: **Agent 1 → Agent 2 → Agent 3 → (sửa nếu cần) → Agent 4 → Agent 1 báo kết quả**.

## Cách bắt đầu

1. Mở repo `C:/Users/FPT SHOP/CODING PROBLEM/LLM via FSCIL` trong Codex.
2. Tạo một chat tại repo đó.
3. Sao chép prompt sau, **thay dòng `[DÁN YÊU CẦU CỤ THỂ CỦA BẠN Ở ĐÂY]` bằng yêu cầu bạn muốn làm**, rồi gửi cho Codex:

```text
Hãy dùng team 4 agent để thực hiện yêu cầu sau của tôi:
[DÁN YÊU CẦU CỤ THỂ CỦA BẠN Ở ĐÂY]

Agent 1 (chat chính): lấy yêu cầu tôi vừa gửi làm nguồn xác định công việc.
Tự tìm và đọc code, tài liệu hoặc file liên quan khi cần. Phân tích mục tiêu,
tạo danh sách việc cụ thể, xác định việc nào phụ thuộc việc nào và tiêu chí
PASS có thể kiểm chứng cho từng việc. Sau đó điều phối các agent thực hiện.
Khi tôi bổ sung hoặc sửa yêu cầu, cập nhật danh sách việc theo yêu cầu mới.

Agent 2 (subagent code): thực hiện từng việc agent 1 giao trên code hiện có.
Giữ thay đổi gọn, báo file đã sửa, kết quả tạo ra và lệnh kiểm tra.

Agent 3 (subagent kiểm thử mục): sau MỖI mục agent 2 hoàn thành,
đọc diff, đối chiếu tiêu chí PASS và chạy kiểm tra phù hợp.
Nếu FAIL, nêu lỗi cụ thể để agent 2 sửa; kiểm tra lại trước khi sang mục khác.

Agent 4 (subagent kiểm thử hệ thống): chỉ bắt đầu khi tất cả mục đã PASS.
Kiểm tra toàn bộ phần liên quan và đối chiếu với yêu cầu tôi đã gửi.

Không tự thêm hạng mục ngoài yêu cầu. Dùng các ràng buộc tôi ghi trong
yêu cầu cụ thể. Dùng tài liệu liên quan làm đầu vào khi tôi yêu cầu dựa vào nó;
ưu tiên lời tôi chốt sau cùng nếu tài liệu có nội dung khác.
Nếu có thí nghiệm dùng GPU, mỗi lần chỉ chạy một việc GPU.
Không gọi kiểm tra nhỏ là kết quả kiểm thử toàn bộ.

Hãy thực thi theo vòng agent 2 → agent 3 cho từng mục; sau đó agent 4
kiểm thử toàn hệ thống. Đợi đủ kết quả rồi báo mục đã đạt, mục còn lỗi,
file đã sửa, lệnh đã chạy và đường dẫn kết quả.

Ngay khi bắt đầu và mỗi khi chuyển bước, hãy hiển thị bảng trạng thái:
Agent | Vai trò | Đang làm gì | Trạng thái (đang chạy/đang chờ/đã xong).
Khi tôi hỏi "agent nào đang chạy?", hãy kiểm tra các subagent thực tế
và trả lời bảng trạng thái mới nhất; không đoán từ kế hoạch.
```

4. Để xem ngay, hỏi trong chat: **“Agent nào đang chạy? Hiển thị bảng trạng thái 4 agent.”** Codex sẽ báo trạng thái tại thời điểm hỏi. Trong Codex CLI, gõ `/subagents` để xem các thread; trong ứng dụng Codex, mở hoạt động subagent trong chat chính.
5. Khi agent chính báo hoàn tất, xem danh sách mục **PASS/FAIL** và đường dẫn kết quả. Mục chưa có số liệu chạy đầy đủ phải được ghi là **chưa hoàn tất**.

Team làm việc theo yêu cầu trong prompt; file Markdown này chỉ là hướng dẫn, tự nó không chạy agent. Cách gọi subagent bằng prompt được mô tả trong [tài liệu Codex](https://learn.chatgpt.com/docs/agent-configuration/subagents.md).
