# Ghi chú Thiết kế Đổi mới Kiến trúc & Đối sánh Bài báo Gốc — Đề tài DT049 (Cuối kỳ)

## 1. Đối chiếu Bài báo gốc & Kiến trúc Đổi mới (`BiMamba-iTransKAN`)
- **Bài báo gốc**: Karel Kuchar, Radek Fujdiak (2025), *"Analyzing anomalies in industrial networks: A data-driven approach to enhance security in manufacturing processes"*, *Computers & Security*, Vol. 153, 104395 (`DOI: 10.1016/j.cose.2025.104395`).
- **Bộ dữ liệu thực nghiệm**: **HAI Security Dataset (`hai-21.03`)** (`1.323.608 dòng`, `79 cảm biến` thuộc 4 phân hệ `P1..P4` → `57 cảm biến động`, `50 cuộc tấn công`).

### Bảng ánh xạ 5 khối cải tiến 1-đối-1 từ Hạn chế của Bài báo gốc:
1. **Standard Normalization tĩnh → `Stabilized RevIN`**: Loại bỏ trôi phân phối khi chuyển mức đặt (*setpoint transitions*) hợp lệ, giảm báo động giả `FPR/hour`.
2. **Đầu vào rời rạc 1 giây $x_t$ → Nhánh Thời gian `Bi-Mamba` (Selective SSM, 2024–2025)**: Thay thế cả đầu vào tĩnh lẫn `LSTM/GRU` cũ bằng cơ chế quét trạng thái chọn lọc 2 chiều độ phức tạp tuyến tính $O(L)$, phát hiện tấn công biến thiên chậm (*slow-drift*).
3. **Gộp phẳng 57 cảm biến → Nhánh Không gian `iTransformer` (ICLR 2024 Spotlight) có Self-Masking**: Đảo chiều Attention biến 57 cảm biến thành 57 token độc lập, học ma trận tương quan vật lý $57 \times 57$ giữa `P1 ↔ P2 ↔ P3 ↔ P4` mà không cho cảm biến bị giả mạo tự sao chép chính mình.
4. **Lớp `MLP (ReLU/Tanh)` cố định & nút cổ chai 10 nơ-ron → Tầng `Fourier-KAN` (2024–2025) + `Gated Spatio-Temporal Fusion`**: Học hàm điều hòa cos/sin mượt trực tiếp trên cạnh mạng để xấp xỉ quy luật phi tuyến vật lý của nhà máy.
5. **MSE trung bình đều 57 cảm biến + Ngưỡng tĩnh `99,5%` → `Studentized Top-K` + Ngưỡng động `EVT/POT` & `Hysteresis`**: Triệt tiêu hoàn toàn lỗi pha loãng sai số (`error dilution`) trên phân hệ nhỏ `P3` (`A24, A25`), bắt nhạy xung ngắn (`A08`) và trả về **Top-3 cảm biến gốc (*Root-Cause Attribution / XAI*)**.
