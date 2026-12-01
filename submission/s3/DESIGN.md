# Báo cáo Kết quả Thực nghiệm (FINDINGS)

**Môi trường thực nghiệm:**
* **OS / CPU:** Windows 11 (AMD64), 8 logical cores
* **Python:** 3.13.7
* **GPU:** NVIDIA GeForce MX330 (2048 MiB, CUDA 12.6)

---

## 1. Bảng dự đoán (`predictions.yaml`) vs Số đo thực tế (`matrix.json`)

Bảng dưới đây đối chiếu hệ số tăng tốc (Speedup $S = T_{\text{sequential}} / T_{\text{mode}}$) đo được với $n = 8$ workers trên ba loại workload (`w1`: CPU-bound, `w2`: I/O-bound giả lập/blocking, `w3`: Async/I/O-bound) so với dự đoán ban đầu:

| Workload | Mode | Thời gian đo ($s$) | Speedup đo được | Dự đoán (`predictions.yaml`) | Đánh giá / Độ lệch |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **w1** (CPU-bound) | `sequential` | 2.031s | 1.00× | 1.0× | Khớp (Baseline) |
| **w1** (CPU-bound) | `threads` | 2.012s | 1.01× | 1.0× | Khớp (Bị khóa bởi GIL) |
| **w1** (CPU-bound) | `processes` | 1.062s | **1.91×** | **5.0×** | **Lệch lớn** (Thấp hơn dự đoán 2.6×) |
| **w1** (CPU-bound) | `async` | 2.065s | 0.98× | 1.0× | Khớp (Event loop chạy đơn luồng) |
| **w2** (I/O blocking) | `sequential` | 1.521s | 1.00× | 1.0× | Khớp (Baseline) |
| **w2** (I/O blocking) | `threads` | 0.315s | **4.82×** | ~5.0× – 8.0× | Khớp (Nhả GIL khi chờ I/O) |
| **w2** (I/O blocking) | `processes` | 0.717s | **2.12×** | **5.0×** | **Lệch lớn** (Thấp hơn dự đoán 2.3×) |
| **w2** (I/O blocking) | `async` | 1.535s | 0.99× | 1.0× | Khớp (Hàm blocking chặn event loop) |
| **w3** (I/O async) | `sequential` | 7.214s | 1.00× | 1.0× | Khớp (Baseline) |
| **w3** (I/O async) | `threads` | 0.922s | 7.83× | ~8.0× | Khớp (Tận dụng tốt 8 luồng chờ I/O) |
| **w3** (I/O async) | `processes` | 1.336s | **5.40×** | ~5.0× – 8.0× | Gần khớp (Task đủ dài để bù overhead) |
| **w3** (I/O async) | `async` | 0.919s | 7.85× | ~8.0× | Khớp (Concurrency nhẹ, không overhead OS) |

### Giải thích các ô đoán lệch đáng chú ý
1. **`w1/processes` (Dự đoán `5.0×` vs Thực tế `1.91×`) và `w2/processes` (Dự đoán `5.0×` vs Thực tế `2.12×`):**
   * **Cơ chế `spawn` trên Windows 11:** Khác với Linux dùng `fork()` sao chép không gian địa chỉ nhanh qua cơ chế *Copy-on-Write*, Windows bắt buộc dùng cơ chế `spawn` để khởi tạo 8 tiến trình Python hoàn toàn mới từ đầu. Mỗi tiến trình con phải nạp lại trình thông dịch Python 3.13 và import lại toàn bộ các module/thư viện phụ thuộc.
   * **Chi phí tuần tự hóa (IPC / Pickling):** Dữ liệu đầu vào và kết quả đầu ra giữa tiến trình cha và 8 tiến trình con phải đi qua bước đóng gói (`pickle`), truyền qua đường ống (Pipe/Queue) của hệ điều hành và giải nén (`unpickle`).
   * **Tỷ trọng thời gian quá ngắn:** Thời gian thực thi tuần tự của `w1` (~2.03s) và `w2` (~1.52s) quá ngắn. Chi phí cố định để spawn 8 processes và truyền dữ liệu mất khoảng ~0.6s – 0.8s, chiếm hơn một nửa tổng thời gian chạy, kéo speedup giảm mạnh từ mức lý thuyết `5.0×` xuống còn `1.91×` và `2.12×`. (Ngược lại, ở `w3` với thời gian gốc `7.21s`, chi phí spawn được khấu hao tốt hơn nên speedup đạt `5.40×`).

---

## 2. Phân tích định luật Amdahl từ `scale_w1_processes.json`

### Bảng số đo thực nghiệm và đối chiếu mô hình Amdahl

Theo định luật Amdahl, hệ số tăng tốc với $n$ workers và tỷ lệ phần tuần tự không thể song song hóa $s \in [0, 1]$ được mô hình hóa bởi công thức:
$$S(n) = \frac{1}{s + \frac{1 - s}{n}}$$

Từ kết quả đo thực tế trên `w1/processes`:
* $n = 1$: $T(1) = 2.436\text{s} \implies S_{\text{đo}}(1) = 1.00\times$
* $n = 2$: $T(2) = 2.348\text{s} \implies S_{\text{đo}}(2) = 1.04\times$
* $n = 4$: $T(4) = 1.322\text{s} \implies S_{\text{đo}}(4) = 1.84\times$
* $n = 8$: $T(8) = 1.159\text{s} \implies S_{\text{đo}}(8) = 2.10\times$

Khi fit tham số tại $n = 8$:
$$2.10 = \frac{1}{s + \frac{1 - s}{8}} \iff s + \frac{1 - s}{8} \approx 0.476 \iff \frac{7}{8}s \approx 0.351 \implies s \approx 0.401 \text{ (khoảng } 40\% \text{)}$$

Bảng đối chiếu giá trị thực tế và đường cong lý thuyết Amdahl với $s = 0.40$:

| Số workers ($n$) | Thời gian thực tế ($s$) | Speedup đo được $S_{\text{đo}}(n)$ | Speedup Amdahl ($s = 0.40$) | Chênh lệch / Ghi chú |
| :---: | :---: | :---: | :---: | :--- |
| **1** | 2.436s | 1.00× | 1.00× | Điểm chuẩn |
| **2** | 2.348s | 1.04× | 1.43× | Overhead khởi tạo process vượt quá lợi ích chia đôi tải |
| **4** | 1.322s | 1.84× | 1.82× | Khớp sát với đường cong $s = 0.40$ |
| **8** | 1.159s | 2.10× | 2.11× | Khớp sát với đường cong $s = 0.40$ |

### Giải thích bản chất phần không song song hóa ($s \approx 40\%$)
Phần chi phí cố định chiếm ~40% tổng thời gian (tương đương $\sim 0.97\text{s}$ trong tổng $2.44\text{s}$) không thể rút ngắn khi tăng số lượng process bao gồm:
1. **Khởi động tiến trình (`spawn` overhead):** Hệ điều hành Windows cấp phát PCB, không gian bộ nhớ ảo và khởi chạy interpreter Python cho các worker.
2. **Nạp module (`import` overhead):** Mỗi process con tự import lại các thư viện (đặc biệt nếu môi trường có nạp các thư viện nặng hoặc khởi tạo runtime).
3. **Tuần tự hóa và đồng bộ IPC:** Quá trình `pickle` tham số gửi xuống worker, đồng bộ khóa trên hàng đợi tác vụ, thu thập kết quả trả về tiến trình chính và dọn dẹp (`join`/`terminate`) pool khi kết thúc.
4. **Giới hạn trần tăng tốc:** Với $s = 0.40$, ngay cả khi tăng số nhân CPU lên vô hạn ($n \to \infty$), speedup tối đa của bài toán này cũng bị chặn trên ở mức $S_{\max} = \frac{1}{0.40} = 2.50\times$.

---

## 3. So sánh `policy_cpu` vs `policy_queue`

### Bảng tổng hợp các chỉ số hiệu năng (Seed `1060`, tổng `1652` requests)

| Chỉ số (Metric) | `policy_cpu` | `policy_queue` | Mức cải thiện (`policy_queue` vs `policy_cpu`) |
| :--- | :---: | :---: | :--- |
| **`p95_wait_s`** | `125.0s` | `5.0s` | **Giảm 96.0%** (nhanh hơn 25×) |
| **`slo_violation_rate`** | `0.9389` (93.89%) | `0.2718` (27.18%) | **Giảm 66.71 điểm phần trăm** (giảm 3.45×) |
| **`late_task_seconds`** | `100,331.0s` | `866.0s` | **Giảm 99.14%** (giảm 115.8×) |
| **`worker_seconds`** | `208.0s` | `320.0s` | Tăng 53.8% (bổ sung tài nguyên khi cao điểm) |
| **`cost`** | `20,274.2` | `493.2` | **Giảm 97.57%** (tiết kiệm 41.1× chi phí tổng) |
| **`scale_changes`** | `0` | `6` | Tự động co giãn linh hoạt theo lưu lượng |

### Phân tích cơ chế và lý do `policy_cpu` thất bại trước hàng đợi I/O-bound

1. **Sự mù mờ của chỉ số CPU đối với tác vụ I/O-bound:**
   * Quan sát `timeline` của `policy_cpu`: xuyên suốt toàn bộ 208 giây chạy mô phỏng, mức sử dụng CPU (`cpu`) **chưa bao giờ vượt quá `0.15` (15%)**, kể cả ở thời điểm đỉnh tải $t = 38\text{s}$ khi có tới `57` request ập đến cùng lúc và `482` request đang nằm chờ trong hàng đợi (đỉnh điểm ở $t = 69\text{s}$ lên tới **`1,045` request tồn đọng**).
   * Nguyên nhân là vì các tác vụ thuộc nhóm **I/O-bound**: worker dành phần lớn thời gian ở trạng thái *blocked/waiting* (chờ phản hồi mạng, ổ đĩa hoặc dịch vụ ngoài) thay vì chiếm dụng chu kỳ tính toán của CPU. Do đó, dù worker đã bão hòa số lượng kết nối/tác vụ đồng thời có thể xử lý, mức tải CPU báo về vẫn rất thấp (`15%`).

2. **Tê liệt cơ chế tự động mở rộng (Autoscaling):**
   * Vì `policy_cpu` dựa vào ngưỡng sử dụng CPU (ví dụ ngưỡng scale-out thường đặt ở 60%–70%) để ra quyết định thêm worker, nên `cpu = 0.15` khiến hệ thống lầm tưởng rằng máy chủ đang rảnh rỗi.
   * Kết quả là `scale_changes = 0`: hệ thống giữ nguyên duy nhất `ready = 1` worker từ đầu đến cuối. Hàng đợi phình to không kiểm soát, đẩy `p95_wait_s` lên tới `125s`, khiến `93.89%` request vi phạm cam kết chất lượng (`slo_violation_rate`), tích lũy `100,331.0s` trễ hạn và kéo theo chi phí phạt SLO khổng lồ (`cost = 20,274.2`).

3. **Hiệu quả của `policy_queue` (Scale theo độ dài hàng đợi):**
   * Ngược lại, `policy_queue` giám sát trực tiếp độ sâu hàng đợi (`waiting`). Ngay tại $t = 10\text{s}$ khi `waiting` chạm mức `20`, chính sách này lập tức kích hoạt scale-up (`starting = 1`), và tiếp tục mở rộng lên `3`, `4`, rồi tối đa `6` workers (`ready = 6` tại $t = 41\text{s}$) để giải phóng toàn bộ hàng đợi về `0` chỉ sau vài giây (tại $t = 48\text{s}$).
   * Khi lưu lượng giảm sau $t = 70\text{s}$, `policy_queue` chủ động scale-down về `3` workers ($t = 75\text{s}$) và `1` worker ($t = 80\text{s}$) để tránh lãng phí tài nguyên. Nhờ vậy, dù `worker_seconds` tăng nhẹ từ `208.0s` lên `320.0s`, tổng chi phí `cost` giảm tới **97.57%** (từ `20,274.2` xuống `493.2`) nhờ triệt tiêu gần như hoàn toàn thời gian trễ (`late_task_seconds` giảm từ `100,331.0s` xuống `866.0s`).