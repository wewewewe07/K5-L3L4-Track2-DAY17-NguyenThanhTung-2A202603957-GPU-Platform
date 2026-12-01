# Báo cáo phân tích thực nghiệm & Autoscaling (`submission/s2/FINDINGS.md`)

**Môi trường thực thi (`fingerprint`):** Python `3.13.7`, Windows 11 (`AMD64`), `cpu_count: 8`, `node_hash: e685ea2e3168`, GPU `NVIDIA GeForce MX330` (driver `582.67`, VRAM `2048 MiB`, `torch 2.14.1+cu126`).

---

## 1. Bảng dự đoán (`predictions.yaml`) vs số đo (`matrix.json`, `n = 8`)

Dưới đây là đối chiếu thời gian thực thi (giây) và speedup đo được (`t_sequential / t_mode`) ở `n = 8` trên `matrix.json`:

| Workload / Mode | Thời gian Sequential (s) | Thời gian Mode @ `n = 8` (s) | Speedup Đo (`matrix.json`) | Speedup Dự đoán (`predictions.yaml`) | Nhận xét độ lệch |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `w1/sequential` | `2.0314` | `2.0314` | `1.00×` | `1.00×` | Baseline tuần tự |
| `w1/threads` | `2.0314` | `2.0122` | `1.01×` | `~1.0×` | Bị GIL chặn, không tăng tốc |
| `w1/processes` | `2.0314` | `1.0623` | `1.91×` | `5.0×` | **Lệch lớn:** overhead spawn 8 process + pickle trên Windows chiếm tỷ trọng lớn so với task ~2.03s |
| `w1/async` | `2.0314` | `2.0655` | `0.98×` | `~1.0×` | Không có I/O bất đồng bộ, thêm coroutine overhead nhẹ |
| `w2/sequential` | `1.5207` | `1.5207` | `1.00×` | `1.00×` | Baseline tuần tự |
| `w2/threads` | `1.5207` | `0.3153` | `4.82×` | `4.5×` | Khớp sát kỳ vọng (`hashlib.sha256` băm 160 MB trong RAM bằng code C và nhả GIL) |
| `w2/processes` | `1.5207` | `0.7168` | `2.12×` | `5.0×` | **Lệch lớn:** overhead spawn 8 process + pickle dữ liệu trên Windows lấn át lợi ích đa tiến trình trên tác vụ ~1.52s |
| `w2/async` | `1.5207` | `1.5353` | `0.99×` | `~1.0×` | Tác vụ compute/C-bound chạy đồng bộ trong event loop, không có lợi thế async |
| `w3/sequential` | `7.2141` | `7.2141` | `1.00×` | `1.00×` | Baseline tuần tự (~7.21s) |
| `w3/threads` | `7.2141` | `0.9219` | `7.82×` | `7.5×` | Khớp tốt kỳ vọng, tận dụng hiệu quả concurrency |
| `w3/processes` | `7.2141` | `1.3358` | `5.40×` | `6.5×` | Thấp hơn dự đoán do chi phí khởi tạo process và truyền dữ liệu IPC trên Windows |
| `w3/async` | `7.2141` | `0.9187` | `7.85×` | `7.8×` | Khớp rất sát kỳ vọng, đạt hiệu năng tương đương `w3/threads` |

### Giải thích các ô đoán lệch đáng chú ý

1. **`w1/processes` (dự đoán `5.0×`, đo `1.91×`) và `w2/processes` (dự đoán `5.0×`, đo `2.12×`):**
   - Trên Windows (`spawn` start method), tạo 8 tiến trình Python mới đồng nghĩa với việc khởi động lại interpreter, nạp lại các module phụ thuộc và tuần tự hóa/giải tuần tự hóa (`pickle`) dữ liệu qua IPC.
   - Khi tổng thời gian chạy tuần tự chỉ khoảng `1.52s` (`w2`) đến `2.03s` (`w1`), chi phí cố định này chiếm phần lớn thời gian thực thi, kéo speedup thực tế xuống quanh mức `1.9×–2.1×` thay vì `5.0×`.
   - Đặc biệt với `w2`, `hashlib.sha256` thực hiện băm 160 MB dữ liệu trong RAM bằng thư viện C và nhả GIL, chứ không phải tác vụ I/O blocking (chờ mạng hay đĩa). Vì vậy `w2/threads` đạt `4.82×` nhờ C extension nhả GIL với chi phí thấp, trong khi `w2/processes` bị kìm hãm bởi chi phí `spawn` + `pickle` trên Windows.
2. **`w3/processes` (dự đoán `6.5×`, đo `5.40×`):**
   - Dù tổng thời gian nền lớn hơn (`7.2141s`), chi phí khởi tạo tiến trình, điều phối và giao tiếp liên tiến trình trên Windows vẫn làm giảm hiệu suất so với `w3/threads` (`7.82×`) và `w3/async` (`7.85×`).

*(Ghi chú tính toàn vẹn batch `n = 4` với `6,000` items: `processed_once = 6000`, `duplicates = 0`, `missing = 0`, `wall_s = 1.9196s`, `imbalance = 1.0233`, phân bổ `per_worker`: `[1535, 1474, 1464, 1527]` với thời gian từng worker `1.2560s`, `1.1355s`, `1.1732s`, `1.1349s`.)*

---

## 2. Định luật Amdahl từ `scale_w1_processes.json`

### Số liệu thực nghiệm (`w = w1`, `mode = processes`)

| Số worker (`n`) | Thời gian đo `T(n)` (s) | Speedup đo `S_meas(n) = T(1) / T(n)` |
| :---: | :---: | :---: |
| `1` | `2.4360` (`2.4360344`) | `1.00×` (`1.0000`) |
| `2` | `2.3478` (`2.3477744`) | `1.04×` (`1.0376`) |
| `4` | `1.3216` (`1.3216136`) | `1.84×` (`1.8432`) |
| `8` | `1.1586` (`1.1585550`) | `2.10×` (`2.1027`) |

### Fit mô hình Amdahl: $S(n) = \frac{1}{s + \frac{1 - s}{n}}$

Với phần tuần tự/không song song hóa được là $s$, tốc độ tăng tốc lý thuyết theo định luật Amdahl là:

$$S(n) = \frac{1}{s + \frac{1 - s}{n}}$$

Xét tại điểm $n = 8$ với $S_{\text{meas}}(8) \approx 2.1027$:

$$2.1027 = \frac{1}{s + \frac{1 - s}{8}} \implies s + \frac{1 - s}{8} \approx 0.4756 \implies \frac{7s + 1}{8} \approx 0.4756 \implies 7s \approx 2.8047 \implies s \approx 0.4007 \approx 0.40$$

Thay $s = 0.40$ vào công thức $S(n) = \frac{1}{0.40 + \frac{0.60}{n}}$ cho các mốc đo:
- $n = 1$: $S(1) = 1.00\times$ (khớp `1.00×`)
- $n = 2$: $S(2) = \frac{1}{0.40 + 0.30} = 1.43\times$ (thực đo `1.04×`, thấp hơn do chi phí khởi tạo ban đầu khi mở rộng từ 1 lên 2 process)
- $n = 4$: $S(4) = \frac{1}{0.40 + 0.15} = 1.82\times$ (thực đo `1.84×`, khớp rất sát)
- $n = 8$: $S(8) = \frac{1}{0.40 + 0.075} = 2.11\times$ (thực đo `2.10×`, khớp sát với `s ≈ 0.40`)

### Ý nghĩa phần không song song hóa được ($s \approx 0.40$, ~40%)

Tỷ trọng $s \approx 40\%$ phản ánh phần thời gian không thể chia đều tuyến tính theo số worker trong mô hình đa tiến trình trên Windows, chủ yếu gồm:
- **Khởi động tiến trình (`spawn`):** tạo tiến trình con mới và khởi tạo runtime Python trên Windows.
- **Nạp module (`import`):** import các thư viện/module cần thiết trong từng tiến trình worker.
- **Tuần tự hóa và truyền dữ liệu (`pickle` / IPC):** đóng gói, gửi và nhận dữ liệu giữa tiến trình chính và các worker, khiến giới hạn speedup tiệm cận $\frac{1}{s} \approx 2.50\times$ ngay cả khi tăng số lượng worker lớn hơn.

---

## 3. So sánh `policy_cpu` vs `policy_queue` (`seed = 1060`, `cold_s = 0.2043`)

### Bảng tổng hợp chỉ số (`seed = 1060`, `served = 1652`)

| Chỉ số | `policy_cpu` | `policy_queue` | Chênh lệch (`queue` vs `cpu`) |
| :--- | :---: | :---: | :---: |
| `p95_wait_s` | `125` | `5` | Giảm `120s` (`-96.0%`) |
| `slo_violation_rate` | `0.9389` (`93.89%`) | `0.2718` (`27.18%`) | Giảm `66.71` điểm phần trăm |
| `worker_seconds` | `208.0` | `320.0` | Tăng `+112.0` worker-seconds (`+53.85%`) |
| `late_task_seconds` | `100331.0` | `866.0` | Giảm `99465.0` late-task-seconds (`-99.14%`) |
| `cost` | `20274.2` | `493.2` | Giảm `19781.0` (`-97.57%`) |
| `scale_changes` | `0` | `6` | Tăng `6` lần thay đổi quy mô |
| `served` | `1652` | `1652` | Bằng nhau |

### Vì sao `policy_cpu` không phản ứng với hàng đợi I/O-bound?

1. **Tín hiệu điều khiển bị trần thấp (`cpu = 0.15`):**
   - Trong toàn bộ chuỗi `timeline` của `policy_cpu` (từ `t = 0` đến `t = 207`), giá trị `cpu` cao nhất chỉ đạt `0.15` (từ `t = 3` trở đi, khi `arrivals` tăng mạnh và `waiting` phình lên đỉnh `1045` tại `t = 69`), trong khi `ready` luôn giữ ở mức `1` và `scale_changes = 0`.
   - Với các tác vụ mang tính I/O-bound (hoặc chờ đợi tài nguyên ngoài CPU), worker dành phần lớn thời gian chờ I/O thay vì đốt CPU. Vì vậy mức sử dụng CPU đo được vẫn thấp (`<= 0.15`), không kích hoạt ngưỡng scale-up của `policy_cpu`.
2. **Tắc nghẽn hàng đợi kéo dài và chi phí vi phạm SLO bùng nổ:**
   - Do không scale-up (`scale_changes = 0`, `ready = 1`), hàng đợi `waiting` tích tụ liên tục từ `t = 3` (`waiting = 2`) lên đỉnh `1045` tại `t = 69` và chỉ xả hết về `0` ở `t = 207`.
   - Hệ quả là `p95_wait_s` lên tới `125s`, `slo_violation_rate` chạm `93.89%` (`0.93886`), `late_task_seconds` lên tới `100331.0s`, đẩy tổng `cost` lên `20274.2` dù `worker_seconds` chỉ là `208.0`.
3. **Hiệu quả của `policy_queue`:**
   - `policy_queue` theo dõi trực tiếp áp lực hàng đợi (`waiting`), thực hiện `6` lần đổi quy mô (`scale_changes = 6`), nâng `ready` từ `1` lên `2` (tại `t = 11`), `3` (`t = 31`), `4` (`t = 36`) và `6` (`t = 41`), giúp giải phóng hàng đợi `waiting` sớm (về `0` tại `t = 48` trong đợt cao điểm đầu).
   - Dù `worker_seconds` tăng lên `320.0` (+53.85%), việc cắt giảm triệt để độ trễ chờ và trễ hạn (`p95_wait_s` giảm từ `125s` xuống `5s`, `late_task_seconds` giảm từ `100331.0s` xuống `866.0s`, `slo_violation_rate` giảm từ `93.89%` xuống `27.18%`) giúp tổng `cost` giảm mạnh từ `20274.2` xuống `493.2`.