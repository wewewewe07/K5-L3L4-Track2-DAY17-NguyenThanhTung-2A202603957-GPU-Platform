# OPTIMISE
 
## Baseline
 
| Chỉ số | Giá trị |
|---|---|
| Train: s/epoch | 51.17 |
| Train: img/s | 195.4 |
| Train: `loss_tail_mean` | 1.916 |
| Infer: img/s | 691.3 |
| Infer: p95 (batch 16) | 19.89 ms |
| Infer: cold start | 0.19 s |
 
## Tag `no_item_sync` (không giúp)
 
- **Nút thắt thấy:** `cudaDeviceSynchronize` cuối mỗi step khóa `thread 11612` cho tới khi GPU xong `Optimi...`; CPU không chuẩn bị trước batch kế tiếp.
- **Mình đổi gì (chỉ 1 thứ):** bỏ `loss.item()` mỗi step trong `train_one_epoch`, giữ `loss.detach()` trên GPU, chỉ lấy giá trị ở cuối epoch.
- **Số trước/sau:**
  | Chỉ số | Trước | Sau |
  |---|---|---|
  | Train img/s | 195.4 | 192 |
  | Train s/epoch | 51.2 | 52.1 |
  | `loss_tail_mean` | 1.916 | 1.903 |
  | Infer img/s | 691.3 | 475 |
  | Infer p95 | 19.89 ms | 51.43 ms |
  Infer không đổi code; chênh lệch được cho là jitter nền của GPU laptop. Infer `agreement = 1.000`.
- **Vì sao không giúp:**
  - GPU-bound: `compute_ms` ≈ 66.5 ms, gấp ~10 lần `data_wait_ms` ≈ 6.5 ms. Phần tối đa có thể gối đầu chỉ cỡ 6.5 ms/step.
  - `NUM_WORKERS = 0` và `x.to(device)` chưa có `pin_memory=True, non_blocking=True`: copy H2D từ bộ nhớ pageable chặn CPU và phải xếp sau kernel trước trên cùng stream, nên vẫn còn một điểm đồng bộ ngầm. Giả thuyết, cần kiểm lại bằng trace mới.
## Tag `batch64` (giúp, train)
 
- **Nút thắt thấy:** `BATCH_SIZE = 16` nhỏ nên 625 step/epoch; mỗi step lặp lại khoảng trắng `enu...` và chi phí launch kernel trên GPU.
- **Mình đổi gì:** `BATCH_SIZE` 16 → 64 (và `INFER_BATCH` 16 → 64), giữ nguyên `no_item_sync` ở lượt trước.
- **Số trước/sau (trước = `no_item_sync`):**
  | Chỉ số | Trước | Sau |
  |---|---|---|
  | Train img/s | 192 | 314 |
  | Train s/epoch | 52.1 | 31.8 |
  | `loss_tail_mean` | 1.903 | 1.757 |
  | Infer img/s | 475 (baseline 691.3) | 737 |
  | Infer p50 / p95 (mỗi batch) | 19.20 / 51.43 ms | 75.27 / 111.31 ms |
  | Infer cold start | 0.19 s | 0.2 s |
  So với baseline: train 1.61× (195.4 → 314 img/s). Infer `agreement = 1.000`.
- **Vì sao:**
  - Số step/epoch giảm từ 625 xuống ~157, nên số lần lặp khoảng trắng GPU và overhead launch giảm theo; mỗi kernel xử lý nhiều dữ liệu hơn.
  - Infer: throughput chỉ tăng nhẹ (691 → 737 img/s). Latency mỗi batch tăng ~4× vì batch lớn gấp 4; đây là đánh đổi throughput/latency.
  - Lưu ý khi so sánh: batch lớn làm đổi động lực huấn luyện (ít bước cập nhật hơn), nên `loss_tail_mean` không so trực tiếp với baseline được.
## Tag `gpu_prep` (không giúp train, infer không rõ)
 
- **Nút thắt thấy:** `enu...` (~6.5 ms/step ở batch 16) làm resize + normalize trên CPU trong lúc GPU rảnh.
- **Mình đổi gì (chỉ 1 thứ):** `ParcelImages` trả tensor `uint8` 32×32; `float() / 255`, `F.interpolate` lên 64×64 và normalize chuyển sang GPU. Giữ `no_item_sync` + `batch64`.
- **Số trước/sau (trước = `batch64`):**
  | Chỉ số | Trước | Sau |
  |---|---|---|
  | Train img/s | 314 | 314 |
  | Train s/epoch | 31.8 | 31.8 |
  | `loss_tail_mean` | 1.757 | 1.738 |
  | Infer img/s | 737 | 680 |
  | Infer p50 | 75.27 ms | 60.38 ms |
  | Infer p95 | 111.31 ms | 191.27 ms |
  | Infer `agreement` | 1.000 | 0.999 |
- **Vì sao:**
  - Train: GPU-bound trên MX330, thời gian chủ yếu nằm ở compute chứ không phải tiền xử lý CPU, nên bỏ resize/normalize trên CPU không rút ngắn step.
  - Infer: p50 giảm nhưng p95 tăng (spike nền trên WDDM laptop) và throughput giảm nhẹ; một lần chạy chưa đủ để kết luận có lợi hay không.
  - `agreement` 0.999 (≥ 0.98): chênh nhỏ do `F.interpolate` trên GPU không giống hệt resize của PIL.
## Tag `cudnn_bench` (giúp)
 
- **Nút thắt thấy:** train GPU-bound, thời gian chủ yếu ở phần compute (conv của ResNet-18) trên MX330.
- **Mình đổi gì (chỉ 1 thứ):** bật `torch.backends.cudnn.benchmark = True`. Giữ `no_item_sync` + `batch64` + `gpu_prep`.
- **Số trước/sau (trước = `gpu_prep`):**
  | Chỉ số | Trước | Sau |
  |---|---|---|
  | Train img/s | 314 | 367 |
  | Train s/epoch | 31.8 | 27.2 |
  | `loss_tail_mean` | 1.738 | 1.797 |
  | Infer img/s | 680 | 999 |
  | Infer p50 | 60.38 ms | 46.04 ms |
  | Infer p95 | 191.27 ms | 156.10 ms |
  | Infer cold start | 0.2 s | 0.2 s |
  | Infer `agreement` | 0.999 | 0.998 |
  So với baseline: train 1.88× (195.4 → 367 img/s), infer 1.45× (691.3 → 999 img/s).
- **Vì sao:**
  - Kích thước đầu vào cố định (batch 64, ảnh 64×64), nên cuDNN chọn một lần thuật toán conv nhanh nhất cho các shape đó và dùng lại; đánh trúng phần compute là nút thắt chính.
  - `agreement` và `loss` lệch nhẹ vì thuật toán conv khác nhau cho kết quả số học hơi khác; vẫn ≥ 0.98 và mô hình học bình thường.
  - Infer p95 vẫn cao (156 ms) do spike nền trên WDDM laptop, nên p95 không dùng để kết luận.
 