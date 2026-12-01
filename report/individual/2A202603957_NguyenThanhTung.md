# Báo cáo cá nhân · Lab 17
## 1. Thông tin học viên

- **Họ và tên:** Nguyễn Thanh Tùng
- **MSSV:** 2A202603957
- **Lớp:** L3B
- **Email:** thtung13102004@gmail.com
- **Link repo bài nộp:** https://github.com/wewewewe07/K5-L3L4-Track2-DAY17-NguyenThanhTung-2A202603957-GPU-Platform
- **Ngày học Day17 theo lịch lớp:** 1/12/2026
- **Môi trường S1 và laptop S2:** Windows 11 (`AMD64`), CPU 8 core (`node_hash: e685ea2e3168`), Python `3.13.7`, GPU `NVIDIA GeForce MX330` (VRAM `2048 MiB`, compute capability `6.1` / `sm_61`, driver `582.67`), PyTorch `2.14.1+cu126`, CUDA runtime `12.6`, cuDNN `9.10.02` (`91002`), `spawn_ok: true`, `suggested_n_workers: 8`.
- **Nguồn S1:** Sử dụng **số đo GPU thật** trực tiếp từ máy cá nhân (`NVIDIA GeForce MX330`, `valid: true`, xuất từ `bench_cudnn_bench.json` sang `results/s1.json`), không dùng fixture dự phòng vì máy có sẵn GPU rời hỗ trợ CUDA `12.6` và chạy hoàn chỉnh cả huấn luyện lẫn suy luận.

---

## 2. Tóm tắt cách làm

Quá trình thực hiện Lab 17 đi theo 3 chặng từ phần cứng đơn máy lên quy mô cụm phân tán:

1. **Chặng S1 (Profile & Tối ưu GPU):** Kiểm tra ngăn xếp phần cứng–driver–CUDA–cuDNN–PyTorch (`env.json`), đo baseline trên `MX330` (`195.42` img/s train, `691.30` img/s infer). Từ trace profiler (`profile_baseline_summary.json`: `compute_ms = 66.46 ms` vs `data_wait_ms = 6.51 ms`), xác định tác vụ bị **GPU-bound**, lần lượt thử 4 thay đổi độc lập (`no_item_sync`, `batch64`, `gpu_prep`, `cudnn_bench`), giữ lại cấu hình tốt nhất đạt `367.23` img/s train (`1.88×` baseline) và `998.79` img/s infer (`1.45×` baseline) để export sang `results/s1.json`.
2. **Chặng S2 (Song song hóa & Autoscaling):** Kiểm tra độ tương thích worker cục bộ (`local.json`, chọn `n_workers = 8`), khóa dự đoán hiệu năng vào `predictions.yaml` trước khi chạy `matrix.json`. Đo mở rộng tiến trình trên `w1` (`scale_w1_processes.json`) để khớp định luật Amdahl ($s \approx 0.40$), kiểm chứng chia shard toàn vẹn `6,000` phần tử trên 4 worker (`shard.json`, `duplicates = 0`, `missing = 0`), và so sánh hai chính sách autoscale (`policy_cpu` vs `policy_queue`) trên tải I/O-bound (`seed = 1060`).
3. **Chặng S3 (Thiết kế mở rộng 100×):** Áp dụng các thông số thực đo từ S1 và S2 vào bài toán phân loại ảnh kiện hàng **LogiX-VN** ở tải đỉnh `1500` req/s (`100×` mức nền `15` req/s), tách kiến trúc thành 2 tầng (`vision_classifier` trên GPU scale theo `concurrency` và `label_router_and_audit` trên I/O scale theo `queue_depth`), viết cấu hình chuẩn hóa (`design.yaml`), tài liệu kiến trúc (`DESIGN.md`) và các manifest Kubernetes/KServe/KEDA.

- **Mức độ hoàn thành:** Hoàn thành đầy đủ **CP1–CP5** cùng các file nộp và bằng chứng JSON/YAML/Markdown tương ứng.
- **Giới hạn bằng chứng:** Các phép đo S1 và S2 thực hiện trên GPU laptop (`MX330`, cơ chế WDDM trên Windows 11) nên độ trễ đuôi (`p95_ms`) có thể chịu nhiễu nền từ hệ điều hành; phần mở rộng 100× ở S3 là thiết kế kiến trúc và ước lượng định lượng dựa trên thông lượng đơn replica đo được chứ chưa triển khai tải thật trên cụm Kubernetes đa node.

---

## 3. Kết quả và bằng chứng

### S1 — GPU

- **Tài liệu & dữ liệu dẫn chiếu:**
  - Phân tích stack: [STACK.md](../../submission/s1/STACK.md)
  - Nhật ký tối ưu: [OPTIMISE.md](../../submission/s1/OPTIMISE.md)
  - Kết quả tổng hợp export: [s1.json](../../results/s1.json)
  - Dữ liệu raw benchmark & profile: `bench_baseline.json`, `bench_no_item_sync.json`, `bench_batch64.json`, `bench_gpu_prep.json`, `bench_cudnn_bench.json`, `profile_baseline_summary.json`, `trace_baseline.json`.
- **Tổng hợp các mốc đo (tag) và kết quả export:**

| Tag | Thay đổi chính | Train (img/s) | Train (s/epoch) | Infer (img/s) | Infer p50 / p95 (ms) | Cold start (s) | Agreement | Ghi chú |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `baseline` | Cấu hình gốc (`BATCH_SIZE=16`) | `195.42` | `51.17` | `691.30` | `19.27 / 19.89` | `0.1867` | `1.000` | Mốc chuẩn ban đầu|
| `no_item_sync` | Bỏ `loss.item()` mỗi step | `191.79` | `52.14` | `474.89` | `19.20 / 51.43` | `0.1750` | `1.000` | Không cải thiện |
| `batch64` | Tăng `BATCH_SIZE` & `INFER_BATCH` `16 -> 64` | `314.15` | `31.83` | `736.77` | `75.27 / 111.31` | `0.2147` | `1.000` | Tăng `1.61×` train|
| `gpu_prep` | Chuyển resize/normalize sang GPU | `314.08` | `31.84` | `679.86` | `60.38 / 191.27` | `0.2019` | `0.9985` | Không cải thiện train|
| `cudnn_bench` *(Export)* | Bật `torch.backends.cudnn.benchmark = True` | **`367.23`** | **`27.23`** | **`998.79`** | `46.04 / 156.10` | **`0.2043`** | `0.9975` | Export vào `results/s1.json`|

- **Giải thích các thay đổi không giúp ích bằng số liệu thực đo:**
  1. **`no_item_sync` (`195.42 -> 191.79` img/s):** Không cải thiện vì nút thắt nằm ở tính toán GPU (`compute_ms = 66.46 ms` gấp hơn `10×` thời gian chờ dữ liệu `data_wait_ms = 6.51 ms` trong `profile_baseline_summary.json`). Ngoài ra, `NUM_WORKERS = 0` và `x.to(device)` chưa dùng `pin_memory=True, non_blocking=True` nên copy H2D từ bộ nhớ pageable vẫn tạo điểm đồng bộ ngầm.
  2. **`gpu_prep` (`314.15 -> 314.08` img/s train):** Chuyển resize (`F.interpolate`) và normalize từ CPU sang GPU giữ nguyên tốc độ huấn luyện vì thời gian mỗi step bị chi phối bởi các phép tích chập trên `MX330` chứ không phải tiền xử lý CPU. Ở phần infer, dù `p50` giảm từ `75.27 ms` xuống `60.38 ms`, `p95` lại tăng vọt lên `191.27 ms` do nhiễu nền WDDM của GPU laptop.

---

### S2 — Cụm worker

- **Tài liệu & dữ liệu dẫn chiếu:**
  - Dự đoán ban đầu: [predictions.yaml](../../submission/s2/predictions.yaml) (`predictions_sha: 528ccea1a1e54adb`, `predictions_mtime: 1796138471.423902` — lưu trước thời điểm chạy `matrix.json` tại `1796138672.6931126`).
  - Phân tích kết quả: [FINDINGS.md](../../submission/s2/FINDINGS.md)
  - Dữ liệu tổng hợp & raw: [s2.json](../../results/s2.json), `local.json`, `matrix.json`, `scale_w1_processes.json`, `shard.json`, `autoscale_cpu_sim.json`, `autoscale_queue_sim.json`.
  - Commit lưu dự đoán trước khi đo matrix: 7b32722.
- **Các bằng chứng thực nghiệm chính:**
  - **Kiểm tra spawn (`local.json`):** `spawn_ok: true`, `io_ok: true`, `py_ok: true`, `suggested_n_workers: 8`.
  - **Ma trận concurrency (`matrix.json`, `n = 8`):**
    - `w1` (Python CPU-bound, baseline `2.0314s`): `threads` đạt `2.0122s` (`1.01×`), `async` đạt `2.0655s` (`0.98×`) do bị GIL khóa; `processes` đạt `1.0623s` (`1.91×`, thấp hơn dự đoán `5.0×` do overhead `spawn` + `pickle` trên Windows chiếm tỷ trọng lớn so với tác vụ ~2s).
    - `w2` (`hashlib.sha256` băm 160 MB trong RAM bằng thư viện C nhả GIL, baseline `1.5207s`): `threads` đạt `0.3153s` (`4.82×`, khớp sát dự đoán `4.5×`), trong khi `processes` chỉ đạt `0.7168s` (`2.12×` so với dự đoán `5.0×`) vì chi phí khởi tạo 8 process trên Windows.
    - `w3` (I/O-bound chờ mạng, baseline `7.2141s`): `threads` đạt `0.9219s` (`7.82×`), `async` đạt `0.9187s` (`7.85×`), `processes` đạt `1.3358s` (`5.40×`).
  - **Đường scaling & Định luật Amdahl (`scale_w1_processes.json`):** Thời gian thực thi `w1/processes` giảm từ `2.4360s` (`n=1`, `1.00×`) xuống `2.3478s` (`n=2`, `1.04×`), `1.3216s` (`n=4`, `1.84×`) và `1.1586s` (`n=8`, `2.10×`). Khớp mô hình $S(n) = \frac{1}{s + (1-s)/n}$ tại $n=8$ cho phần không song song hóa được **$s \approx 0.40$** (~40% là chi phí `spawn`, import module và `pickle`/IPC trên Windows).
  - **Chia shard (`shard.json`, `n = 4`):** Xử lý toàn bộ `6,000` phần tử với `processed_once = 6000`, `duplicates = 0`, `missing = 0`, `wall_s = 1.9196s`, hệ số mất cân bằng `imbalance = 1.0233` (số item mỗi worker: `1535`, `1474`, `1464`, `1527`).
  - **So sánh hai policy autoscale (`seed = 1060`, `cold_s = 0.2043s`, `served = 1652`):**
    - `autoscale_cpu_sim` (`policy_cpu`): `scale_changes = 0` (vì tải I/O-bound giữ `cpu <= 0.15`), hàng đợi tích tụ đỉnh `1045` tại `t = 69`, khiến `p95_wait_s = 125s`, `slo_violation_rate = 93.89%`, `late_task_seconds = 100331.0s`, `worker_seconds = 208.0`, tổng `cost = 20274.2`.
    - `autoscale_queue_sim` (`policy_queue`): `scale_changes = 6` (tăng tối đa `6` worker ready), kéo `p95_wait_s` xuống **`5s`**, `slo_violation_rate` xuống **`27.18%`**, `late_task_seconds` xuống **`866.0s`**, `worker_seconds = 320.0`, giảm tổng `cost` xuống **`493.2`** (`-97.57%`).

---

### S3 — Thiết kế scale

- **Tài liệu & file cấu hình dẫn chiếu:**
  - Cấu hình định lượng: [design.yaml](../../submission/s3/design.yaml)
  - Tài liệu kiến trúc chi tiết (trả lời đầy đủ 8 câu hỏi theo đúng thứ tự mục 1–8): [DESIGN.md](../../submission/s3/DESIGN.md)
  - Các file manifest Kubernetes/KServe/KEDA trong `submission/s3/manifests/`:
    - [vision-classifier-service.yaml](../../submission/s3/manifests/vision-classifier-service.yaml) (khai báo `InferenceService` cho tầng GPU với `nvidia.com/gpu: "1"` và `readinessProbe` kiểm tra endpoint `/v1/models/parcel-classifier/ready`)
    - [vision-classifier-autoscaler.yaml](../../submission/s3/manifests/vision-classifier-autoscaler.yaml) (khai báo `HorizontalPodAutoscaler` scale theo `concurrent_requests_per_pod` cho tầng GPU và KEDA `ScaledObject` scale theo `logix_audit_queue_depth` cho tầng I/O)
- **Ứng dụng được chọn:** **LogiX-VN Parcel Classifier** — hệ thống phân loại ảnh kiện hàng tự động trên băng chuyền kho trung chuyển (tái sử dụng model phân loại ảnh tối ưu ở S1), thiết kế cho tải đỉnh **`1500` req/s** (`100×` mức nền `15` req/s), `peak_to_avg = 5.0×`, `slo_p95_ms = 250 ms`.

---

## 4. Quyết định kỹ thuật

1. **Giữ `cudnn.benchmark = True` và `batch_size = 64` cho model export S1 (`bench_cudnn_bench.json`):**
   - *Lý do:* Ảnh đầu vào tại dây chuyền có kích thước cố định (`64×64`), nên bật `cudnn.benchmark` giúp cuDNN chọn nhân tích chập tối ưu một lần và tái sử dụng, đẩy thông lượng suy luận từ `691.30` lên `998.79` img/s mà vẫn giữ `agreement = 0.9975 >= 0.98`.
2. **Tách tầng GPU (`InferenceService`) khỏi tầng ghi log/định tuyến ngoại lệ (`Deployment` I/O) và chọn tín hiệu scale khác nhau ở S3:**
   - *Lý do:* Nếu gộp ghi lưu trữ đối soát vào luồng suy luận đồng bộ, độ trễ I/O sẽ khóa GPU. Tách 20% lưu lượng ngoại lệ (`300` req/s tại đỉnh) sang `label_router_and_audit` và scale theo `queue_depth` (thay vì `cpu`) được chứng minh trực tiếp bởi kết quả S2 (`p95_wait_s` giảm từ `125s` xuống `5s`).
3. **Con số bảo vệ trong vấn đáp — Số replica đỉnh của tầng GPU (`replicas_peak = 3`):**
   - *Nguồn gốc & đơn vị:* Tính từ công thức sizing $\text{replicas\_peak} = \lceil \frac{\lambda \cdot \text{load\_share}}{X \cdot \rho} \rceil$, với $\lambda = 1500\text{ req/s}$, $\text{load\_share} = 1.0$, $X = 998.79\text{ ảnh/s}$ (đo thực tế từ `results/s1.json`), và ngưỡng sử dụng mục tiêu $\rho = 0.7$ (không đơn vị).
   - *Phép tính:* $\frac{1500 \times 1.0}{998.79 \times 0.7} = \frac{1500}{699.153} \approx 2.145 \implies \lceil 2.145 \rceil = \mathbf{3}$ replica (tương ứng `3` GPU dedicated).
   - *Độ nhạy khi đầu vào đổi:* Nếu tải đỉnh tăng lên `2100` req/s (hoặc dùng GPU yếu hơn có $X = 700$ img/s ở $\rho = 0.7$), mẫu số giảm hoặc tử số tăng khiến tỷ số vượt `3.0` (`2100 / 699.153 = 3.004`), hệ thống bắt buộc phải nâng lên **`4` replica** để không chạm ngưỡng bão hòa và vi phạm `slo_p95_ms = 250 ms`.

---

## 5. Khó khăn và cách xử lý

1. **Dao động `p95_ms` khi benchmark infer trên GPU laptop Windows (WDDM):**
   - *Dấu hiệu:* Trong `bench_no_item_sync.json` và `bench_gpu_prep.json`, dù code suy luận không đổi hoặc `p50` giảm (`60.38 ms`), `p95_ms` vẫn xuất hiện các đỉnh `156–191 ms` (một số batch nhảy lên `168–205 ms`).
   - *Cách xử lý:* Đối chiếu với `trace_baseline.json` và chuỗi `per_batch_ms` để nhận diện hiện tượng tranh chấp tài nguyên nền của trình điều khiển hiển thị Windows (WDDM); do đó dùng `img_s` (thông lượng trung bình toàn tập) và `p50_ms` làm tiêu chí chính đánh giá tối ưu hóa trên laptop, đồng thời đặt khoảng đệm an toàn (`target_util = 0.7`, `slo_p95_ms = 250 ms`) khi sizing ở S3.
2. **Lệch kỳ vọng speedup của `processes` trên Windows ở S2:**
   - *Dấu hiệu:* Ban đầu dự đoán `w1/processes` và `w2/processes` đạt `5.0×` với 8 worker, nhưng thực đo chỉ đạt `1.91×` và `2.12×`.
   - *Cách xử lý:* Chạy thêm chuỗi `scale_w1_processes.json` (`n = 1, 2, 4, 8`) và fit định luật Amdahl để định lượng rõ phần tuần tự cố định $s \approx 0.40$ đến từ cơ chế `spawn` + `pickle` trên Windows, từ đó rút ra bài học tránh dùng multiprocessing cho các tác vụ ngắn (<2s) trên Windows.

---

## 6. Tự đánh giá

- **Đối chiếu Checkpoint & Rubric:**
  - **CP1–CP2 (S1):** Đầy đủ `env.json`, `STACK.md`, 4 vòng tối ưu có số đo trước/sau, giải thích rõ các tag không hiệu quả (`no_item_sync`, `gpu_prep`) bằng số liệu profiler và xuất `s1.json` hợp lệ.
  - **CP3–CP4 (S2):** Đã lưu `predictions.yaml` trước thời điểm chạy `matrix.json` (`predictions_mtime < matrix.time`), hoàn thành `FINDINGS.md` với bảng đối chiếu, fit Amdahl ($s \approx 0.40$), kiểm chứng shard không trùng/thiếu và giải thích cơ chế autoscale theo hàng đợi.
  - **CP5 (S3):** Hoàn thiện `design.yaml`, `DESIGN.md` trả lời đủ 8 câu hỏi, nhất quán 100% số liệu giữa các file và có đủ 2 manifest YAML hợp lệ trong `manifests/`.
- **Phân biệt điểm tự kiểm và điểm TA:**
  - *Phần tự kiểm bằng script (`run.py check` / `s1` / `s2` / `s3 check`):* Đạt toàn bộ các kiểm tra tự động về định dạng JSON/YAML, tính khớp công thức sizing (`replicas_peak`, `in_flight`), tính nhất quán số liệu dẫn từ `s1.json`/`s2.json` và cú pháp manifest.
  - *Phần điểm TA đánh giá:* Chất lượng lập luận về đánh đổi kiến trúc (GPU dedicated vs spot/scale-to-zero), mức độ sát thực tế của 3 kịch bản lỗi riêng cho LogiX-VN và khả năng bảo vệ con số khi vấn đáp sẽ do TA chấm trực tiếp.
- **Sử dụng công cụ AI:**
  - *Công cụ & mục đích:* Sử dụng trợ lý AI (Gemini) để hỗ trợ rà soát công thức toán học (fit tham số $s$ trong định luật Amdahl, kiểm tra chéo công thức sizing Little's Law), chuẩn hóa cấu trúc YAML/Markdown theo template và kiểm tra lỗi chính tả.
  - *Phần tự thực hiện & kiểm chứng:* Toàn bộ các lệnh benchmark, profiling, mô phỏng S1/S2 đều được tự chạy trên máy cá nhân (`node_hash: e685ea2e3168`), tự viết dự đoán trước khi đo, và đối chiếu lại từng con số đầu ra từ các file `.json` trước khi đưa vào báo cáo.

---

## 7. Tài liệu tham khảo

- Tài liệu hướng dẫn thực hành, mã nguồn khung kiểm thử (`run.py`) và các file template của môn học (`STACK.md`, `OPTIMISE.md`, `predictions.yaml`, `FINDINGS.md`, `design.yaml`, `DESIGN.md`).
- Tài liệu chính thức PyTorch (`torch.backends.cudnn.benchmark`, `torch.profiler`) và KServe / Kubernetes HPA / KEDA (`InferenceService`, `HorizontalPodAutoscaler`, `ScaledObject`) để kiểm tra cú pháp manifest chuẩn.