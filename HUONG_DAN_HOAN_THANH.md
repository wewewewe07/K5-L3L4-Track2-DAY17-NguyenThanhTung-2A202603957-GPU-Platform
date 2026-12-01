# Hướng dẫn hoàn thành Lab 17 · Từ một GPU đến một cụm

> MSSV: `2A202603957` · Họ tên: `NguyenThanhTung`
> Repo đã đúng mẫu tên: `K5-L3L4-Track2-DAY17-NguyenThanhTung-2A202603957-GPU-Platform`
> Hạn nộp: **23:59 GMT+7 ngày học Day17** (lab sáng). Nếu lớp học chiều/tối: 11:59 ngày hôm sau. Ngày theo LMS/lịch lớp.

> [!WARNING]
> Theo [RULES.md](RULES.md): **không** dùng AI để viết `OPTIMISE.md`, `FINDINGS.md`, `DESIGN.*`, báo cáo cá nhân, `predictions.yaml`, hay tạo/sửa số đo. File này chỉ là lộ trình; phần phân tích bạn tự viết. Sửa file FROZEN, bịa số đo, nộp kết quả máy người khác, hard-code seed ⇒ **0 điểm toàn bài**.

---

## 0. Tổng quan

| Phần | Chạy ở đâu | Sửa file | Điểm (D+J) |
|---|---|---|---|
| ① Một GPU | GPU local MX330 (venv ổ D); dự phòng Colab/Kaggle (**bắt buộc GPU**) | `lab/s1/pipeline.py` | 25+10 |
| ② Cụm trên laptop | Laptop, CPU | `lab/s2/executors.py`, `demo_spawn.py`, `shard.py`, `policy.py` (hàm `policy_queue`) | 30+10 |
| ③ Scale app của bạn | Bất kỳ | `submission/s3/*` | 12+13 |
| Bonus (tối đa +10) | – | YOLOX, gloo, Ray/3.14t, tự cài driver | – |

Thứ tự: CP1 chuẩn bị → CP2 (S1) → CP3–CP4 (S2) → CP5 (S3) → báo cáo → nộp.
Số đo S1 (`X_gpu`, `T_cold`) là đầu vào cho S2, S3.

---

## CP1 · Chuẩn bị (15–20 phút)

1. Tạo `submission/student.txt` gồm **đúng 1 dòng**: `2A202603957`. Phải làm **trước khi đo**, dùng cùng file trên GPU và laptop (sinh seed).
2. Cài môi trường **trên ổ D** (ổ C đã đầy). Máy có GPU NVIDIA GeForce MX330 (2 GB VRAM, driver 582.67, CUDA 13.0), nên chạy cả S1 và S2 trên máy này:
   ```powershell
   # dọn môi trường dở dang ở ổ C (nếu có)
   deactivate
   Remove-Item -Recurse -Force .venv
   pip cache purge

   # TEMP và cache pip sang ổ D để pip không ghi vào ổ C
   $env:TEMP="D:\tmp"; $env:TMP="D:\tmp"; New-Item -ItemType Directory -Force D:\tmp
   python -m venv D:\venv_lab17
   D:\venv_lab17\Scripts\Activate.ps1
   pip install --cache-dir D:\pipcache torch torchvision --index-url https://download.pytorch.org/whl/cu126
   pip install --cache-dir D:\pipcache -r requirements.txt
   python -c "import torch;print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
   ```
   Kết quả mong đợi: `True` và `NVIDIA GeForce MX330`.

   > [!IMPORTANT]
   > - **Mỗi lần mở terminal mới** phải chạy `D:\venv_lab17\Scripts\Activate.ps1`, nếu không `python` sẽ dùng bản torch CPU cũ.
   > - `TEMP` chỉ cần đặt khi cài thêm gói bằng pip.
   > - Dữ liệu `data/`, `results/` vẫn ghi vào repo ở ổ C: giữ trống ít nhất vài trăm MB.
   > - MX330 là Pascal (sm_61), chỉ 2 GB VRAM: nếu torch báo `sm_61 not supported` / `no kernel image`, thử `cu118`; vẫn lỗi thì dùng Colab T4 (xem bước 5).
   > - Khi tăng batch size, theo dõi lỗi OOM. Ngưỡng speed-up S1 có thể khó đạt trên GPU này.
3. Chạy kiểm tra môi trường và tạo dữ liệu (trong venv ổ D):
   ```bash
   python run.py check env      # -> results/env.json (xác nhận MX330 + torch +cu126)
   python run.py s1 data        # -> data/cifar10k.npz
   python run.py check local    # -> results/local.json, in số worker gợi ý
   ```
4. Vì S1 và S2 cùng chạy trên một máy, **không cần chuyển file** giữa các môi trường; `student.txt` tự nhất quán.
5. Phương án dự phòng nếu torch không chạy trên MX330: dùng Colab T4 ([notebooks/s1_colab.ipynb](notebooks/s1_colab.ipynb)) hoặc Kaggle cho S1, rồi chép `env.json`, `s1.json`, `bench_*.json`, `profile_*_summary.json`, `pipeline.py` về repo (khai rõ môi trường trong `STACK.md`, không trộn số đo hai máy). Không có GPU nào: báo TA, cuối cùng dùng `fixtures/s1_example.json` (copy thành `results/s1.json`, giữ `valid:false`, **khai rõ trong báo cáo**, điểm script S1 = 0).
6. Commit: `git add -A; git commit -m "CP1: setup"`.

---

## CP2 · ① Một GPU (40 phút) → `lab/s1/pipeline.py`

**Quy trình lặp: đo → gọi tên nút thắt → sửa ĐÚNG 1 thứ → đo lại → commit.**

1. Baseline + profile **trước khi sửa gì**:
   ```bash
   python run.py s1 bench --tag baseline
   python run.py s1 profile --tag baseline     # đọc "chờ dữ liệu" vs "tính"
   ```
   Commit `S1: baseline`.
2. Ghi nút thắt bạn thấy vào `OPTIMISE.md` **trước** khi sửa.
3. Gợi ý hướng sửa (trong `pipeline.py` đã có chỗ chậm cố ý):
   - Resize 32→64 + `ToTensor/Normalize` làm trong `Dataset` trên CPU → chuyển lên GPU, truyền `uint8` (nhỏ hơn 4× so với float32).
   - `.item()` mỗi step → buộc CPU chờ GPU; gom loss lại, sync ít hơn.
   - `pin_memory=True`, `non_blocking=True`, `num_workers` (đo trước khi tin, máy ít core có thể chậm hơn).
   - Batch size 16 quá nhỏ → tăng.
   - AMP (`autocast` + `GradScaler`) cho train; fp16/`channels_last` cho inference (channels_last chỉ có lợi khi đã fp16).
   - `torch.compile`: nhanh hơn ở steady-state nhưng tăng **cold start** (xem cột `cold`).
4. Mỗi lần sửa một thứ:
   ```bash
   python run.py s1 bench --tag <ten-ngan>     # vd: gpu_prep, amp, batch64
   git commit -am "S1: <ten-ngan>"
   ```
   Cần **≥ 3 lượt hợp lệ** (agreement ≥ 98% với bản fp32 tham chiếu), và **≥ 1 thay đổi không giúp gì** (giữ lại + giải thích bằng số).
5. Giữ nguyên tên hàm: `build_model, make_optimizer, train_loader, infer_loader, train_one_epoch, prepare_for_inference, infer_step`.
6. Chốt:
   ```bash
   python run.py s1 report
   python run.py s1 export --tag <tag-tot-nhat>    # -> results/s1.json
   ```
7. Viết tay:
   - `submission/s1/STACK.md`: chuỗi phần cứng → driver → CUDA/ROCm → PyTorch của **máy bạn** (từ `env.json`) + trả lời 2 câu: (a) wheel CUDA mới hơn driver hỗ trợ báo lỗi gì, ở tầng nào; (b) image chỉ build `sm_90` chạy trên GPU của bạn ra sao.
   - `submission/s1/OPTIMISE.md`: với mỗi tag: *nút thắt thấy → đổi gì → số trước/sau → vì sao*; có mục "không giúp gì".
8. Chạy trên máy local (venv ổ D) thì bỏ qua bước này. Chỉ khi dùng Colab/Kaggle: copy về laptop `results/env.json`, `results/s1.json`, `results/s1/bench_*.json`, `results/s1/profile_*_summary.json` + `pipeline.py` đã sửa. Không cần `.pt`, trace lớn, `data/`.

**Tự hỏi:** cold start gồm những gì? Throughput tăng thì p95 tăng hay giảm? Chọn batch nào cho SLO 200 ms?

---

## CP3 · ② Dự đoán + matrix (laptop)

1. `python run.py check local` → xem `suggested_n_workers`.
2. Copy `templates/s2/predictions.yaml` → `submission/s2/predictions.yaml`. Chọn `n_workers` (> 0) và **tự điền dự đoán speed-up** cho 3 workload × (threads, processes, async) + `why`:
   - W1: Python thuần (CPU-bound, GIL)
   - W2: `sha256` 160 MB (C, nhả GIL)
   - W3: gọi server trễ 60 ms (IO-bound)
3. **Commit ngay, trước khi chạy matrix**: `git add submission/s2/predictions.yaml; git commit -m "S2: predictions"`. Sau đó **không sửa**.
4. Chạy `python run.py s2 matrix` (vài ô lỗi là chủ ý).
5. Sửa:
   - `lab/s2/demo_spawn.py`: hỏng trên Windows/macOS — chú ý code chạy lại khi import (`if __name__ == "__main__"`), hàm phải pickle được (top-level). **Không đổi start method spawn.** Kiểm: `python run.py s2 spawn`.
   - `lab/s2/executors.py`: sửa `run_processes`, viết `run_async` (dùng `asyncio.Semaphore` giới hạn concurrency, **giữ đúng thứ tự kết quả**).
6. Chạy lại matrix → cần **12/12 ô**. Rồi:
   ```bash
   python run.py s2 scale --w w1 --mode processes --ns 1,2,4,8
   ```
   Fit Amdahl: `S(n) = 1 / (s + (1−s)/n)` tìm `s`.

---

## CP4 · ② Shard + autoscaler

1. `lab/s2/shard.py`: có **2 lỗi**: (a) `hash()` của str khác nhau giữa các process (dùng hash ổn định như `hashlib`/`zlib.crc32`); (b) chia theo kho gây lệch tải (chọn khóa phân tán đều). Mục tiêu: không mất/trùng, imbalance ≤ 1.25.
   ```bash
   python run.py s2 shard
   ```
2. `lab/s2/policy.py`: viết `policy_queue` (giữ policy CPU làm mốc). Ý: tính theo độ dài hàng đợi, đếm worker đang khởi động (không đếm thiếu/hai lần), scale-down không vội. Không hard-code theo seed công khai (grader dùng seed ẩn, `T_cold` 10–40 s). Chi phí = worker-giây + 0.2 × giây chờ vượt SLO 2 s.
   ```bash
   python run.py s2 autoscale --policy cpu
   python run.py s2 autoscale --policy queue
   python run.py s2 export          # -> results/s2.json (làm cuối cùng)
   ```
3. Viết tay `submission/s2/FINDINGS.md`: (a) bảng dự đoán vs đo + giải thích ô đoán sai; (b) `s` Amdahl và ý nghĩa; (c) so sánh policy CPU vs queue bằng số của bạn (p95 wait, worker-seconds, cost).

---

## CP5 · ③ Thiết kế scale ứng dụng của bạn

Chọn 1 app (vd: chatbot RAG, OCR hóa đơn, speech-to-text, hoặc phân loại ảnh kiện hàng LogiX-VN). Thiết kế cho **100× người dùng**.

1. Copy `templates/s3/design.yaml` → `submission/s3/design.yaml`, điền:
   - `replicas_peak = ceil(peak_rps × load_share / (X × ρ))` (≥ 2 tầng)
   - `in_flight = λ × latency_s` (Little)
   - Headroom `λ·T_cold`
   - `evidence.from_s1`: `X_gpu_img_s`, `T_cold_s` **khớp** `results/s1.json`
   - `evidence.from_s2`: `queue_policy_p95_wait_s`, `cpu_policy_p95_wait_s` **khớp** `results/s2.json`
   - `cost`, `failure_modes` (≥ 3, riêng cho app, có detect + respond)
2. `submission/s3/DESIGN.md` (hoặc PDF/slide/ảnh) trả lời đủ **8 câu**: (1) app & tải, (2) nút thắt + ≥1 số từ ① và 1 từ ②, (3) sizing (LLM: weights + KV cache), (4) kiến trúc có sơ đồ, (5) GPU & sharing/quota, (6) manifest, (7) hỏng hóc, (8) chi phí + phương án rẻ hơn.
3. `submission/s3/manifests/`: 2–4 file YAML; GPU là số nguyên; `readinessProbe` chỉ đạt khi model load xong (dùng template `templates/s3/manifests/README.md`).
4. Kiểm: `python run.py s3 check`.

---

## Báo cáo cá nhân

1. Đổi tên `report/individual/MSSV_HoTen.md` → `report/individual/2A202603957_NguyenThanhTung.md`.
2. Tự điền: cách làm, link tới STACK/OPTIMISE/FINDINGS/DESIGN/design.yaml/manifests/kết quả, khai fixture nếu có, **ghi công cụ AI đã dùng và mục đích**.

---

## Bonus (tối đa +10, tuỳ chọn)

- YOLOX-tiny: `submission/yolox/SETUP-yolox.md` (+2), bảng tối ưu có số đo (+2), ONNX/TensorRT + độ lệch (+2) — xem [docs/yolox-challenge.md](docs/yolox-challenge.md)
- gloo all-reduce so với `2(N−1)/N · S/B` (+2)
- Ray hoặc Python 3.14t có so sánh (+1)
- Tự cài driver/CUDA/PyTorch + verification ladder (+1)

---

## Kiểm tra cuối

```bash
python run.py status
python run.py s3 check
python run.py grade        # ước tính điểm script -> results/score_public.json
```
Đọc từng mục chưa đạt; không được có cảnh báo FROZEN.

---

# ✅ SUBMISSION CHECKLIST (cần gì khi nộp)

## Nộp ở đâu và thế nào
- [ ] Push repo cá nhân lên GitHub (tên: `K5-L3L4-Track2-DAY17-NguyenThanhTung-2A202603957-GPU-Platform`, không dấu, không khoảng trắng; giữ `L3L4`, `Track2`, `DAY17`)
- [ ] **Tự nộp link repo trên LMS** bằng tài khoản của bạn trước **23:59 GMT+7 ngày Day17**
- [ ] Mở repo trên GitHub kiểm tra file đã hiển thị đủ
- [ ] Lịch sử commit theo mốc (`S1: baseline`, `S1: amp`, `S2: predictions`, ...); predictions commit **trước** matrix
- [ ] Không có `TEAM.md` (bài cá nhân)

## Cấu trúc file phải có
```text
submission/
  student.txt                    # 1 dòng: 2A202603957
  s1/  STACK.md  OPTIMISE.md
  s2/  predictions.yaml  FINDINGS.md
  s3/  design.yaml  DESIGN.*  manifests/ (2–4 file yaml)
  yolox/                         # nếu làm bonus
report/individual/2A202603957_NguyenThanhTung.md
results/
  env.json  local.json  s1.json  s2.json
  s1/  bench_baseline.json  bench_<tag>.json (≥3 lượt hợp lệ)  profile_<tag>_summary.json
  s2/  matrix.json  scale_w1_processes.json  shard.json
       autoscale_cpu_sim.json  autoscale_queue_sim.json
lab/  (code đã sửa: pipeline.py, executors.py, demo_spawn.py, shard.py, policy.py)
```

## Checklist nội dung
- [ ] `student.txt` đúng MSSV, dùng nhất quán trên GPU và laptop
- [ ] Báo cáo đã đổi tên, điền đủ, link bằng chứng đúng, ghi công cụ AI
- [ ] Có STACK, OPTIMISE, FINDINGS, DESIGN, design.yaml, 2–4 manifest
- [ ] Có env, baseline, ≥3 lượt tối ưu hợp lệ, 1 thay đổi không giúp, profile summary, `s1.json` (khai rõ nếu dùng fixture)
- [ ] Dự đoán S2 giữ nguyên sau khi đo
- [ ] Matrix 12/12, scaling, shard (imbalance ≤ 1.25, không mất/trùng), 2 policy sim, `s2.json` export sau cùng
- [ ] `status`, `s3 check`, `grade` đã đọc; xử lý hoặc khai rõ mục chưa đạt; không cảnh báo FROZEN
- [ ] Không commit API key, password, `.env`, dữ liệu nhạy cảm, `data/`, `.pt`, trace lớn
- [ ] Không sửa file FROZEN (xem [FROZEN.sha256](FROZEN.sha256)), không sửa tay JSON kết quả
- [ ] Giải thích được **nguồn + đơn vị + tác động** của bất kỳ con số nào (vấn đáp 2 phút; không trả lời được ⇒ phần đó 0 điểm)

> [!TIP]
> Mở [guide/index.html](guide/index.html) bằng trình duyệt để xem hướng dẫn tương tác và gợi ý theo mức. Hoàn thành Mức 1 cả ba phần ≈ 60 điểm.
