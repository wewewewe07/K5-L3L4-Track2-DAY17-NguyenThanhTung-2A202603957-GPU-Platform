# STACK: từ phần cứng đến framework
 
Nguồn: `results/env.json` (`python run.py check env`).
 
## Chuỗi stack của máy
 
```
Phần cứng   NVIDIA GeForce MX330, 2048 MiB VRAM, compute capability 6.1 (Pascal, sm_61)
   ↓        CPU 8 core, Windows 11 (AMD64)
Driver      NVIDIA 582.67
   ↓
CUDA        runtime 12.6 (đóng gói trong wheel PyTorch)
   ↓
cuDNN       9.10.02 (91002)
   ↓
PyTorch     2.14.1+cu126 (Python 3.13.7), cuda_available = true
```
 
| Tầng | Giá trị |
|---|---|
| GPU | NVIDIA GeForce MX330, 2048 MiB |
| Compute capability | 6.1 (`sm_61`) |
| Driver | 582.67 |
| CUDA runtime (`torch_cuda`) | 12.6 |
| cuDNN | 9.10.02 |
| PyTorch | 2.14.1+cu126 |
| Python / OS | 3.13.7 / Windows 11 |
| CPU | 8 core |
 
Ghi chú: `env.json` không có dòng "CUDA Version" của `nvidia-smi` (mức CUDA tối đa driver hỗ trợ). Driver 582.xx thuộc nhánh R580, ước chừng hỗ trợ tới CUDA 13.0, cao hơn 12.6 của wheel nên stack tương thích. Cần xác nhận bằng cách đọc header của `nvidia-smi`.
 
## Câu 1. Wheel PyTorch build cho CUDA mới hơn mức driver hỗ trợ sẽ báo lỗi gì, ở tầng nào?
 
- **Lỗi:** driver quá cũ so với CUDA runtime của wheel. Thường thấy thông báo "The NVIDIA driver on your system is too old" hoặc `CUDA driver version is insufficient for CUDA runtime version` (`cudaErrorInsufficientDriver`). `torch.cuda.is_available()` trả về `False`, không phải lỗi cú pháp hay lỗi import.
- **Tầng:** ranh giới giữa **driver** và **CUDA runtime** (`cudart`). PyTorch chỉ gọi lên và nhận lỗi; nguyên nhân nằm ở việc driver không hiểu phiên bản CUDA mới hơn nó.
- **Cách sửa:** nâng driver, hoặc cài wheel build cho CUDA thấp hơn (máy này: driver 582.67 nên `cu126` chạy được).
## Câu 2. Image chỉ build cho `sm_90` chạy trên GPU của mình thì ra sao?
 
- **Lỗi:** MX330 là `sm_61`, thấp hơn `sm_90`. Khi chạy kernel sẽ gặp `no kernel image is available for execution on the device` (`cudaErrorNoKernelImageForDevice`). PyTorch cũng có thể cảnh báo trước rằng GPU `sm_61` không tương thích với bản cài đặt hiện tại, chỉ hỗ trợ các kiến trúc đã build.
- **Tầng:** **mã đã biên dịch** (cubin/PTX) so với **kiến trúc GPU**. Binary `sm_90` chỉ chạy trên GPU `sm_90` trở lên; PTX có thể JIT cho kiến trúc mới hơn nhưng không cho kiến trúc cũ hơn, nên không cứu được `sm_61`.
- **Cách sửa:** dùng build có kèm `sm_61` (wheel `cu126` hiện tại có, vì `cuda_available = true` và benchmark chạy được), hoặc build lại với `TORCH_CUDA_ARCH_LIST=6.1`.
 