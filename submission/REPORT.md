# LAB 22 · Báo cáo: engine + quant nào cho Trợ lý Vận hành trên máy của chúng tôi?

Nhóm: Phạm Hồng Khánh Huy (2A202603588), Trần Hoàng Phát (2A202603536), Nguyễn Tiến Cường (2A202603425) · Máy: AMD Ryzen 7 8745H (16 luồng), 16 GB RAM (15.31 GB khả dụng), NVIDIA GeForce RTX 4060 Laptop GPU (8188 MiB VRAM), Windows 11 · Engine + phiên bản: llama.cpp b13070 (`1.1.1-dev`, commit `b40e0def7`, bản Windows Vulkan)
Model: Qwen3-0.6B (`--tier smoke`: BF16, Q8_0, Q4_K_M; đề bài dùng Qwen3-8B) · Ngày đo: 08/12/2026

### Phân công công việc nhóm

| Thành viên | MSSV | Role | Phần việc phụ trách |
|---|---|---|---|
| Phạm Hồng Khánh Huy | 2A202603588 | Benchmark Operator | Chuẩn bị môi trường (`llama.cpp b13070`, tải & lượng tử hóa `Qwen3-0.6B`), chạy **Mục 1 (KV calculator)** và **Mục 4 (Open-loop sweep)** |
| Trần Hoàng Phát | 2A202603536 | Experiment & Config Designer | Thiết kế dự đoán **Mục 2 (Thứ tự prompt)**, chốt ngưỡng Gate trong `submission/gate.json` trước khi đo và chạy **Mục 3 (Quant ladder + gate)** |
| Nguyễn Tiến Cường | 2A202603425 | Data Analyst & Report Lead | Phân tích số liệu từ `results/*.json`, tổng hợp biểu đồ, viết **Khuyến nghị**, **Giới hạn** và kiểm tra nghiệm thu (`python verify.py`) |

## Khuyến nghị

Dùng `llama-server` (`llama.cpp b13070` Vulkan trên RTX 4060) với **Qwen3-0.6B-BF16**, `-np 1`, đặt khối system + 18 tool schema cố định ở đầu prompt. Dưới SLO `TTFT p95 ≤ 2.0 s` và `ITL ≤ 100 ms`, `-np 1` đạt knee cao nhất là **4.822** req/s (`-np 4`: 3.858 req/s; `-np 2`: không có knee do điểm tải đầu 1.929 req/s bị vọt p95 TTFT lên 3.86 s), goodput cực đại **3.570** req/s với `ITL p50 = 7.9–8.2 ms`. Bản `BF16` là bản **duy nhất qua gate**; `Q8_0` (274.5 t/s) qua cửa 1 KLD nhưng **trượt** cửa 3 (tụt 6.7 điểm % trên 30 câu tiếng Việt, vượt ngưỡng 5), còn `Q4_K_M` (358.0 t/s) **trượt** cả cửa 1 lẫn cửa 3, nên không ship `Q4_K_M` hay `Q8_0`.

| | Giá trị | Lấy từ |
|---|---|---|
| Bản quant khuyến nghị | `Qwen3-0.6B-BF16.gguf` | `results/quant.json` |
| Số slot (-np) | `1` | `results/sweep.json` |
| Knee dưới SLO (req/s) | `4.822` | `results/sweep.json` |
| SLO đã ghi trước khi đo | TTFT p95 ≤ 2.0 s · ITL ≤ 100 ms | |

## 1 · KV calculator

*Người thực hiện chính: Phạm Hồng Khánh Huy (2A202603588)*

Công thức cho standard GQA attention: `bytes/token = 2 (K và V) × layers × kv_heads × head_dim × bytes_per_element` (hàm trong `servekit/kv.py` từ chối model hybrid hoặc MLA để tránh trả số sai). Kết quả tính trên 5 file trong `data/configs/`:
- `Qwen3-0.6B.json` và `Qwen3-1.7B.json` (28 layers, 8 kv_heads, head_dim 128): **114.688** B/token (112 KiB) → **448.0 MiB** ở `-c 4096` (3.584 MiB ở 32k).
- `Qwen3-4B.json` và `Qwen3-8B.json` (36 layers, 8 kv_heads, head_dim 128): **147.456** B/token (144 KiB) → **576.0 MiB** ở `-c 4096` (4.608 MiB ở 32k).
- `Qwen3-14B.json` (40 layers, 8 kv_heads, head_dim 128): **163.840** B/token (160 KiB) → **640.0 MiB** ở `-c 4096` (5.120 MiB ở 32k).

Đối chiếu thực tế với `llama-server` (`Qwen3-0.6B-Q4_K_M.gguf`, `-c 4096`, `-np 1`, cờ `-v`):
- KV `f16`: tính **448.00 MiB**, server cấp phát **448.0 MiB** → độ lệch **+0.00 %**.
- KV `q8_0` (`-ctk q8_0 -ctv q8_0 -fa on`): tính **238.00 MiB**, server cấp phát **238.0 MiB** → độ lệch **+0.00 %**.

Hai con số khớp tuyệt đối (0.00 % ≤ 2 %) vì Qwen3 dùng GQA thuần trên toàn bộ các layer (không có sliding window hay lớp tuyến tính/MLA).

## 2 · Thứ tự prompt

*Người thực hiện chính: Trần Hoàng Phát (2A202603536)*

**Dự đoán trước khi đo:** Bố cục A (đặt khối system + 18 tool schema cố định ở đầu, giờ và câu hỏi ở cuối) sẽ tận dụng được prefix cache (`cache_n` gần 3.000 token) nên TTFT rất nhanh (~vài chục ms). Bố cục B (đặt giờ ở đầu) sẽ bị miss toàn bộ prefix cache khi `--cache-reuse 0`, nhưng nhóm dự đoán bật `--cache-reuse 256` có thể nhận diện và tái sử dụng phần system + tool phía sau để cải thiện TTFT cho B.

**Kết quả thực đo (20 lượt mỗi biến thể, `-np 1`, `Qwen3-0.6B-Q4_K_M`):**
- **A · reuse 0:** TTFT trung vị **15 ms** (`cache_n` trung vị **2990**, `prompt_n` trung vị **42.5** — chỉ tính lại phần giờ và câu hỏi cuối prompt).
- **B · reuse 0:** TTFT trung vị **283 ms** (`cache_n` trung vị **14**, `prompt_n` trung vị **3018.5**).
- **B · reuse 256:** TTFT trung vị **281.5 ms** (`cache_n` trung vị **14**, `prompt_n` trung vị **3018.5**).

**So sánh với dự đoán:** Dự đoán đúng ở vế đầu (A nhanh hơn B ~19 lần), nhưng **sai ở vế sau**: `--cache-reuse 256` **không** cứu được B (`cache_n` vẫn là 14, TTFT ~281.5 ms so với 283 ms). Nguyên nhân là cơ chế reuse chỉ bỏ qua token thừa nằm trong cache chứ không bỏ qua token mới bị thay đổi ở đầu prompt, nên chỉ một token thời gian thay đổi ở đầu đã chặn toàn bộ khớp phía sau. Khi chạy thêm thí nghiệm `--trim-demo` (cắt bỏ đoạn ghi chú đầu prompt thay vì đổi token): với `reuse 0`, lượt mới mất **285 ms** (`cache_n = 3`, `prompt_n = 3000`); với `reuse 256`, lượt mới giảm xuống **164 ms** (`cache_n = 3002`, `prompt_n = 1`), chứng minh `--cache-reuse` chỉ phát huy tác dụng khi cắt bớt tiền tố lịch sử.

![TTFT theo lượt](../results/prompt_order.svg)

## 3 · Quant ladder và gate

*Người thực hiện chính: Trần Hoàng Phát (2A202603536)*

Ngưỡng Gate (đã ghi trong `submission/gate.json` lúc `16:54:01`, trước khi đo lúc `18:55:12`): `max_mean_kld = 0.05`, `min_same_top_pct = 90 %`, `max_vi_drop_pts = 5` điểm % so với bản gốc BF16. Lý do (`why`): giữ độ lệch phân phối thấp (`KLD ≤ 0.05`), tỉ lệ trùng top-1 token `≥ 90 %` để hạn chế sai cấu trúc tool-call, và không giảm quá 5 điểm % trên 30 tác vụ LogiX tiếng Việt.

Bảng kết quả đo với `llama-bench` (`repeats = 5`), `llama-perplexity --kl-divergence` (8 chunk × 512 token, base logits tính từ `Qwen3-0.6B-BF16.gguf`) và 30 task tiếng Việt:

| Bản model | Dung lượng (GiB) | tg128 (tok/s) | pp512 (tok/s) | Mean KLD | Top-1 (%) | LogiX VN | Gate |
|---|---|---|---|---|---|---|---|
| `Qwen3-0.6B-Q4_K_M` | 0.37 | 358.0 ± 2.9 | 14883 ± 4803 | 0.0575 | 85.49 | 16/30 (53.3%) | **TRƯỢT** (Cửa 1 & 3) |
| `Qwen3-0.6B-Q8_0` | 0.60 | 274.5 ± 2.9 | 12763 ± 5379 | 0.0008 | 97.06 | 20/30 (66.7%) | **TRƯỢT** (Cửa 3: tụt 6.7 điểm %) |
| `Qwen3-0.6B-BF16` | 1.12 | 168.5 ± 1.6 | 12941 ± 79 | 0.0000 | 100.00 | 22/30 (73.3%) | **QUA** |

**Nhận xét:** Quantization **tăng tốc mạnh pha decode (`tg128`)** — từ **168.5 t/s** (BF16) lên **274.5 t/s** (Q8_0, +63 %) và **358.0 t/s** (Q4_K_M, ×2.12) vì decode bị nghẽn băng thông bộ nhớ (memory-bound), trọng số nhỏ hơn giúp đọc nhanh hơn. Ngược lại, **pha prefill (`pp512`) không tăng tốc ổn định theo quant** (dao động 12.763–14.883 t/s với độ lệch chuẩn lớn ở Q4_K_M/Q8_0) vì prefill bị nghẽn tính toán (compute-bound). Về chất lượng, `Q4_K_M` trượt cả hai cửa; `Q8_0` rất sát bản gốc ở KLD (0.0008) nhưng rớt thêm 2 câu suy luận/quy tắc tiếng Việt (20/30 vs 22/30, tụt 6.67 điểm % > ngưỡng 5) nên vẫn trượt gate theo tiêu chí đã chốt.

![Quant ladder](../results/quant.svg)

## 4 · Knee

*Người thực hiện chính: Phạm Hồng Khánh Huy (2A202603588)*

Thực nghiệm open-loop Poisson (`seed = 22`, 20 request mỗi mức rate, cùng chuỗi đến cho mọi mức, `--n-predict 32` với `ignore_eos = true`, warm-up đầy đủ mọi slot để nạp sẵn prefix ~2.986 token vào KV cache), chạy trên bản **duy nhất qua gate** là `Qwen3-0.6B-BF16.gguf` với `-c = 4096 × -np` và SLO `TTFT p95 ≤ 2.0 s`, `ITL ≤ 100 ms`:

- **`-np 1`:** `p95 TTFT` tăng dần theo rate: `1.929` (0.42 s) → `2.893` (0.59 s) → `3.858` (0.81 s) → **`4.822` (1.33 s, ổn định)** → `5.787` (1.76 s, nhưng hàng chờ bắt đầu dài ra nên không tính là knee) → `7.716` (2.45 s). **Knee = `4.822` req/s**, goodput tối đa **3.570** req/s, `ITL p50` giữ rất thấp **7.9–8.2 ms**.
- **`-np 2`:** Tại mức đầu `1.929` req/s xảy ra một spike bất thường (`p95 TTFT = 3.86 s` > 2.0 s), dù các mức `2.893` (0.56 s) và `3.858` (0.66 s) đều đạt SLO. Theo quy tắc dừng tại mức đầu tiên vượt SLO, đường `-np 2` không xác định được knee (`knee_rate = null`). Goodput tối đa chỉ đạt **3.290** req/s (tại `3.858`), `ITL p50` tăng lên **10.8–14.1 ms**.
- **`-np 4`:** `p95 TTFT`: `1.929` (0.31 s) → `2.893` (0.41 s) → **`3.858` (0.85 s, ổn định)** → `4.822` (1.56 s, hàng chờ dài ra) → `5.787` (1.96 s, hàng chờ dài ra). **Knee = `3.858` req/s**, goodput tối đa **3.223** req/s, `ITL p50` tăng lên **11.3–21.4 ms**.

**Đánh đổi khi thêm slot:** Trên RTX 4060 Laptop với `Qwen3-0.6B-BF16` và prefix đã cache, 1 slot (`-np 1`) xử lý xong một request rất nhanh (~0.26 s) nên đã khai thác hiệu quả GPU. Việc mở thêm slot (`-np 2`, `-np 4`) khiến nhiều request chia sẻ batch decode đồng thời, làm **ITL p50 chậm đi ~1.4–2.7×** (từ ~8 ms lên 11–21 ms) và **giảm goodput cực đại** (`3.570` → `3.290` → `3.223` req/s). Do đó `-np 1` là lựa chọn tối ưu nhất.

![Knee](../results/sweep.svg)

## Giới hạn

*Người thực hiện chính: Nguyễn Tiến Cường (2A202603425)*

1. **Dùng model nhỏ hơn đề (`Qwen3-0.6B` thay cho `Qwen3-8B`):** Nhóm dùng `--tier smoke` vì không có sẵn file `Qwen3-8B-base.kld` từ giảng viên và để tối ưu dung lượng/thời gian đo. Với `Qwen3-8B`, thời gian prefill/decode sẽ dài hơn nhiều lần nên knee (req/s) sẽ thấp hơn đáng kể và lợi ích của `-np 2` hoặc `-np 4` có thể khác.
2. **Backend Vulkan thay cho CUDA:** Do mạng tải bộ `llama.cpp` CUDA (~750 MB gồm `cudart`) quá chậm, nhóm dùng bản **Windows Vulkan (`b13070`)** trên GPU RTX 4060. Hiệu năng tuyệt đối giữa Vulkan và CUDA có thể chênh lệch, dù xu hướng tương đối (thứ tự prompt, quant ladder, đánh đổi ITL) vẫn giữ nguyên.
3. **Độ nhạy của mẫu nhỏ và nhiễu hệ thống:** Mỗi mức tải ở Bước 4 chỉ có **20 request** (`p95` thực chất là giá trị lớn thứ 19), dẫn đến sự cố spike tại `1.929 req/s` của `-np 2` (`p95 TTFT = 3.86 s` do nhiễu OS/GPU tức thời) làm mất `knee_rate` của đường này. Tương tự, bộ LogiX tiếng Việt chỉ gồm **30 câu** (mỗi câu chiếm 3.33 điểm %), khiến `Q8_0` chỉ kém BF16 đúng 2 câu (20/30 vs 22/30) đã vượt ngưỡng tụt 5 điểm %.
4. **Phạm vi kiểm tra:** Cửa 2 (needle-in-a-haystack ở context dài 16k/32k) chưa được đo trong buổi lab; tập văn bản KLD khá nhỏ (8 chunk × 512 token). Ngoài ra, `pytest` không được cài sẵn trong môi trường Python của máy (tùy chọn theo `requirements.txt`), nên nhóm kiểm tra qua `py_compile` và `python verify.py`.
