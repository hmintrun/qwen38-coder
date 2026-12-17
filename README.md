# Qwen3.8-Coder (`ColabCoder`) — Autonomous Coding Agent (`Qwen3.8-27B` ← `DeepSeek-V4.1-Flash-1214`)

[![Try in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hmintrun/qwen38-coder/blob/main/notebooks/03_Try_Qwen38_Coder_Public.ipynb)
[![Train V2 32K + DPO](https://img.shields.io/badge/Colab%20Ultra-Train%20v2.0.0%20(32K%20%2B%20DPO)-f97316?logo=googlecolab)](https://colab.research.google.com/github/hmintrun/qwen38-coder/blob/main/notebooks/04_Ultra_V2_Upgrade_32K_And_DPO.ipynb)
[![Releases](https://img.shields.io/github/v/release/hmintrun/qwen38-coder?label=Model%20Release&color=2563eb)](https://github.com/hmintrun/qwen38-coder/releases)
[![License](https://img.shields.io/badge/License-Apache%202.0%20%2F%20MIT-0d9488)](https://github.com/hmintrun/qwen38-coder)

Hệ thống huấn luyện (Distillation, `32K` Stage-2 QLoRA SFT & Execution-Verified RPO/DPO) và Vận hành phục vụ mô hình Coding Agent cá nhân **`Qwen3.8-Coder`** (tinh chỉnh từ phôi `unsloth/Qwen3.8-27B`), chuyên sâu **Python (AI/PyTorch, FastAPI, SQL, CLI)** và **Systems Programming (`Rust`, `C`, `C++`, `Go`)** với kỹ năng **suy luận `<think>`**, **gọi song song nhiều công cụ (Parallel Tool Calling)** và **tự đọc lỗi compiler/test để tự vá lỗi nhiều vòng**.

---

## 📦 Bảng Theo Dõi Các Phiên Bản Mô Hình (Model Version Registry)

Tất cả trọng số từng phiên bản đều được lưu trữ công khai tại mục **[GitHub Releases](https://github.com/hmintrun/qwen38-coder/releases)** để bạn và bạn bè tải về hoặc mở dùng thử 1-click trên Google Colab:

| Phiên bản | Ngày phát hành | Phôi & Cấu hình LoRA | Dữ liệu & Huấn luyện | Kết quả (`train_loss` / Kiểm định) | Dùng thử & Huấn luyện |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`v1.0.0`** *(Latest Release)* | `2026-12-17` | `unsloth/Qwen3.8-27B`<br>LoRA `r=32, α=64` (`248.9M` params, language-only, `16K` train / `32K` serve) | **6.167** trajectories (`Python 2.966`, `Go 801`, `Rust 800`, `C++ 800`, `C 800`) · **3.999** mẫu Parallel Tool Calls từ `DeepSeek-V4.1-Flash-1214` + `SWE-Hero`/`SWE-smith` · **2.0 epochs (`1.542` steps)** trên RTX PRO 6000 Blackwell 96GB | `train_loss = 0.0741`<br>Pass bài kiểm định 3-way Parallel Tool Call (Rust + Python) trong `14.88s` | [🚀 Mở Colab Dùng Thử](https://colab.research.google.com/github/hmintrun/qwen38-coder/blob/main/notebooks/03_Try_Qwen38_Coder_Public.ipynb)<br>[📥 Tải Release `v1.0.0`](https://github.com/hmintrun/qwen38-coder/releases/tag/v1.0.0) |
| **`v2.0.0`** *(Pipeline Ready)* | `2026-12-17` | Tiếp nối LoRA từ `v1.0.0` · **Assistant-Only Loss Masking (`-100`)** mở trần **`32.768` tokens** + **Precomputed-Ref RPO/DPO** | Phục hồi kho repo dài (`16K–32K` tokens) từ V1 + nâng mật độ tự gỡ lỗi đa vòng (`error_recovery`) lên **`>= 38%`** + **240** cặp RPO/DPO kiểm chứng bằng compiler/`pytest` thật kèm khóa **SHA-256** chống gian lận sửa test | Tự động chạy bộ **30-Task Benchmark** (`15 Python + 15 Rust/Go/C++20/C`) đối đầu trực tiếp `v1.0.0` vs `v2.0.0` & đóng gói `qwen38-27b-coder-v2.0.0-lora.zip` | [🔥 Mở Colab Ultra Train `v2.0.0`](https://colab.research.google.com/github/hmintrun/qwen38-coder/blob/main/notebooks/04_Ultra_V2_Upgrade_32K_And_DPO.ipynb) |

---

## 🔥 Hướng dẫn Nâng Cấp Lên `v2.0.0` (`32K` Context + Execution-Verified RPO/DPO)

Nếu bạn có **Colab Ultra (`G4 96GB` / `A100 80GB` / `A100 40GB` / `H100`)**, chỉ cần 1 cú click để nâng cấp thẳng từ `v1.0.0` lên `v2.0.0`:

1. Bấm mở **[`notebooks/04_Ultra_V2_Upgrade_32K_And_DPO.ipynb`](https://colab.research.google.com/github/hmintrun/qwen38-coder/blob/main/notebooks/04_Ultra_V2_Upgrade_32K_And_DPO.ipynb)** trên Google Colab.
2. Chọn GPU **`G4 (RTX PRO 6000 Blackwell 96GB)`** hoặc **`A100` / `H100`** (bật *Background execution*) và bật khóa `DEEPSEEK_API_KEY` trong mục 🔑 *Secrets*.
3. Bấm **`Runtime -> Run all`**:
   - Notebook tự kéo mã nguồn mới nhất từ GitHub, nạp trọng số `v1.0.0` từ Google Drive (hoặc tự tải từ GitHub Release `v1.0.0`), phục hồi toàn bộ quỹ đạo sửa repo dài `16K–32K`, chạy **Phase 2 (`32K` Stage-2 SFT)** nối tiếp **Phase 3 (Execution-Verified RPO/DPO)**, in bảng chấm điểm đối đầu `v1.0.0` vs `v2.0.0` trên 30 bài toán, đóng gói sẵn `MyDrive/ColabCoder/models_v2/qwen38-27b-coder-v2.0.0-lora.zip` và tự động gọi `runtime.unassign()` để không tốn CCU.

---

## ⚡ Cách Bạn Bè Dùng Thử Ngay Trong 1 Phút

### Cách 1: Chạy thử trực tiếp trên Google Colab (Không cần cài đặt)
1. Bấm nút **[Open in Colab](https://colab.research.google.com/github/hmintrun/qwen38-coder/blob/main/notebooks/03_Try_Qwen38_Coder_Public.ipynb)** (`notebooks/03_Try_Qwen38_Coder_Public.ipynb`).
2. Chọn GPU **`L4 (24GB)`** (hoặc `A100` / `G4`), chọn `VERSION_TAG = "v1.0.0"` (hoặc `"v2.0.0"` sau khi phát hành) và bấm **`Runtime -> Run all`**.
3. Notebook tự tải gói trọng số LoRA (~950 MB) từ GitHub Releases và chạy thử tác vụ Coding Agent ngay trên trình duyệt.

### Cách 2: Bật Server `vLLM` nối vào VS Code (`Roo Code` / `Cline` / `Continue` / `OpenCode`)
Khi có GPU 24GB+ (ví dụ **Google AI Pro 5TB — GPU L4 24GB**, hoặc chạy song song 4–6 worker với `--enable-prefix-caching --kv-cache-dtype fp8` trên `A100` / `G4`):
1. Tải và giải nén gói LoRA từ [GitHub Releases](https://github.com/hmintrun/qwen38-coder/releases) (hoặc mở [`notebooks/02_Pro5TB_Serve_vLLM_L4.ipynb`](https://colab.research.google.com/github/hmintrun/qwen38-coder/blob/main/notebooks/02_Pro5TB_Serve_vLLM_L4.ipynb)).
2. Chạy server OpenAI-compatible với bộ parser gọi tool gốc của dòng Qwen3.8:
   ```bash
   vllm serve unsloth/Qwen3.8-27B \
     --quantization bitsandbytes \
     --load-format bitsandbytes \
     --served-model-name qwen38-coder \
     --enable-lora \
     --lora-modules qwen38-coder=./qwen38-27b-coder-v1.0.0-lora \
     --max-lora-rank 64 \
     --enable-prefix-caching \
     --enable-auto-tool-choice \
     --tool-call-parser qwen3_coder \
     --reasoning-parser qwen3 \
     --max-model-len 32768 \
     --gpu-memory-utilization 0.92 \
     --port 8000 \
     --api-key "$PERSONAL_CODER_API_KEY"
   ```
3. Nối mạng về máy cá nhân qua `colab ssh` (WSL2 Bridge) hoặc Cloudflare Tunnel:
   ```powershell
   wsl -d Ubuntu -- ~/.local/bin/colab login
   wsl -d Ubuntu -- ~/.local/bin/colab ssh -- -L 8000:127.0.0.1:8000
   ```
4. Dán cấu hình có sẵn trong [`configs/vscode_agent_provider.json`](configs/vscode_agent_provider.json) (`modelId: "qwen38-coder"`, `contextWindow: 32768`, `supportsNativeTools: true`, `parallelToolCalls: true`) vào **Roo Code / Cline / Continue.dev / OpenCode** (hoặc nạp [`configs/colab_mcp_config.json`](configs/colab_mcp_config.json) nếu dùng MCP).

---

## 🛠️ Quy trình Tự Huấn luyện Từ Đầu (`v1.0.0`) & Tiện Ích Máy Local

1. **Khai báo khóa bí mật trên Colab Secrets (🔑):** Thêm `DEEPSEEK_API_KEY` (bật *Notebook access*) để sinh quỹ đạo suy luận từ `DeepSeek-V4.1-Flash-1214` (`deepseek-flash`), kết hợp kho mở sạch bản quyền (`nvidia/SWE-Hero-openhands-trajectories` & `SWE-bench/SWE-smith-trajectories`) cho **Python, C, C++, Rust, Go** qua 6 công cụ chuẩn (`grep_search`, `list_dir`, `read_file`, `edit_file`, `write_file`, `run_command`).
2. **Huấn luyện phôi nền với [`notebooks/01_Ultra_Distill_And_Train_Qwen38_27B.ipynb`](notebooks/01_Ultra_Distill_And_Train_Qwen38_27B.ipynb):**
   - Chạy kiểm thử nhanh `RUN_MODE = "smoke_test"` trước khi chuyển sang `RUN_MODE = "full_train"`.
   - Lưu checkpoint tự động mỗi 50 bước vào `/content/drive/MyDrive/ColabCoder` và tự động gọi `runtime.unassign()` trong khối `finally` ngay khi hoàn tất để bảo vệ quỹ Compute Units (CCU).
3. **Bộ lệnh tiện ích trên máy Local (Windows PowerShell 5.1+):**
   ```powershell
   # Kiểm tra / cài đặt cầu nối WSL2 + uv + google-colab-cli
   .\scripts\setup_local_bridge.ps1 -CheckOnly
   .\scripts\setup_local_bridge.ps1 -WslDistro Ubuntu

   # Đóng gói mã nguồn sạch và đồng bộ lên Google Drive
   .\scripts\push_to_gdrive.ps1 -DryRun
   .\scripts\push_to_gdrive.ps1 -DriveFolderName ColabCoder

   # Theo dõi tiến độ train từ xa qua Google Drive & chạy bộ kiểm thử tự động
   .\scripts\check_colab_status.ps1
   .\scripts\run_smoke_test.ps1
   ```
