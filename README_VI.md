# Qwen3.8-Coder (`ColabCoder`) — Hướng dẫn Tiếng Việt (`v2.0.0` & `v1.0.0`)

**[🇬🇧 English Model Card](README.md) · [📦 Tải Model (GitHub Releases)](https://github.com/hmintrun/qwen38-coder/releases) · [🚀 Chạy Thử 1-Click Trên Colab](https://colab.research.google.com/github/hmintrun/qwen38-coder/blob/main/notebooks/03_Try_Qwen38_Coder_Public.ipynb)**

Hệ thống huấn luyện (`32K` Stage-2 QLoRA SFT + Execution-Verified RPO/DPO) và Vận hành mô hình Coding Agent mã nguồn mở **`Qwen3.8-Coder`** (tinh chỉnh từ phôi `unsloth/Qwen3.8-27B` chưng cất từ `DeepSeek-V4.1-Flash-1214`), chuyên sâu **Python (FastAPI, SQLite/Postgres, PyTorch, Bot, CLI)** và **Systems (`Rust`, `Go`, `C++20`, `C`)** chạy gọn trên một máy / GPU **`L4 24GB`**.

---

## 📦 Các Phiên Bản Đã Phát Hành

- **`v3.0.0-Max` (Pipeline Tam Đại Sư Phụ + Online GRPO — Sẵn sàng train):** Kết hợp 3 hệ tư duy **`Gemini 4` (`<=$7.50`) + `DeepSeek-V4.1-Flash` (`<=$2.80`) + `Qwen3-Coder-480B` (`SWE-rebench`)** cùng kho lỗ hổng bảo mật thật **`CIRCL CVE`**, mở trần **`80K` Train / `128K` Serve** và vòng lặp học tăng cường **True Online Execution GRPO** (`G=4` lời giải chấm bằng compiler thật). ([🔥 Mở Colab Ultra Train `v3.0.0-Max`](https://colab.research.google.com/github/hmintrun/qwen38-coder/blob/main/notebooks/05_Ultra_V3_Max_TriTeacher_80K_GRPO.ipynb)).
- **`v2.0.0` (Latest — Khuyên dùng):** Mở trần huấn luyện **`32.768` tokens** (Assistant-Only Loss Masking chỉ tốn `38.37 GB` VRAM khi train), `38.0%` mẫu tự gỡ lỗi nhiều vòng + `200` bước **Execution-Verified RPO/DPO** khóa SHA-256 chống gian lận sửa test. Đạt **`92.9%`** độ chính xác bản vá thực thi và phản hồi gọi tool song song trong **`2.54s`**. ([Tải Release `v2.0.0`](https://github.com/hmintrun/qwen38-coder/releases/tag/v2.0.0)).
- **`v1.0.0` (Fast Baseline):** Phôi `16K` train / `32K` serve, phản xạ sửa nhanh 1–2 lượt cho file đơn lẻ. ([Tải Release `v1.0.0`](https://github.com/hmintrun/qwen38-coder/releases/tag/v1.0.0)).

---

## ⚡ Cách Sử Dụng Nhanh & Đấu Nối `Orca /orchestration` (`OpenCode`)

1. **Bật Server `vLLM` (`v2.0.0`) trên Google Colab (`L4 24GB` / `A100` / `G4`):**
   - Mở [`notebooks/02_Pro5TB_Serve_vLLM_L4.ipynb`](https://colab.research.google.com/github/hmintrun/qwen38-coder/blob/main/notebooks/02_Pro5TB_Serve_vLLM_L4.ipynb) → chọn GPU `L4` → `Run all` (tự động ưu tiên nạp `v2.0.0` trên Drive hoặc tự tải `v2.0.0` từ GitHub Releases, xuất link `https://*.trycloudflare.com/v1` + khóa `PERSONAL_CODER_API_KEY`, và tự gọi `runtime.unassign()` khi rảnh 30 phút).
2. **Cập nhật địa chỉ Server cho `OpenCode` (dùng với Orca `/orchestration`) hoặc VS Code:**
   ```powershell
   # Cập nhật nhanh URL Cloudflare Tunnel (hoặc http://127.0.0.1:8000/v1 nếu nối colab ssh)
   .\scripts\configure_opencode.ps1 -BaseUrl "https://<ten-tunnel>.trycloudflare.com/v1" -ApiKey "<PERSONAL_CODER_API_KEY>"
   ```
   - Trong **Orca**, chọn **`Gemini 4 Neon`** làm điều phối và gọi `/orchestration` giao việc cho worker `opencode` (`--model colab-vllm/qwen38-coder`).
   - Trong **VS Code (`Roo Code` / `Cline` / `Continue.dev`)**, dùng cấu hình sẵn trong [`configs/vscode_agent_provider.json`](configs/vscode_agent_provider.json).
3. **Các tiện ích huấn luyện & kiểm thử (`DEEPSEEK_API_KEY`, `smoke_test`, `full_train`):**
   - [`notebooks/01_Ultra_Distill_And_Train_Qwen38_27B.ipynb`](notebooks/01_Ultra_Distill_And_Train_Qwen38_27B.ipynb) & [`notebooks/04_Ultra_V2_Upgrade_32K_And_DPO.ipynb`](notebooks/04_Ultra_V2_Upgrade_32K_And_DPO.ipynb).
   - Lệnh PowerShell: `.\scripts\setup_local_bridge.ps1 -CheckOnly`, `.\scripts\push_to_gdrive.ps1 -DryRun`, `.\scripts\run_smoke_test.ps1`.
