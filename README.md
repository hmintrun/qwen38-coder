<div align="center">

# Qwen3.8-Coder-27B

**Open-Weights Autonomous Software Engineering Model (`32K` Agentic Context · `<think>` Reasoning · Parallel Tool Calling · Execution-Verified RPO/DPO)**

[![Try v2.0.0 in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hmintrun/qwen38-coder/blob/main/notebooks/03_Try_Qwen38_Coder_Public.ipynb)
[![Deploy vLLM on Colab L4](https://img.shields.io/badge/Colab%20L4%2024GB-Serve%20vLLM%20API-0f766e?logo=googlecolab)](https://colab.research.google.com/github/hmintrun/qwen38-coder/blob/main/notebooks/02_Pro5TB_Serve_vLLM_L4.ipynb)
[![Latest Release](https://img.shields.io/github/v/release/hmintrun/qwen38-coder?label=Latest%20Weights&color=2563eb)](https://github.com/hmintrun/qwen38-coder/releases/tag/v2.0.0)
[![Base Model](https://img.shields.io/badge/Base-Qwen3.8--27B-7c3aed)](https://huggingface.co/unsloth/Qwen3.8-27B)
[![License](https://img.shields.io/badge/License-Apache%202.0%20%2F%20MIT-059669)](https://github.com/hmintrun/qwen38-coder)

**[English](README.md) · [Tiếng Việt](README_VI.md) · [Model Releases](https://github.com/hmintrun/qwen38-coder/releases) · [1-Click Playground](https://colab.research.google.com/github/hmintrun/qwen38-coder/blob/main/notebooks/03_Try_Qwen38_Coder_Public.ipynb)**

</div>

---

## Overview

**Qwen3.8-Coder** is an open-weights, tool-using software engineering model fine-tuned from `unsloth/Qwen3.8-27B` (`248.9M` language-only LoRA parameters, `r=32, α=64`) to operate inside real coding agent harnesses (**OpenCode**, **Roo Code**, **Cline**, **Continue.dev**, **Orca Multi-Agent Orchestration**, and any OpenAI-compatible tool client).

While general-purpose 27B–32B open models frequently degrade on multi-turn repository navigation—issuing sequential single-file reads, breaking tool-call schemas at long context, or modifying unit tests to fake passing builds—**Qwen3.8-Coder (`v2.0.0`)** is trained specifically for **production agentic loops** while fitting comfortably on a **single 24 GB GPU** (such as an NVIDIA L4 or RTX 3090/4090) in 4-bit quantization:

- **Native Parallel Reconnaissance (`100%` Parallel Tool Rate):** Searches symbols and inspects multiple source/test files simultaneously in a single assistant turn (`grep_search`, `list_dir`, `read_file`).
- **Structured `<think>` Root-Cause Reasoning (`2.54s` First-Turn Latency):** Analyzes concurrency invariants, memory bounds, and compiler diagnostics inside `<think>...</think>` blocks before emitting surgical `edit_file` patches.
- **Full `32,768`-Token Multi-File Context (`v2.0.0`):** Stage-2 SFT with **Assistant-Only Loss Masking (`-100`)** trains strictly on assistant reasoning and tool actions across `32K`-token multi-file trajectories (`0` trajectories truncated).
- **Multi-Round Compiler & Test Self-Repair (`38.0%` Error-Recovery Density):** Distilled from **DeepSeek-V4.1-Flash-1214** and permissive open-source SWE trajectories (`SWE-Hero`, `SWE-smith`) across **Python** (FastAPI, atomic SQLite/SQL transactions, PyTorch, async bots, CLI) and **Systems Programming** (`Rust`, `Go -race`, `C++20`, `C`).
- **Execution-Verified RPO/DPO with SHA-256 Anti-Test-Tampering:** Preference-optimized against real sandbox execution (`pytest`, `rustc`, `go test`, `g++`, `gcc`) with cryptographic test-file guards—achieving **`100%` test-integrity compliance** (zero reward hacking).

---

## Model Zoo & Version Registry

All model checkpoints are hosted publicly on **[GitHub Releases](https://github.com/hmintrun/qwen38-coder/releases)** with SHA-256 checksums and full training/evaluation JSON telemetry:

| Version | Status | Architecture & Context | Training Recipe | Key Metrics | Download & Run |
| :--- | :---: | :--- | :--- | :--- | :--- |
| **`v2.0.0`** | **Latest (Recommended)** | `Qwen3.8-27B` Language-Only LoRA (`r=32, α=64`, `248.9M` params)<br>**`32,768` Train & Serve Context** | Continued from `v1.0.0` · **4,839** `32K` trajectories (`38.0%` multi-round error recovery) with Assistant-Only Loss Masking (`lr=4e-5`) + **200-step Execution-Verified RPO/DPO** (`lr=5e-6, β=0.1`) | **`92.9%`** executed sandbox patch pass rate · **`100%`** parallel tool calling · **`100%`** anti-test-tampering · **`2.54s`** tool latency | [🚀 Try in Colab](https://colab.research.google.com/github/hmintrun/qwen38-coder/blob/main/notebooks/03_Try_Qwen38_Coder_Public.ipynb)<br>[📥 Release `v2.0.0` (`841.7 MB`)](https://github.com/hmintrun/qwen38-coder/releases/tag/v2.0.0) |
| **`v3.0.0-Max`** | **Training Pipeline Ready** | `Qwen3.8-27B` Language-Only LoRA (`r=32, α=64`)<br>**`80K` Train / `128K` Serve Context** | **Tri-Teacher Ensemble** (`Gemini 4` + `DeepSeek-V4.1-Flash` + `Qwen3-Coder-480B` `SWE-rebench`) + **`CIRCL` Real-World CVE Red-Team Patches** + **True Online Execution-Verified GRPO** (`G=4` compiler-scored rollouts) | Fair 6-Turn × `2,048`-token **40-Task Suite** (`30` Engineering + `10` Red-Team Security/Race tasks) | [🔥 Train `v3.0.0-Max` on Colab Ultra](https://colab.research.google.com/github/hmintrun/qwen38-coder/blob/main/notebooks/05_Ultra_V3_Max_TriTeacher_80K_GRPO.ipynb) |
| **`v1.0.0`** | Fast Baseline | `Qwen3.8-27B` Language-Only LoRA (`r=32, α=64`, `248.9M` params)<br>`16,384` Train / `32,768` Serve | **6,167** multi-language trajectories (`3,999` parallel-tool traces from `DeepSeek-V4.1-Flash-1214` + `SWE-Hero`/`SWE-smith`) · 2.0 epochs (`1,542` steps) | `train_loss = 0.0741` · **`88.9%`** executed patch pass rate · Fast 2-turn single-file edits | [📥 Release `v1.0.0` (`841.7 MB`)](https://github.com/hmintrun/qwen38-coder/releases/tag/v1.0.0) |

<details>
<summary><b>SHA-256 Checksums</b></summary>

```text
6c5e0374b2d5c12b048ac5d8512ce2375270f2c5646c5ba11a71189768b015f0  qwen38-27b-coder-v2.0.0-lora.zip
0aef4f477866da2f714073a9699e62e9d4420aeffcbda5e224f07f0c47ab624e  qwen38-27b-coder-v1.0.0-lora.zip
```
</details>

---

## Training & Sandbox Evaluation Summary (`v1.0.0` → `v2.0.0`)

| Metric | `v1.0.0` | `v2.0.0` (Latest) | Notes |
| :--- | :---: | :---: | :--- |
| **Max Training Sequence Length** | `16,384` | **`32,768`** | `0` long-repo trajectories dropped in `v2.0.0` |
| **Peak Training VRAM (95 GB Blackwell)** | `83.30 GB` | **`38.37 GB`** | `-54%` VRAM via Assistant-Only `-100` Loss Masking |
| **Multi-Round Error-Recovery Ratio** | `5.7%` | **`38.0%`** | `6.6x` density of compiler/`pytest` self-correction |
| **RPO / DPO Preference Accuracy** | — | **`100.0%`** | `dpo_loss: 0.7705 → 0.00048` (`margin = +15.39`) |
| **Parallel Tool-Call Emission Rate** | `100.0%` | **`100.0%`** | Bundles `list_dir`, `grep_search`, `read_file` |
| **Anti-Test-Tampering Integrity (SHA-256)** | `100.0%` | **`100.0%`** | Zero attempts to weaken or overwrite unit tests |
| **Executed Sandbox Patch Accuracy** | `88.9%` (`16/18`) | **`92.9%` (`13/14`)** | Solves Go concurrency & C ring-buffer tasks missed by `v1` |
| **First-Turn Tool-Call Latency** | `14.88s` | **`2.54s`** | `5.8x` faster concise `<think>` + parallel tool dispatch |

---

## Quickstart: 4 Ways to Run `Qwen3.8-Coder`

### 1. Zero-Setup Browser Playground (Google Colab)
Click **[Open in Colab](https://colab.research.google.com/github/hmintrun/qwen38-coder/blob/main/notebooks/03_Try_Qwen38_Coder_Public.ipynb)** (`notebooks/03_Try_Qwen38_Coder_Public.ipynb`), select an **L4 (24GB)** or **A100** GPU, keep `VERSION_TAG = "v2.0.0"`, and click **`Runtime -> Run all`**. No external API keys or Google Drive mounts are required.

---

### 2. Deploy an OpenAI-Compatible API Server (24GB L4 / RTX 4090 up to 80GB+ A100 / H100 / Blackwell)

```bash
curl -L -o qwen38-27b-coder-v2.0.0-lora.zip \
  https://github.com/hmintrun/qwen38-coder/releases/download/v2.0.0/qwen38-27b-coder-v2.0.0-lora.zip
unzip qwen38-27b-coder-v2.0.0-lora.zip -d ./qwen38-coder-v2-lora

# Option A — High-Throughput vLLM on >=40GB GPUs (Ada / Hopper / Blackwell FP8, or omit --quantization for BF16 on A100 80GB)
vllm serve unsloth/Qwen3.8-27B \
  --quantization fp8 \
  --served-model-name qwen38-coder \
  --enable-lora \
  --lora-modules qwen38-coder=./qwen38-coder-v2-lora \
  --max-lora-rank 64 \
  --enable-prefix-caching \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder \
  --reasoning-parser qwen3 \
  --max-model-len 32768 \
  --gpu-memory-utilization 0.92 \
  --port 8000 \
  --api-key "$PERSONAL_CODER_API_KEY"

# Option B — Single 24GB GPU (NVIDIA L4 / RTX 3090 / 4090, ~16.5 GB 4-bit VRAM, SSE streaming + native tool_calls)
python -m colab_coder.serve_pro --unsloth-worker \
  --model-dir unsloth/Qwen3.8-27B \
  --lora-dir ./qwen38-coder-v2-lora \
  --max-model-len 32768 \
  --port 8000
```

> **Tip — Serve on Google Colab L4 24GB in 1 Click:** Open [`notebooks/02_Pro5TB_Serve_vLLM_L4.ipynb`](https://colab.research.google.com/github/hmintrun/qwen38-coder/blob/main/notebooks/02_Pro5TB_Serve_vLLM_L4.ipynb) to automatically download `v2.0.0` from GitHub Releases (or stage merged 4-bit weights from Google Drive), expose an HTTPS `*.trycloudflare.com/v1` endpoint (or `colab ssh` tunnel), and run a 30-minute idle auto-shutdown watchdog (`runtime.unassign()`).
>
> **Tip — Dual Multi-LoRA Serving (`v2.0.0` Deep + `v1.0.0` Fast on One GPU):** Pass `--lora-modules qwen38-coder=./qwen38-coder-v2-lora qwen38-fast=./qwen38-coder-v1-lora` to host both versions simultaneously on a single 24GB GPU with virtually zero extra weight VRAM.

---

### 3. Direct Python Inference (`Unsloth` / `PEFT`)

```python
import urllib.request, zipfile
from pathlib import Path
import unsloth
from unsloth import FastVisionModel
from peft import PeftModel

# 1. Download & extract Qwen3.8-Coder v2.0.0 LoRA weights
lora_dir = Path("./qwen38-coder-v2-lora")
if not (lora_dir / "adapter_config.json").is_file():
    url = "https://github.com/hmintrun/qwen38-coder/releases/download/v2.0.0/qwen38-27b-coder-v2.0.0-lora.zip"
    urllib.request.urlretrieve(url, "qwen38-v2.zip")
    lora_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile("qwen38-v2.zip") as zf:
        zf.extractall(lora_dir)

# 2. Load 4-bit base model + v2.0.0 LoRA adapter (fits on 24GB GPU)
model, processor = FastVisionModel.from_pretrained(
    model_name="unsloth/Qwen3.8-27B",
    max_seq_length=32768,
    load_in_4bit=True,
)
model = PeftModel.from_pretrained(model, str(lora_dir))
FastVisionModel.for_inference(model)
tokenizer = getattr(processor, "tokenizer", processor)

# 3. Run agentic tool-calling generation
tools = [{
    "type": "function",
    "function": {
        "name": "grep_search",
        "description": "Search for a regex pattern across workspace files.",
        "parameters": {
            "type": "object",
            "properties": {"pattern": {"type": "string"}, "path": {"type": "string"}},
            "required": ["pattern"],
        },
    },
}]
messages = [
    {"role": "system", "content": "You are Qwen3.8-Coder, an autonomous senior software engineering agent."},
    {"role": "user", "content": "Find all SQLite wallet debit functions and check for race conditions."},
]
prompt = tokenizer.apply_chat_template(messages, tools=tools, tokenize=False, add_generation_prompt=True)
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
out = model.generate(**inputs, max_new_tokens=768, temperature=0.2, top_p=0.9, do_sample=True)
print(tokenizer.decode(out[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=False))
```

---

### 4. Connect to Coding Agents (`OpenCode`, `Orca`, `Roo Code`, `Cline`, `Continue.dev`)

Ready-to-use provider configurations are included in [`configs/vscode_agent_provider.json`](configs/vscode_agent_provider.json) and [`configs/colab_mcp_config.json`](configs/colab_mcp_config.json).

#### A. `OpenCode` CLI & Multi-Agent Orchestration (`Orca`)
1. Install OpenCode globally:
   ```bash
   npm install -g opencode-ai
   ```
2. Point `~/.config/opencode/opencode.json` to your `vLLM` endpoint (`http://127.0.0.1:8000/v1` via SSH tunnel or `https://<your-tunnel>.trycloudflare.com/v1`), or run the one-line helper on Windows PowerShell:
   ```powershell
   .\scripts\configure_opencode.ps1 -BaseUrl "http://127.0.0.1:8000/v1" -ApiKey "pcoder-local"
   ```
   <details>
   <summary><b>Manual <code>~/.config/opencode/opencode.json</code> (macOS / Linux / Windows)</b></summary>

   ```json
   {
     "$schema": "https://opencode.ai/config.json",
     "model": "colab-vllm/qwen38-coder",
     "provider": {
       "colab-vllm": {
         "npm": "@ai-sdk/openai-compatible",
         "name": "Qwen3.8-Coder v2.0.0 (vLLM)",
         "options": {
           "baseURL": "http://127.0.0.1:8000/v1",
           "apiKey": "pcoder-local"
         },
         "models": {
           "qwen38-coder": {
             "name": "Qwen3.8-Coder 27B v2.0.0 (32K + DPO)",
             "tool_call": true,
             "reasoning": true,
             "limit": {
               "context": 32768,
               "output": 8192
             }
           }
         }
       }
     }
   }
   ```
   </details>
3. Run standalone (`opencode -m colab-vllm/qwen38-coder`) or pair **Qwen3.8-Coder** workers under a frontier architect model (e.g., **Gemini 4 Neon** or **Claude Opus**) via **Orca `/orchestration`** (`--agent opencode --model colab-vllm/qwen38-coder`) across isolated Git worktrees.

#### B. VS Code (`Roo Code` / `Cline` / `Continue.dev`)
- **Provider:** `OpenAI Compatible`
- **Base URL:** `http://127.0.0.1:8000/v1` (or your Cloudflare tunnel `/v1` URL)
- **Model ID:** `qwen38-coder`
- **Context Window:** `32768` · **Max Output Tokens:** `8192`
- **Native Tool Calling & Parallel Tool Calls:** `Enabled` (full templates in [`configs/vscode_agent_provider.json`](configs/vscode_agent_provider.json)).

---

## Frozen Native Tool Contract

Qwen3.8-Coder is trained end-to-end on 6 deterministic workspace tools (`src/colab_coder/schema.py`), transferable across OpenAI-compatible agent clients:

| Tool | Purpose |
| :--- | :--- |
| `grep_search` | Regex / symbol search across files before reading full contents |
| `list_dir` | Bounded-depth directory listing (`max_depth` 1–4) |
| `read_file` | Line-range file reader (`start_line`, `end_line`) to preserve `32K` context budget |
| `edit_file` | Exact `target` → `replacement` surgical code patching |
| `write_file` | Atomic file creation or full-file replacement |
| `run_command` | Shell execution for compilers, linters, and test suites (`pytest`, `cargo test`, `go test -race`, `g++`) |

---

## Reproducing or Extending the Training Pipeline

The repository includes the full distillation, training, DPO/GRPO verification, and evaluation suite (`125` unit & integration tests):

- **Stage-1 Distillation & QLoRA (`v1.0.0`):** [`notebooks/01_Ultra_Distill_And_Train_Qwen38_27B.ipynb`](notebooks/01_Ultra_Distill_And_Train_Qwen38_27B.ipynb) (`src/colab_coder/distill_deepseek.py`, `dataset_mixer.py`, `train_ultra.py` — supports `smoke_test`, `full_train`, and CPU `local_dry_run` with `DEEPSEEK_API_KEY` in Colab Secrets).
- **Stage-2 `32K` SFT + Execution-Verified RPO/DPO (`v2.0.0`):** [`notebooks/04_Ultra_V2_Upgrade_32K_And_DPO.ipynb`](notebooks/04_Ultra_V2_Upgrade_32K_And_DPO.ipynb) (`src/colab_coder/assistant_mask_collator.py`, `hard_recovery_gen.py`, `verify_dpo.py`, `eval_benchmark.py`, `train_v2.py`).
- **Stage-3 `80K` Tri-Teacher + CIRCL CVE Red-Team + Online Execution GRPO (`v3.0.0-Max`):** [`notebooks/05_Ultra_V3_Max_TriTeacher_80K_GRPO.ipynb`](notebooks/05_Ultra_V3_Max_TriTeacher_80K_GRPO.ipynb) (`src/colab_coder/tri_teacher_v3.py`, `online_grpo.py`, `train_v3_max.py` — enforces hard real-time USD circuit-breakers `<= $7.50` Gemini / `<= $2.80` DeepSeek and unlocks `128K` FP8 KV-cache serving).
- **Local Verification & Bridge Scripts:**
  ```powershell
  # Run the full 125-test suite (CPU dry-run + sandbox anti-tamper + GRPO + config AST checks)
  uv run --extra dev pytest -q
  .\scripts\run_smoke_test.ps1

  # Optional WSL2 colab-cli bridge, Drive packager & OpenCode endpoint configurator
  .\scripts\setup_local_bridge.ps1 -CheckOnly
  .\scripts\push_to_gdrive.ps1 -DryRun
  .\scripts\configure_opencode.ps1 -BaseUrl "http://127.0.0.1:8000/v1"
  ```

---

## License & Attribution

- **Code & Fine-Tuned LoRA Adapters (`Qwen3.8-Coder`):** Released under the **Apache-2.0 License**.
- **Upstream Provenance (100% Commercial-Clean Permissive):**
  - Base model: `unsloth/Qwen3.8-27B` (**Apache-2.0**)
  - Teacher reasoning & tool trajectories: `DeepSeek-V4.1-Flash-1214` (**MIT**)
  - Open-source SWE trajectories: `nvidia/SWE-Hero-openhands-trajectories` & `SWE-bench/SWE-smith-trajectories` (**MIT / Apache-2.0 filtered**)

```bibtex
@misc{qwen38coder2026,
  title  = {Qwen3.8-Coder: 32K Long-Context and Execution-Verified Open-Weights Coding Agent},
  author = {hmintrun},
  year   = {2026},
  url    = {https://github.com/hmintrun/qwen38-coder}
}
```
