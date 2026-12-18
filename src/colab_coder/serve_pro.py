"""Serve the trained Qwen3.8-27B coder with vLLM on Colab Pro (L4 24GB, 5TB Drive).

Building blocks used by ``notebooks/02_Pro5TB_Serve_vLLM_L4.ipynb``:

* :func:`stage_model_from_drive` - incremental Drive FUSE -> local NVMe copy (vLLM loads
  weights far faster from ``/content`` than from the Drive mount).
* :func:`build_vllm_serve_command` - OpenAI-compatible ``vllm serve`` command with Qwen3
  tool-call + reasoning parsers and optional LoRA adapter.
* :class:`IdleShutdownWatchdog` - unassigns the Colab runtime after N idle minutes so the
  monthly Pro compute-unit quota is not burned by a forgotten server.
"""

from __future__ import annotations

import argparse
import http.server
import json
import logging
import os
import re
import secrets
import shutil
import socketserver
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

from colab_coder.schema import MAX_SEQ_LENGTH_DEFAULT, SERVED_MODEL_NAME
from colab_coder.verify_dpo import parse_tool_calls_from_text

logger = logging.getLogger("colab_coder.serve_pro")

LOCAL_MODEL_DIR_DEFAULT = "/content/local_model"
SERVING_MANIFEST_RELPATH = Path("models") / "serving_manifest.json"
_COPY_CHUNK = 16 * 1024 * 1024


# --------------------------------------------------------------------------------------
# Model staging
# --------------------------------------------------------------------------------------
def _copy_one(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".partial")
    with src.open("rb") as fin, tmp.open("wb") as fout:
        shutil.copyfileobj(fin, fout, length=_COPY_CHUNK)
    shutil.copystat(src, tmp)
    tmp.replace(dst)


def stage_model_from_drive(
    drive_model_dir: Path | str,
    local_nvme_dir: Path | str = LOCAL_MODEL_DIR_DEFAULT,
    max_workers: int = 8,
) -> Path:
    """Incrementally copy a model directory from Google Drive to local NVMe.

    Files whose destination already exists with the same size are skipped, so re-running the
    cell after a runtime restart only copies what is missing. Copies run in parallel threads
    (Drive FUSE throughput scales with concurrent reads) and land atomically via ``.partial``.
    """
    src_root = Path(drive_model_dir)
    dst_root = Path(local_nvme_dir)
    if not src_root.is_dir():
        raise FileNotFoundError(f"Model directory not found on Drive: {src_root}")
    dst_root.mkdir(parents=True, exist_ok=True)

    pending: list[tuple[Path, Path]] = []
    skipped = 0
    for src in sorted(p for p in src_root.rglob("*") if p.is_file()):
        dst = dst_root / src.relative_to(src_root)
        if dst.is_file() and dst.stat().st_size == src.stat().st_size:
            skipped += 1
            continue
        pending.append((src, dst))

    if pending:
        with ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
            list(pool.map(lambda pair: _copy_one(*pair), pending))
    logger.info("Staged %s -> %s (copied=%d, skipped=%d)", src_root, dst_root, len(pending), skipped)
    return dst_root


def load_serving_manifest(drive_root: Path | str) -> dict[str, Any] | None:
    """Read ``models/serving_manifest.json`` written by ``train_ultra`` full_train, if any."""
    path = Path(drive_root) / SERVING_MANIFEST_RELPATH
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def select_serving_strategy(vram_gb: float, gpu_name: str = "") -> dict[str, Any]:
    """Pick the optimal serving engine & quantization for 2026 vLLM (which dropped bitsandbytes).

    * ``< 38 GB`` (e.g. Colab Pro **L4 24GB**, RTX 3090/4090): uses ``unsloth_4bit`` OpenAI server
      (~16.5 GB VRAM at 32K context), because 27B in FP8/INT8 needs ~28 GB (> 24 GB) and modern
      vLLM removed ``--quantization bitsandbytes``.
    * ``>= 38 GB`` on Ada/Hopper/Blackwell (**G4 RTX PRO 6000 96GB**, **H100 80GB**, **L40S 48GB**):
      uses ``vllm`` with native hardware ``--quantization fp8`` on base + LoRA.
    * ``>= 64 GB`` on Ampere (**A100 80GB**): uses ``vllm`` native ``bfloat16`` (``quantization=None``).
    * ``38..64 GB`` on Ampere (**A100 40GB**): uses ``vllm`` ``int8_per_channel_weight_only``.
    """
    low_name = (gpu_name or "").lower()
    if vram_gb < 38.0:
        return {"engine": "unsloth_4bit", "quantization": None}
    if any(tag in low_name for tag in ("blackwell", "rtx pro 6000", "h100", "h200", "l40", "ada", "4090", "5090")):
        return {"engine": "vllm", "quantization": "fp8"}
    if vram_gb >= 64.0:
        return {"engine": "vllm", "quantization": None}
    return {"engine": "vllm", "quantization": "int8_per_channel_weight_only"}


def recommended_max_model_len(vram_gb: float, gpu_name: str = "") -> int:
    """Return optimal ``--max-model-len`` by GPU VRAM (128K on G4 96GB, 64K on 80GB, 32K on 24-40GB)."""
    _ = gpu_name
    if vram_gb >= 88.0:
        return 131072
    if vram_gb >= 48.0:
        return 65536
    return 32768


def recommended_kv_cache_dtype(vram_gb: float, gpu_name: str = "") -> str | None:
    """Enable ``fp8`` KV-cache (~4.0 GB per 128K tokens on Qwen3.8) on Ada/Hopper/Blackwell GPUs."""
    low = (gpu_name or "").lower()
    if vram_gb >= 38.0 and any(t in low for t in ("blackwell", "rtx pro 6000", "h100", "h200", "l40", "ada")):
        return "fp8"
    return None


# --------------------------------------------------------------------------------------
# vLLM command / process
# --------------------------------------------------------------------------------------
def build_vllm_serve_command(
    model_dir: str = LOCAL_MODEL_DIR_DEFAULT,
    lora_dir: str | None = None,
    port: int = 8000,
    api_key: str = "",
    max_model_len: int = MAX_SEQ_LENGTH_DEFAULT,
    gpu_memory_utilization: float = 0.92,
    quantization: str | None = None,
    max_lora_rank: int = 64,
    enable_prefix_caching: bool = False,
    kv_cache_dtype: str | None = None,
    max_num_seqs: int | None = None,
) -> list[str]:
    """Return the ``vllm serve`` argv for an OpenAI-compatible tool-calling endpoint."""
    cmd = [
        "vllm",
        "serve",
        str(model_dir),
        "--served-model-name",
        SERVED_MODEL_NAME,
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "qwen3_coder",
        "--reasoning-parser",
        "qwen3",
        "--max-model-len",
        str(max_model_len),
        "--gpu-memory-utilization",
        str(gpu_memory_utilization),
        "--port",
        str(port),
    ]
    if api_key:
        cmd += ["--api-key", api_key]
    if quantization:
        cmd += ["--quantization", quantization]
    if enable_prefix_caching:
        cmd += ["--enable-prefix-caching"]
    if kv_cache_dtype:
        cmd += ["--kv-cache-dtype", kv_cache_dtype]
    if max_num_seqs is not None:
        cmd += ["--max-num-seqs", str(max_num_seqs)]
    if lora_dir:
        # vLLM defaults max_lora_rank=16; our adapters use r=32.
        cmd += [
            "--enable-lora",
            "--lora-modules",
            f"{SERVED_MODEL_NAME}={lora_dir}",
            "--max-lora-rank",
            str(max_lora_rank),
        ]
    return cmd


def generate_api_key(prefix: str = "pcoder") -> str:
    """Generate a random bearer token for the personal coder endpoint."""
    return f"{prefix}-{secrets.token_urlsafe(32)}"


def launch_vllm_server(cmd: list[str], log_path: Path | str = "/content/vllm_server.log") -> subprocess.Popen:
    """Start vLLM in the background, streaming stdout/stderr to ``log_path``."""
    log_file = Path(log_path)
    log_file.parent.mkdir(parents=True, exist_ok=True)
    handle = log_file.open("ab")
    return subprocess.Popen(cmd, stdout=handle, stderr=subprocess.STDOUT, env=dict(os.environ))


def wait_for_server(
    port: int = 8000,
    api_key: str = "",
    timeout_s: float = 1800.0,
    poll_s: float = 10.0,
    process: subprocess.Popen | None = None,
) -> bool:
    """Poll ``/v1/models`` until vLLM answers; False on timeout or if the process died."""
    deadline = time.monotonic() + timeout_s
    url = f"http://127.0.0.1:{port}/v1/models"
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    while time.monotonic() < deadline:
        if process is not None and process.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=5) as resp:
                if resp.status == 200:
                    return True
        except (urllib.error.URLError, OSError):
            pass
        time.sleep(poll_s)
    return False


def build_cloudflared_command(port: int = 8000, binary: str = "cloudflared") -> list[str]:
    """Quick-tunnel command exposing the local vLLM port over HTTPS."""
    return [binary, "tunnel", "--no-autoupdate", "--url", f"http://localhost:{port}"]


_TRYCLOUDFLARE_RE = re.compile(r"https://[a-z0-9-]+\.trycloudflare\.com")


def extract_tunnel_url(text: str) -> str | None:
    """Find the public ``*.trycloudflare.com`` URL in cloudflared log output."""
    match = _TRYCLOUDFLARE_RE.search(text)
    return match.group(0) if match else None


# --------------------------------------------------------------------------------------
# Idle shutdown
# --------------------------------------------------------------------------------------
def _default_unassign() -> Any:
    from google.colab import runtime  # type: ignore[import-not-found]

    return runtime.unassign()


class IdleShutdownWatchdog:
    """Unassign the Colab runtime after ``idle_timeout_minutes`` without served requests."""

    def __init__(
        self,
        idle_timeout_minutes: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if idle_timeout_minutes <= 0:
            raise ValueError("idle_timeout_minutes must be positive")
        self.idle_timeout_minutes = float(idle_timeout_minutes)
        self._clock = clock
        self._lock = threading.Lock()
        self.last_active_monotonic = clock()
        self.shutdown_triggered = False

    @property
    def idle_timeout_seconds(self) -> float:
        return self.idle_timeout_minutes * 60.0

    def record_activity(self) -> None:
        with self._lock:
            self.last_active_monotonic = self._clock()

    def idle_seconds(self, now_monotonic: float | None = None) -> float:
        now = self._clock() if now_monotonic is None else now_monotonic
        return max(0.0, now - self.last_active_monotonic)

    def should_shutdown(self, now_monotonic: float | None = None) -> bool:
        return self.idle_seconds(now_monotonic) >= self.idle_timeout_seconds

    def trigger_shutdown(self, unassign_fn: Callable[[], Any] | None = None) -> bool:
        """Unassign once when idle past the timeout. Returns True only when it fired now."""
        with self._lock:
            if self.shutdown_triggered or not self.should_shutdown():
                return False
            self.shutdown_triggered = True
        logger.warning("Idle for %.1f min -> unassigning Colab runtime", self.idle_seconds() / 60.0)
        (unassign_fn or _default_unassign)()
        return True

    def monitor(
        self,
        activity_probe: Callable[[], bool],
        poll_seconds: float = 60.0,
        unassign_fn: Callable[[], Any] | None = None,
        sleep_fn: Callable[[float], Any] = time.sleep,
        max_iterations: int | None = None,
    ) -> bool:
        """Loop: record activity when ``activity_probe()`` is True, shut down when idle."""
        iterations = 0
        while max_iterations is None or iterations < max_iterations:
            iterations += 1
            try:
                if activity_probe():
                    self.record_activity()
            except Exception as exc:  # noqa: BLE001 - a flaky probe must not kill the watchdog
                logger.debug("activity probe failed: %s", exc)
            if self.trigger_shutdown(unassign_fn):
                return True
            sleep_fn(poll_seconds)
        return False

    def start_background(
        self,
        activity_probe: Callable[[], bool],
        poll_seconds: float = 60.0,
        unassign_fn: Callable[[], Any] | None = None,
    ) -> threading.Thread:
        thread = threading.Thread(
            target=self.monitor,
            kwargs={"activity_probe": activity_probe, "poll_seconds": poll_seconds, "unassign_fn": unassign_fn},
            name="idle-shutdown-watchdog",
            daemon=True,
        )
        thread.start()
        return thread


_METRIC_RE = re.compile(r"^(vllm:num_requests_running|vllm:num_requests_waiting|vllm:request_success_total)"
                        r"(?:\{[^}]*\})?\s+([0-9.eE+-]+)", re.MULTILINE)


def parse_vllm_activity_metrics(text: str) -> dict[str, float]:
    """Sum the vLLM Prometheus series relevant to activity detection."""
    totals: dict[str, float] = {}
    for name, value in _METRIC_RE.findall(text):
        totals[name] = totals.get(name, 0.0) + float(value)
    return totals


def make_vllm_activity_probe(port: int = 8000, api_key: str = "") -> Callable[[], bool]:
    """Probe that is True when requests are in flight or completed since the last poll."""
    state = {"success": None}
    url = f"http://127.0.0.1:{port}/metrics"
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}

    def probe() -> bool:
        with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=5) as resp:
            metrics = parse_vllm_activity_metrics(resp.read().decode("utf-8", "replace"))
        busy = metrics.get("vllm:num_requests_running", 0.0) + metrics.get("vllm:num_requests_waiting", 0.0) > 0
        success = metrics.get("vllm:request_success_total", 0.0)
        progressed = state["success"] is not None and success > state["success"]
        state["success"] = success
        return busy or progressed

    return probe


# --------------------------------------------------------------------------------------
# Built-in Unsloth 4-bit OpenAI-Compatible Server (for L4 24GB & universal fallback)
# --------------------------------------------------------------------------------------
_THINK_BLOCK_RE = re.compile(r"<think>\s*(.*?)\s*</think>", re.DOTALL)
_TOOL_BLOCK_RE = re.compile(r"<tool_call>.*?</tool_call>", re.DOTALL)


def split_think_and_tool_calls(raw_completion: str) -> dict[str, Any]:
    """Parse raw Qwen3.8 output into OpenAI ``content``, ``reasoning_content``, and ``tool_calls``."""
    cleaned = (raw_completion or "").replace("<|im_end|>", "").replace("<|endoftext|>", "").strip()
    reasoning_parts: list[str] = []

    for match in _THINK_BLOCK_RE.finditer(cleaned):
        if match.group(1).strip():
            reasoning_parts.append(match.group(1).strip())
    cleaned = _THINK_BLOCK_RE.sub("", cleaned)

    # Handle implicit opening <think> emitted inside generation prompt
    if "</think>" in cleaned:
        before, after = cleaned.split("</think>", 1)
        if before.strip():
            reasoning_parts.insert(0, before.strip())
        cleaned = after

    parsed_tools = parse_tool_calls_from_text(cleaned)
    openai_tool_calls = [
        {
            "id": f"call_{uuid.uuid4().hex[:12]}",
            "type": "function",
            "function": {
                "name": tc["name"],
                "arguments": json.dumps(tc["arguments"], ensure_ascii=False),
            },
        }
        for tc in parsed_tools
    ]
    visible = _TOOL_BLOCK_RE.sub("", cleaned).strip()
    return {
        "content": visible or None,
        "reasoning_content": "\n\n".join(reasoning_parts) if reasoning_parts else None,
        "tool_calls": openai_tool_calls or None,
    }


def normalize_openai_messages_for_qwen_jinja(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Flatten OpenAI/OpenCode content-part arrays and dict-decode tool_call arguments for Qwen3.8 Jinja."""
    normalized: list[dict[str, Any]] = []
    for raw_msg in messages or []:
        msg = dict(raw_msg)
        content = msg.get("content")
        if isinstance(content, list):
            parts: list[str] = []
            for part in content:
                if isinstance(part, dict) and part.get("type") == "text":
                    parts.append(str(part.get("text") or ""))
                elif isinstance(part, str):
                    parts.append(part)
            msg["content"] = "\n".join(parts)
        elif content is None:
            msg["content"] = ""

        if msg.get("tool_calls"):
            fixed_calls: list[dict[str, Any]] = []
            for tc in msg["tool_calls"]:
                tc_copy = dict(tc)
                fn = dict(tc_copy.get("function") or {})
                raw_args = fn.get("arguments", {})
                if isinstance(raw_args, str):
                    try:
                        decoded = json.loads(raw_args) if raw_args.strip() else {}
                        fn["arguments"] = decoded if isinstance(decoded, dict) else {"value": decoded}
                    except json.JSONDecodeError:
                        fn["arguments"] = {}
                tc_copy["function"] = fn
                fixed_calls.append(tc_copy)
            msg["tool_calls"] = fixed_calls
        normalized.append(msg)
    return normalized


def launch_unsloth_server(
    model_dir: str,
    lora_dir: str | None = None,
    port: int = 8000,
    api_key: str = "",
    max_model_len: int = MAX_SEQ_LENGTH_DEFAULT,
    log_path: Path | str = "/content/vllm_server.log",
) -> subprocess.Popen:
    """Start the built-in 4-bit Unsloth OpenAI-compatible server in the background."""
    cmd = [
        sys.executable,
        "-m",
        "colab_coder.serve_pro",
        "--unsloth-worker",
        "--model-dir",
        str(model_dir),
        "--port",
        str(port),
        "--max-model-len",
        str(max_model_len),
    ]
    if lora_dir:
        cmd += ["--lora-dir", str(lora_dir)]
    env = dict(os.environ)
    src_parent = str(Path(__file__).resolve().parents[1])
    env["PYTHONPATH"] = src_parent + os.pathsep + env.get("PYTHONPATH", "")
    if api_key:
        env["PERSONAL_CODER_API_KEY"] = api_key
    log_file = Path(log_path)
    log_file.parent.mkdir(parents=True, exist_ok=True)
    handle = log_file.open("ab")
    return subprocess.Popen(cmd, stdout=handle, stderr=subprocess.STDOUT, env=env)


def _run_unsloth_http_worker(
    model_dir: str,
    lora_dir: str | None,
    port: int,
    api_key: str,
    max_model_len: int,
) -> int:  # pragma: no cover - CUDA runtime worker
    import unsloth  # noqa: F401
    from unsloth import FastVisionModel
    import torch

    print(f"[Unsloth 4-bit Server] Loading model={model_dir} lora={lora_dir} max_len={max_model_len} ...", flush=True)
    model, processor = FastVisionModel.from_pretrained(
        model_name=model_dir,
        max_seq_length=max_model_len,
        load_in_4bit=True,
    )
    if lora_dir:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, lora_dir)
    FastVisionModel.for_inference(model)
    text_tokenizer = getattr(processor, "tokenizer", processor)
    gen_lock = threading.Lock()
    stats = {"running": 0, "success": 0}

    class _ThreadedServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
        daemon_threads = True
        allow_reuse_address = True

    class _Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _check_auth(self) -> bool:
            if not api_key:
                return True
            auth = self.headers.get("Authorization", "")
            if auth == f"Bearer {api_key}":
                return True
            body = b'{"error":{"message":"Unauthorized","type":"auth_error"}}'
            self.send_response(401)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return False

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            if path == "/health":
                self._send_json(200, {"status": "ok"})
                return
            if not self._check_auth():
                return
            if path == "/v1/models":
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": SERVED_MODEL_NAME,
                                "object": "model",
                                "created": int(time.time()),
                                "owned_by": "qwen38-coder",
                            }
                        ],
                    },
                )
                return
            if path == "/metrics":
                txt = (
                    f'vllm:num_requests_running{{model_name="{SERVED_MODEL_NAME}"}} {float(stats["running"])}\n'
                    f'vllm:num_requests_waiting{{model_name="{SERVED_MODEL_NAME}"}} 0.0\n'
                    f'vllm:request_success_total{{model_name="{SERVED_MODEL_NAME}"}} {float(stats["success"])}\n'
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/plain; charset=utf-8")
                self.send_header("Content-Length", str(len(txt)))
                self.end_headers()
                self.wfile.write(txt)
                return
            self._send_json(404, {"error": {"message": f"Unknown endpoint {path}"}})

        def do_POST(self) -> None:  # noqa: N802
            if not self._check_auth():
                return
            path = self.path.split("?", 1)[0]
            if path != "/v1/chat/completions":
                self._send_json(404, {"error": {"message": f"Unknown endpoint {path}"}})
                return
            length = int(self.headers.get("Content-Length", "0"))
            req_data = json.loads(self.rfile.read(length).decode("utf-8"))
            messages = normalize_openai_messages_for_qwen_jinja(req_data.get("messages") or [])
            tools = req_data.get("tools") or None
            max_tokens = min(int(req_data.get("max_tokens") or req_data.get("max_completion_tokens") or 4096), 8192)
            temperature = float(req_data.get("temperature") if req_data.get("temperature") is not None else 0.2)
            stream = bool(req_data.get("stream", False))

            stats["running"] += 1
            try:
                with gen_lock, torch.no_grad():
                    try:
                        prompt = text_tokenizer.apply_chat_template(
                            messages,
                            tools=tools,
                            tokenize=False,
                            add_generation_prompt=True,
                        )
                    except Exception:  # noqa: BLE001
                        prompt = text_tokenizer.apply_chat_template(
                            messages,
                            tokenize=False,
                            add_generation_prompt=True,
                        )
                    inputs = text_tokenizer(
                        prompt,
                        return_tensors="pt",
                        truncation=True,
                        max_length=max(1024, max_model_len - max_tokens),
                    ).to(model.device)
                    prompt_toks = int(inputs["input_ids"].shape[-1])
                    gen_kwargs: dict[str, Any] = {"max_new_tokens": max_tokens}
                    if temperature > 0.01:
                        gen_kwargs.update(do_sample=True, temperature=temperature, top_p=0.95)
                    else:
                        gen_kwargs.update(do_sample=False)
                    out_ids = model.generate(**inputs, **gen_kwargs)
                    new_ids = out_ids[0][prompt_toks:]
                    comp_toks = int(new_ids.shape[-1])
                    raw_text = text_tokenizer.decode(new_ids, skip_special_tokens=False)

                parsed = split_think_and_tool_calls(raw_text)
                finish_reason = "tool_calls" if parsed["tool_calls"] else "stop"
                cid = f"chatcmpl-{uuid.uuid4().hex[:16]}"
                created = int(time.time())
                usage = {
                    "prompt_tokens": prompt_toks,
                    "completion_tokens": comp_toks,
                    "total_tokens": prompt_toks + comp_toks,
                }
                stats["success"] += 1

                if not stream:
                    msg_out: dict[str, Any] = {
                        "role": "assistant",
                        "content": parsed["content"] if parsed["content"] is not None else ("" if not parsed["tool_calls"] else None),
                    }
                    if parsed["reasoning_content"]:
                        msg_out["reasoning_content"] = parsed["reasoning_content"]
                    if parsed["tool_calls"]:
                        msg_out["tool_calls"] = parsed["tool_calls"]
                    self._send_json(
                        200,
                        {
                            "id": cid,
                            "object": "chat.completion",
                            "created": created,
                            "model": SERVED_MODEL_NAME,
                            "choices": [{"index": 0, "message": msg_out, "finish_reason": finish_reason}],
                            "usage": usage,
                        },
                    )
                    return

                # OpenAI SSE streaming response (compatible with OpenCode / Roo Code / Cline / AI SDK)
                chunks: list[dict[str, Any]] = [
                    {"role": "assistant", "content": ""},
                ]
                if parsed["reasoning_content"]:
                    chunks.append({"reasoning_content": parsed["reasoning_content"]})
                if parsed["content"]:
                    chunks.append({"content": parsed["content"]})
                if parsed["tool_calls"]:
                    chunks.append(
                        {
                            "tool_calls": [
                                {"index": idx, **tc}
                                for idx, tc in enumerate(parsed["tool_calls"])
                            ]
                        }
                    )

                sse_parts: list[str] = []
                for delta in chunks:
                    frame = {
                        "id": cid,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": SERVED_MODEL_NAME,
                        "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                    }
                    sse_parts.append(f"data: {json.dumps(frame, ensure_ascii=False)}\n\n")
                final_frame = {
                    "id": cid,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": SERVED_MODEL_NAME,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                    "usage": usage,
                }
                sse_parts.append(f"data: {json.dumps(final_frame, ensure_ascii=False)}\n\n")
                sse_parts.append("data: [DONE]\n\n")
                payload_bytes = "".join(sse_parts).encode("utf-8")

                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Content-Length", str(len(payload_bytes)))
                self.end_headers()
                self.wfile.write(payload_bytes)
            finally:
                stats["running"] = max(0, stats["running"] - 1)

    server = _ThreadedServer(("0.0.0.0", port), _Handler)
    print(f"[Unsloth 4-bit Server] Listening on http://0.0.0.0:{port}/v1 (model={SERVED_MODEL_NAME})", flush=True)
    server.serve_forever()
    return 0


def _main_cli(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m colab_coder.serve_pro")
    parser.add_argument("--unsloth-worker", action="store_true")
    parser.add_argument("--model-dir", default=LOCAL_MODEL_DIR_DEFAULT)
    parser.add_argument("--lora-dir", default="")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--max-model-len", type=int, default=MAX_SEQ_LENGTH_DEFAULT)
    args = parser.parse_args(argv)
    if args.unsloth_worker:
        return _run_unsloth_http_worker(
            model_dir=args.model_dir,
            lora_dir=args.lora_dir or None,
            port=args.port,
            api_key=os.environ.get("PERSONAL_CODER_API_KEY", ""),
            max_model_len=args.max_model_len,
        )
    return 0


if __name__ == "__main__":
    sys.exit(_main_cli())
