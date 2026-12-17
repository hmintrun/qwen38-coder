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

import json
import logging
import os
import re
import secrets
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

from colab_coder.schema import MAX_SEQ_LENGTH_DEFAULT, SERVED_MODEL_NAME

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
