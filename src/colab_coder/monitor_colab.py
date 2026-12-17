"""Google Colab training status watchdog via Google Drive checkpoint & log telemetry."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

DEFAULT_COLABCODER_FOLDER_ID = os.environ.get("COLABCODER_DRIVE_FOLDER_ID", "")
NOTEBOOK_01_COLAB_URL = os.environ.get(
    "COLABCODER_COLAB_URL",
    "https://colab.research.google.com/github/hmintrun/qwen38-coder/blob/main/notebooks/01_Ultra_Distill_And_Train_Qwen38_27B.ipynb",
)
VN_TZ = timezone(timedelta(hours=7))
_CKPT_RE = re.compile(r"^checkpoint-(\d+)$")


def _parse_iso_utc(ts: str) -> datetime:
    cleaned = ts.strip()
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    dt = datetime.fromisoformat(cleaned)
    return dt.astimezone(timezone.utc) if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def run_gdrive_cmd(args: list[str], max_attempts: int = 5) -> str:
    """Execute a read-only gdrive CLI command with automatic rate-limit backoff."""
    last_err = ""
    for attempt in range(1, max_attempts + 1):
        proc = subprocess.run(
            ["gdrive", *args],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if proc.returncode == 0:
            return proc.stdout
        combined = f"{proc.stdout}\n{proc.stderr}".strip()
        last_err = combined
        if attempt < max_attempts and ("RATE_LIMIT_EXCEEDED" in combined or "rateLimitExceeded" in combined):
            time.sleep(5 * attempt)
            continue
        break
    raise RuntimeError(f"gdrive {' '.join(args)} failed: {last_err}")


def _gdrive_ls_json(folder_id: str) -> list[dict[str, Any]]:
    raw = run_gdrive_cmd(["readonly", "ls", folder_id, "--max", "200", "--json"])
    data = json.loads(raw) if raw.strip() else []
    if isinstance(data, dict):
        return list(data.get("files") or data.get("items") or [])
    return list(data) if isinstance(data, list) else []


def _gdrive_download_json(file_id: str) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as tmp_dir:
        out_file = Path(tmp_dir) / "payload.json"
        run_gdrive_cmd(["readonly", "download", file_id, "-o", str(out_file)])
        return json.loads(out_file.read_text(encoding="utf-8"))


def _gdrive_download_text(file_id: str) -> str:
    with tempfile.TemporaryDirectory() as tmp_dir:
        out_file = Path(tmp_dir) / "payload.txt"
        run_gdrive_cmd(["readonly", "download", file_id, "-o", str(out_file)])
        return out_file.read_text(encoding="utf-8", errors="replace")


def compute_training_status(
    *,
    checkpoints: list[tuple[int, datetime, str]],
    trainer_state: dict[str, Any] | None,
    run_summary: dict[str, Any] | None = None,
    last_error_time: datetime | None = None,
    last_error_snippet: str = "",
    now_utc: datetime | None = None,
    stall_threshold_minutes: float = 75.0,
) -> dict[str, Any]:
    """Pure deterministic status evaluator from Drive checkpoint timestamps and trainer_state."""
    now = now_utc or datetime.now(timezone.utc)
    sorted_ckpts = sorted(checkpoints, key=lambda x: x[0])

    if run_summary and run_summary.get("status") == "trained":
        step = int(run_summary.get("global_step") or (trainer_state or {}).get("global_step") or 0)
        max_steps = int((trainer_state or {}).get("max_steps") or step or 0)
        return {
            "state": "COMPLETED",
            "headline": f"HOÀN TẤT 100% ({step}/{max_steps} bước) — Model đã lưu lên Drive & ngắt GPU!",
            "global_step": step,
            "max_steps": max_steps,
            "progress_pct": 100.0,
            "checked_at_vn": now.astimezone(VN_TZ).strftime("%Y-%m-%d %H:%M:%S"),
            "resume_url": NOTEBOOK_01_COLAB_URL,
        }

    if not sorted_ckpts:
        return {
            "state": "STARTING",
            "headline": "Đang khởi tạo hoặc chưa tới mốc checkpoint-50 đầu tiên.",
            "global_step": 0,
            "max_steps": int((trainer_state or {}).get("max_steps") or 0),
            "progress_pct": 0.0,
            "checked_at_vn": now.astimezone(VN_TZ).strftime("%Y-%m-%d %H:%M:%S"),
            "resume_url": NOTEBOOK_01_COLAB_URL,
        }

    first_step, first_time, _ = sorted_ckpts[0]
    latest_step, latest_time, _ = sorted_ckpts[-1]
    minutes_since_last = max(0.0, (now - latest_time).total_seconds() / 60.0)

    ts = trainer_state or {}
    global_step = int(ts.get("global_step") or latest_step)
    max_steps = int(ts.get("max_steps") or 1542)
    epoch = float(ts.get("epoch") or 0.0)
    log_history = [row for row in (ts.get("log_history") or []) if isinstance(row, dict) and "loss" in row]
    first_loss = float(log_history[0]["loss"]) if log_history else None
    latest_loss = float(log_history[-1]["loss"]) if log_history else None
    min_loss = min((float(r["loss"]) for r in log_history), default=None)
    latest_lr = float(log_history[-1]["learning_rate"]) if (log_history and "learning_rate" in log_history[-1]) else None

    if len(sorted_ckpts) >= 2 and latest_step > first_step:
        sec_per_step = max(1.0, (latest_time - first_time).total_seconds() / float(latest_step - first_step))
    else:
        sec_per_step = 41.0

    # Estimate current live in-flight step between 50-step checkpoints
    estimated_inflight_step = min(
        max_steps,
        global_step + int((minutes_since_last * 60.0) / sec_per_step),
    )
    remaining_steps = max(0, max_steps - global_step)
    eta_dt_vn = (latest_time + timedelta(seconds=remaining_steps * sec_per_step)).astimezone(VN_TZ)
    remaining_hours = round(max(0.0, (eta_dt_vn - now.astimezone(VN_TZ)).total_seconds() / 3600.0), 2)
    progress_pct = round(min(100.0, (global_step / float(max(1, max_steps))) * 100.0), 2)

    if last_error_time and last_error_time > first_time and last_error_time >= latest_time:
        state = "ERROR"
        headline = f"PHÁT HIỆN LỖI ở sau mốc bước {global_step}/{max_steps}: {last_error_snippet[:140]}"
    elif global_step >= max_steps:
        state = "EXPORTING"
        headline = f"Đã cán đích {global_step}/{max_steps} bước (100%) — Đang xuất model 4-bit & đóng phiên!"
    elif minutes_since_last > stall_threshold_minutes:
        state = "STALLED"
        headline = (
            f"CẢNH BÁO NGỪNG GHI: Đã {round(minutes_since_last)} phút chưa có checkpoint mới sau bước "
            f"{global_step}/{max_steps}. Mở link Colab bấm Run all để tự Resume từ checkpoint-{latest_step}!"
        )
    else:
        state = "TRAINING"
        headline = (
            f"ĐANG TRAIN MƯỢT: Đã lưu checkpoint-{latest_step}/{max_steps} ({progress_pct}%) · "
            f" Ước tính hiện tại ~bước {estimated_inflight_step} · Loss={latest_loss:.4f}"
            if latest_loss is not None
            else f"ĐANG TRAIN MƯỢT: Đã lưu checkpoint-{latest_step}/{max_steps} ({progress_pct}%)"
        )

    return {
        "state": state,
        "headline": headline,
        "global_step": global_step,
        "estimated_inflight_step": estimated_inflight_step,
        "max_steps": max_steps,
        "progress_pct": progress_pct,
        "epoch": round(epoch, 3),
        "first_loss": round(first_loss, 4) if first_loss is not None else None,
        "latest_loss": round(latest_loss, 4) if latest_loss is not None else None,
        "min_loss": round(min_loss, 4) if min_loss is not None else None,
        "learning_rate": latest_lr,
        "seconds_per_step": round(sec_per_step, 2),
        "latest_checkpoint": f"checkpoint-{latest_step}",
        "latest_checkpoint_time_vn": latest_time.astimezone(VN_TZ).strftime("%Y-%m-%d %H:%M:%S"),
        "minutes_since_last_checkpoint": round(minutes_since_last, 1),
        "eta_completion_vn": eta_dt_vn.strftime("%Y-%m-%d %H:%M"),
        "remaining_hours": remaining_hours,
        "checkpoints_saved": [f"checkpoint-{s}" for s, _, _ in sorted_ckpts],
        "checked_at_vn": now.astimezone(VN_TZ).strftime("%Y-%m-%d %H:%M:%S"),
        "resume_url": NOTEBOOK_01_COLAB_URL,
    }


def fetch_live_colab_status(
    folder_id: str = DEFAULT_COLABCODER_FOLDER_ID,
    run_mode: str = "full_train",
    stall_threshold_minutes: float = 75.0,
) -> dict[str, Any]:
    """Query Google Drive ColabCoder folder and return full live training telemetry."""
    root_items = {item["name"]: item for item in _gdrive_ls_json(folder_id) if "name" in item and "id" in item}

    run_summary: dict[str, Any] | None = None
    last_error_time: datetime | None = None
    last_error_snippet = ""

    if "logs" in root_items:
        log_items = {it["name"]: it for it in _gdrive_ls_json(root_items["logs"]["id"]) if "name" in it}
        if "run_summary.json" in log_items:
            try:
                summary_candidate = _gdrive_download_json(log_items["run_summary.json"]["id"])
                if summary_candidate.get("run_mode") == run_mode:
                    run_summary = summary_candidate
            except Exception:  # noqa: BLE001
                pass
        if "last_error.log" in log_items and log_items["last_error.log"].get("modifiedTime"):
            last_error_time = _parse_iso_utc(log_items["last_error.log"]["modifiedTime"])
            try:
                lines = [ln.strip() for ln in _gdrive_download_text(log_items["last_error.log"]["id"]).splitlines() if ln.strip()]
                last_error_snippet = lines[-1] if lines else ""
            except Exception:  # noqa: BLE001
                pass

    checkpoints: list[tuple[int, datetime, str]] = []
    if "checkpoints" in root_items:
        ckpt_root_items = _gdrive_ls_json(root_items["checkpoints"]["id"])
        target_entries = ckpt_root_items
        for entry in ckpt_root_items:
            if entry.get("name") == run_mode and entry.get("mimeType") == "application/vnd.google-apps.folder":
                target_entries = _gdrive_ls_json(entry["id"])
                break
        for entry in target_entries:
            m = _CKPT_RE.match(str(entry.get("name", "")))
            if m and entry.get("modifiedTime"):
                checkpoints.append((int(m.group(1)), _parse_iso_utc(entry["modifiedTime"]), str(entry["id"])))

    trainer_state: dict[str, Any] | None = None
    if checkpoints:
        _, _, latest_ckpt_folder_id = max(checkpoints, key=lambda x: x[0])
        ckpt_files = {it["name"]: it for it in _gdrive_ls_json(latest_ckpt_folder_id) if "name" in it}
        if "trainer_state.json" in ckpt_files:
            trainer_state = _gdrive_download_json(ckpt_files["trainer_state.json"]["id"])

    return compute_training_status(
        checkpoints=checkpoints,
        trainer_state=trainer_state,
        run_summary=run_summary,
        last_error_time=last_error_time,
        last_error_snippet=last_error_snippet,
        stall_threshold_minutes=stall_threshold_minutes,
    )


def send_optional_webhook_notification(status: dict[str, Any]) -> bool:
    """Push status alert to Telegram or Discord if environment credentials are configured."""
    text = (
        f"[ColabCoder Watchdog · {status['state']}]\n"
        f"{status['headline']}\n"
        f"ETA: {status.get('eta_completion_vn', 'N/A')} (còn ~{status.get('remaining_hours', '?')}h)\n"
        f"Kiểm tra lúc: {status['checked_at_vn']}"
    )
    tg_token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    tg_chat = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    discord_url = os.environ.get("DISCORD_WEBHOOK_URL", "").strip()

    sent = False
    if tg_token and tg_chat:
        payload = json.dumps({"chat_id": tg_chat, "text": text}).encode("utf-8")
        req = urllib.request.Request(
            f"https://api.telegram.org/bot{tg_token}/sendMessage",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=15):
            sent = True
    if discord_url:
        payload = json.dumps({"content": text}).encode("utf-8")
        req = urllib.request.Request(
            discord_url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=15):
            sent = True
    return sent


def format_status_human(status: dict[str, Any]) -> str:
    lines = [
        f"=== ColabCoder Watchdog [{status['state']}] ===",
        status["headline"],
    ]
    if "latest_checkpoint" in status:
        lines.append(
            f"• Checkpoint mới nhất : {status['latest_checkpoint']} lúc {status['latest_checkpoint_time_vn']} "
            f"({status['minutes_since_last_checkpoint']} phút trước)"
        )
        lines.append(
            f"• Tiến độ & Tốc độ    : {status['global_step']}/{status['max_steps']} ({status['progress_pct']}%) | "
            f"Epoch {status['epoch']} | {status['seconds_per_step']}s/bước"
        )
        if status.get("latest_loss") is not None:
            lines.append(
                f"• Loss huấn luyện     : {status['first_loss']} -> {status['latest_loss']} (thấp nhất: {status['min_loss']})"
            )
        lines.append(
            f"• Dự kiến hoàn tất    : {status['eta_completion_vn']} giờ VN (còn ~{status['remaining_hours']} giờ)"
        )
    lines.append(f"• Link Colab          : {status['resume_url']}")
    return "\n".join(lines)


def load_status_from_snapshot_dir(
    snapshot_dir: Path | str,
    stall_threshold_minutes: float = 75.0,
) -> dict[str, Any]:
    """Evaluate Colab training status from pre-fetched gdrive JSON files in ``snapshot_dir``."""
    snap = Path(snapshot_dir)
    ckpts_raw = json.loads((snap / "checkpoints.json").read_text(encoding="utf-8-sig")) if (snap / "checkpoints.json").is_file() else []
    ckpt_list = ckpts_raw.get("files") or ckpts_raw.get("items") if isinstance(ckpts_raw, dict) else ckpts_raw
    checkpoints: list[tuple[int, datetime, str]] = []
    for entry in ckpt_list or []:
        m = _CKPT_RE.match(str(entry.get("name", "")))
        if m and entry.get("modifiedTime"):
            checkpoints.append((int(m.group(1)), _parse_iso_utc(entry["modifiedTime"]), str(entry["id"])))

    trainer_state = (
        json.loads((snap / "trainer_state.json").read_text(encoding="utf-8-sig"))
        if (snap / "trainer_state.json").is_file()
        else None
    )
    run_summary = (
        json.loads((snap / "run_summary.json").read_text(encoding="utf-8-sig"))
        if (snap / "run_summary.json").is_file()
        else None
    )
    last_error_time: datetime | None = None
    last_error_snippet = ""
    if (snap / "last_error_meta.json").is_file():
        meta = json.loads((snap / "last_error_meta.json").read_text(encoding="utf-8-sig"))
        if meta.get("modifiedTime"):
            last_error_time = _parse_iso_utc(meta["modifiedTime"])
        if (snap / "last_error.log").is_file():
            lines = [ln.strip() for ln in (snap / "last_error.log").read_text(encoding="utf-8-sig", errors="replace").splitlines() if ln.strip()]
            last_error_snippet = lines[-1] if lines else ""

    return compute_training_status(
        checkpoints=checkpoints,
        trainer_state=trainer_state,
        run_summary=run_summary,
        last_error_time=last_error_time,
        last_error_snippet=last_error_snippet,
        stall_threshold_minutes=stall_threshold_minutes,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Monitor live Colab training progress from Google Drive.")
    parser.add_argument("--folder-id", default=DEFAULT_COLABCODER_FOLDER_ID)
    parser.add_argument("--mode", default="full_train")
    parser.add_argument("--snapshot-dir", default="", help="Directory of pre-fetched gdrive snapshot files")
    parser.add_argument("--stall-minutes", type=float, default=75.0)
    parser.add_argument("--json", action="store_true", help="Output machine-readable JSON")
    parser.add_argument("--notify", action="store_true", help="Send Telegram/Discord webhook if configured")
    args = parser.parse_args(argv)

    if args.snapshot_dir:
        status = load_status_from_snapshot_dir(args.snapshot_dir, stall_threshold_minutes=args.stall_minutes)
    else:
        status = fetch_live_colab_status(
            folder_id=args.folder_id,
            run_mode=args.mode,
            stall_threshold_minutes=args.stall_minutes,
        )
    if args.notify:
        send_optional_webhook_notification(status)
    if args.json:
        print(json.dumps(status, indent=2, ensure_ascii=False))
    else:
        print(format_status_human(status))
    return 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
