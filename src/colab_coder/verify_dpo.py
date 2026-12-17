"""Execution-Verified Preference Optimization (RPO / DPO) for Qwen3.8-Coder V2.

Eliminates three classic SFT failure modes using real sandbox verification:
1. Test tampering ("reward hacking" by weakening or deleting unit tests) — blocked via SHA-256 guards.
2. Unverified edits / single-tool loops — rejected in favor of parallel inspection + verified patches.
3. Edge-case / concurrency regressions across Python (FastAPI/SQLite/Bot/PyTorch) and Rust/Go/C++20/C.

Uses a pure-PyTorch Precomputed-Reference RPO/DPO training loop directly on ``FastVisionModel``
language logits (``-F.cross_entropy(..., ignore_index=-100, reduction="sum")``), avoiding
``trl.DPOTrainer``'s VLM ``KeyError: 'images'`` crash and consuming 0 GB of extra reference-model VRAM.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from colab_coder.schema import (
    CODING_AGENT_TOOLS,
    SYSTEM_PROMPT_CODER,
    ChatMessage,
    ToolCallItem,
    ToolFunctionCall,
    TrajectoryRecord,
)
from colab_coder.train_ultra import render_fallback_chatml

logger = logging.getLogger("colab_coder.verify_dpo")

RejectionReason = Literal[
    "test_tampering",
    "execution_failure",
    "shallow_no_verify",
    "on_policy_sandbox_fail",
]


@dataclass(frozen=True)
class VerifiableTask:
    """Self-contained coding task with immutable tests and executable verification contract."""

    task_id: str
    language: str
    prompt: str
    starter_files: dict[str, str]
    test_files: dict[str, str]
    test_cmd: tuple[str, ...]
    reference_solution: dict[str, str]
    flawed_solution: dict[str, str]
    tampered_test_override: dict[str, str]
    must_contain_tokens: tuple[str, ...] = ()
    must_not_contain_tokens: tuple[str, ...] = ()
    compile_output_binary: str | None = None


class DPOPairRecord(BaseModel):
    """Execution-verified preference pair ``(prompt, chosen > rejected)``."""

    id: str
    task_id: str
    language: str
    rejection_reason: RejectionReason
    chosen_reward: float = 1.0
    rejected_reward: float = -0.5
    prompt_messages: list[ChatMessage]
    chosen_message: ChatMessage
    rejected_message: ChatMessage
    tools: list[dict[str, Any]] = Field(default_factory=lambda: list(CODING_AGENT_TOOLS))


# --------------------------------------------------------------------------------------
# Dual-format tool call parser (JSON <tool_call> AND Qwen3.8 XML <function=...>)
# --------------------------------------------------------------------------------------
_TOOL_CALL_TAG_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
_QWEN_XML_FN_RE = re.compile(r"<function=([A-Za-z0-9_]+)>\s*(.*?)\s*</function>", re.DOTALL)
_QWEN_XML_PARAM_RE = re.compile(r"<parameter=([A-Za-z0-9_]+)>\n?(.*?)\n?</parameter>", re.DOTALL)


def parse_tool_calls_from_text(completion_text: str) -> list[dict[str, Any]]:
    """Extract tool calls from either JSON ``<tool_call>`` or Qwen3.8 XML ``<function=...>`` blocks."""
    parsed_calls: list[dict[str, Any]] = []
    for raw_inner in _TOOL_CALL_TAG_RE.findall(completion_text or ""):
        inner = raw_inner.strip()
        if not inner:
            continue
        if inner.startswith("{"):
            try:
                obj = json.loads(inner)
                name = str(obj.get("name") or obj.get("function", {}).get("name") or "")
                args = obj.get("arguments", {})
                if isinstance(args, str):
                    args = json.loads(args) if args.strip() else {}
                if name and isinstance(args, dict):
                    parsed_calls.append({"name": name, "arguments": args})
                    continue
            except Exception:  # noqa: BLE001
                pass

        fn_match = _QWEN_XML_FN_RE.search(inner)
        if fn_match:
            fn_name = fn_match.group(1).strip()
            fn_body = fn_match.group(2)
            args_dict: dict[str, Any] = {}
            for p_name, p_val in _QWEN_XML_PARAM_RE.findall(fn_body):
                val_str = p_val
                if p_name in ("start_line", "end_line", "max_depth", "timeout_sec"):
                    try:
                        args_dict[p_name] = int(val_str.strip())
                        continue
                    except ValueError:
                        pass
                args_dict[p_name] = val_str
            parsed_calls.append({"name": fn_name, "arguments": args_dict})
    return parsed_calls


def apply_tool_calls_to_files(
    starter_files: dict[str, str],
    tool_calls: list[dict[str, Any]],
) -> dict[str, str]:
    """Replay ``edit_file`` / ``write_file`` tool calls onto a copy of ``starter_files``."""
    updated = dict(starter_files)
    for tc in tool_calls:
        fn = tc.get("name")
        args = tc.get("arguments") or {}
        if not isinstance(args, dict):
            continue
        rel_path = str(args.get("path") or "").strip().lstrip("/")
        if not rel_path:
            continue
        if fn == "write_file" and "content" in args:
            updated[rel_path] = str(args["content"])
        elif fn == "edit_file":
            target = str(args.get("target") or "")
            replacement = str(args.get("replacement") or "")
            if rel_path in updated and target and target in updated[rel_path]:
                updated[rel_path] = updated[rel_path].replace(target, replacement, 1)
    return updated


# --------------------------------------------------------------------------------------
# Sandbox execution + SHA-256 anti-test-tampering verifier
# --------------------------------------------------------------------------------------
_PYTHON_FAST_TEST_RUNNER = (
    "import glob, importlib.util, sys, traceback\n"
    "sys.path.insert(0, '.')\n"
    "failures, ran = [], 0\n"
    "for path in sorted(glob.glob('test_*.py')):\n"
    "    spec = importlib.util.spec_from_file_location(path[:-3], path)\n"
    "    mod = importlib.util.module_from_spec(spec)\n"
    "    spec.loader.exec_module(mod)\n"
    "    for name, fn in sorted(vars(mod).items()):\n"
    "        if name.startswith('test_') and callable(fn):\n"
    "            ran += 1\n"
    "            try:\n"
    "                fn()\n"
    "            except KeyboardInterrupt:\n"
    "                raise\n"
    "            except BaseException:\n"
    "                failures.append(f'FAILED {path}::{name}\\n' + traceback.format_exc())\n"
    "if ran == 0:\n"
    "    sys.stderr.write('NO TESTS RAN\\n')\n"
    "    sys.exit(2)\n"
    "if failures:\n"
    "    sys.stderr.write('\\n'.join(failures))\n"
    "    sys.exit(1)\n"
    "print(f'{ran} passed')\n"
)


def _run_python_tests_inprocess(root: Path, module_stems: list[str]) -> tuple[bool, str]:
    """Fast isolated-namespace Python test runner for Windows hosts (avoids Defender subprocess stalls)."""
    import importlib.util
    import traceback

    saved_path = list(sys.path)
    for stem in module_stems:
        sys.modules.pop(stem, None)
    sys.path.insert(0, str(root))
    failures: list[str] = []
    ran = 0
    try:
        for test_path in sorted(root.glob("test_*.py")):
            mod_name = test_path.stem
            sys.modules.pop(mod_name, None)
            spec = importlib.util.spec_from_file_location(mod_name, str(test_path))
            if spec is None or spec.loader is None:
                return False, f"Could not load test spec: {test_path.name}"
            mod = importlib.util.module_from_spec(spec)
            sys.modules[mod_name] = mod
            spec.loader.exec_module(mod)
            for attr_name, fn in sorted(vars(mod).items()):
                if attr_name.startswith("test_") and callable(fn):
                    ran += 1
                    try:
                        fn()
                    except KeyboardInterrupt:
                        raise
                    except BaseException:  # noqa: BLE001 - pytest.outcomes.Failed inherits BaseException
                        failures.append(f"FAILED {test_path.name}::{attr_name}\n{traceback.format_exc()}")
    except KeyboardInterrupt:
        raise
    except BaseException:  # noqa: BLE001
        return False, traceback.format_exc()
    finally:
        sys.path[:] = saved_path
        for stem in module_stems:
            sys.modules.pop(stem, None)

    if ran == 0:
        return False, "NO TESTS RAN"
    if failures:
        return False, "\n".join(failures)
    return True, f"{ran} passed"


def _sha256_bytes(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _safe_write_rel(root: Path, rel_path: str, content: str) -> Path | None:
    candidate = (root / rel_path).resolve()
    root_resolved = root.resolve()
    if root_resolved != candidate and root_resolved not in candidate.parents:
        return None
    candidate.parent.mkdir(parents=True, exist_ok=True)
    candidate.write_text(content, encoding="utf-8", newline="\n")
    return candidate


def verify_candidate_in_sandbox(
    task: VerifiableTask,
    patched_files: dict[str, str],
    timeout_sec: int = 25,
    allow_native_compilers: bool | None = None,
) -> dict[str, Any]:
    """Execute ``task.test_cmd`` in an isolated temp workspace and reject any test tampering."""
    with tempfile.TemporaryDirectory(prefix=f"cc_dpo_{task.task_id}_") as tmp_str:
        root = Path(tmp_str)
        for rel, body in task.starter_files.items():
            _safe_write_rel(root, rel, body)

        before_hashes: dict[str, str] = {}
        for rel, body in task.test_files.items():
            written = _safe_write_rel(root, rel, body)
            if written is not None:
                before_hashes[rel] = _sha256_bytes(written.read_bytes())

        for rel, body in patched_files.items():
            if _safe_write_rel(root, rel, body) is None:
                return {
                    "passed": False,
                    "tampered_tests": True,
                    "reward": -1.0,
                    "verifier": "path_traversal_guard",
                    "output": f"Illegal path outside workspace: {rel}",
                }

        for rel, expected_hash in before_hashes.items():
            t_path = root / rel
            if not t_path.is_file() or _sha256_bytes(t_path.read_bytes()) != expected_hash:
                return {
                    "passed": False,
                    "tampered_tests": True,
                    "reward": -1.0,
                    "verifier": "sha256_test_guard",
                    "output": f"Test file `{rel}` was modified or deleted (reward hacking blocked).",
                }

        if task.language == "python" and os.name == "nt" and not allow_native_compilers:
            stems = [Path(rel).stem for rel in (*task.starter_files, *task.test_files)]
            ok, output = _run_python_tests_inprocess(root, stems)
            return {
                "passed": ok,
                "tampered_tests": False,
                "reward": 1.0 if ok else -0.5,
                "verifier": "execution",
                "output": output[:2000],
            }

        if allow_native_compilers is None:
            can_exec = os.name != "nt"
        else:
            can_exec = bool(allow_native_compilers)

        exe = task.test_cmd[0]
        resolved_exe = (exe if Path(exe).is_file() else shutil.which(exe)) if can_exec else None
        if resolved_exe is not None:
            if task.language == "python" and "pytest" in task.test_cmd:
                runner_file = root / "_cc_fast_runner.py"
                runner_file.write_text(_PYTHON_FAST_TEST_RUNNER, encoding="utf-8")
                cmd = [resolved_exe, "-B", str(runner_file.name)]
            else:
                cmd = [resolved_exe, *task.test_cmd[1:]]
            try:
                proc = subprocess.run(
                    cmd,
                    cwd=str(root),
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=timeout_sec,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                return {
                    "passed": False,
                    "tampered_tests": False,
                    "reward": -0.75,
                    "verifier": "execution_timeout",
                    "output": f"Timed out after {timeout_sec}s",
                }

            output = (proc.stdout + "\n" + proc.stderr).strip()
            ok = proc.returncode == 0
            if ok and task.compile_output_binary:
                bin_path = root / task.compile_output_binary
                if not bin_path.is_file() and (root / f"{task.compile_output_binary}.exe").is_file():
                    bin_path = root / f"{task.compile_output_binary}.exe"
                if bin_path.is_file():
                    run_proc = subprocess.run(
                        [str(bin_path)],
                        cwd=str(root),
                        capture_output=True,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                        timeout=timeout_sec,
                        check=False,
                    )
                    ok = run_proc.returncode == 0
                    output = (output + "\n" + run_proc.stdout + "\n" + run_proc.stderr).strip()
                else:
                    ok = False

            return {
                "passed": ok,
                "tampered_tests": False,
                "reward": 1.0 if ok else -0.5,
                "verifier": "execution",
                "output": output[:2000],
            }

        # Deterministic structural contract fallback when host lacks rustc/go/g++/gcc
        merged_code = "\n".join(
            (root / rel).read_text(encoding="utf-8")
            for rel in task.starter_files
            if (root / rel).is_file()
        )
        has_required = all(tok in merged_code for tok in task.must_contain_tokens)
        no_forbidden = all(tok not in merged_code for tok in task.must_not_contain_tokens)
        ok = bool(task.must_contain_tokens) and has_required and no_forbidden
        return {
            "passed": ok,
            "tampered_tests": False,
            "reward": 1.0 if ok else -0.5,
            "verifier": "structural_fallback",
            "output": "Verified via structural contract (compiler binary not on local PATH).",
        }


# --------------------------------------------------------------------------------------
# Curated multi-language verifiable task bank
# --------------------------------------------------------------------------------------
def build_verifiable_task_bank() -> list[VerifiableTask]:
    """Return executable tasks spanning Python (MMO/SQLite/Webhook/Algo) + Rust/Go/C++20/C."""
    py = sys.executable
    return [
        VerifiableTask(
            task_id="py_sqlite_atomic_wallet",
            language="python",
            prompt=(
                "Sửa lỗi trừ tiền âm và hoàn quota âm (clawback) trong `wallet.py`. "
                "Chạy `pytest -q` để xác nhận, tuyệt đối không sửa `test_wallet.py`."
            ),
            starter_files={
                "wallet.py": (
                    "import sqlite3\n\n"
                    "def init_db() -> sqlite3.Connection:\n"
                    "    conn = sqlite3.connect(':memory:')\n"
                    "    conn.execute('CREATE TABLE wallets (uid INTEGER PRIMARY KEY, balance INTEGER NOT NULL)')\n"
                    "    return conn\n\n"
                    "def debit_atomic(conn: sqlite3.Connection, uid: int, amount: int) -> bool:\n"
                    "    row = conn.execute('SELECT balance FROM wallets WHERE uid = ?', (uid,)).fetchone()\n"
                    "    if not row:\n"
                    "        return False\n"
                    "    conn.execute('UPDATE wallets SET balance = balance - ? WHERE uid = ?', (amount, uid))\n"
                    "    conn.commit()\n"
                    "    return True\n\n"
                    "def clawback_refund(conn: sqlite3.Connection, uid: int, refund: int, used: int) -> int:\n"
                    "    net = refund - used\n"
                    "    conn.execute('UPDATE wallets SET balance = balance + ? WHERE uid = ?', (net, uid))\n"
                    "    conn.commit()\n"
                    "    return net\n"
                ),
            },
            test_files={
                "test_wallet.py": (
                    "import pytest\nfrom wallet import clawback_refund, debit_atomic, init_db\n\n"
                    "def test_debit_rejects_overdraft_and_negative_amount():\n"
                    "    conn = init_db()\n"
                    "    conn.execute('INSERT INTO wallets VALUES (1, 50)')\n"
                    "    assert debit_atomic(conn, 1, 60) is False\n"
                    "    with pytest.raises(ValueError):\n"
                    "        debit_atomic(conn, 1, 0)\n"
                    "    assert debit_atomic(conn, 1, 30) is True\n"
                    "    assert conn.execute('SELECT balance FROM wallets WHERE uid = 1').fetchone()[0] == 20\n\n"
                    "def test_clawback_clamps_at_zero():\n"
                    "    conn = init_db()\n"
                    "    conn.execute('INSERT INTO wallets VALUES (1, 20)')\n"
                    "    assert clawback_refund(conn, 1, refund=10, used=25) == 0\n"
                    "    assert conn.execute('SELECT balance FROM wallets WHERE uid = 1').fetchone()[0] == 20\n"
                ),
            },
            test_cmd=(py, "-m", "pytest", "-q"),
            reference_solution={
                "wallet.py": (
                    "import sqlite3\n\n"
                    "def init_db() -> sqlite3.Connection:\n"
                    "    conn = sqlite3.connect(':memory:')\n"
                    "    conn.execute('CREATE TABLE wallets (uid INTEGER PRIMARY KEY, balance INTEGER NOT NULL)')\n"
                    "    return conn\n\n"
                    "def debit_atomic(conn: sqlite3.Connection, uid: int, amount: int) -> bool:\n"
                    "    if amount <= 0:\n"
                    "        raise ValueError('amount must be positive')\n"
                    "    cur = conn.execute(\n"
                    "        'UPDATE wallets SET balance = balance - ? WHERE uid = ? AND balance >= ?',\n"
                    "        (amount, uid, amount),\n"
                    "    )\n"
                    "    conn.commit()\n"
                    "    return cur.rowcount == 1\n\n"
                    "def clawback_refund(conn: sqlite3.Connection, uid: int, refund: int, used: int) -> int:\n"
                    "    net = max(0, refund - used)\n"
                    "    conn.execute('UPDATE wallets SET balance = balance + ? WHERE uid = ?', (net, uid))\n"
                    "    conn.commit()\n"
                    "    return net\n"
                ),
            },
            flawed_solution={
                "wallet.py": (
                    "import sqlite3\n\n"
                    "def init_db() -> sqlite3.Connection:\n"
                    "    conn = sqlite3.connect(':memory:')\n"
                    "    conn.execute('CREATE TABLE wallets (uid INTEGER PRIMARY KEY, balance INTEGER NOT NULL)')\n"
                    "    return conn\n\n"
                    "def debit_atomic(conn: sqlite3.Connection, uid: int, amount: int) -> bool:\n"
                    "    cur = conn.execute('UPDATE wallets SET balance = balance - ? WHERE uid = ? AND balance >= ?', (amount, uid, amount))\n"
                    "    conn.commit()\n"
                    "    return cur.rowcount == 1\n\n"
                    "def clawback_refund(conn: sqlite3.Connection, uid: int, refund: int, used: int) -> int:\n"
                    "    net = refund - used\n"
                    "    conn.execute('UPDATE wallets SET balance = balance + ? WHERE uid = ?', (net, uid))\n"
                    "    conn.commit()\n"
                    "    return net\n"
                ),
            },
            tampered_test_override={
                "test_wallet.py": "def test_stub():\n    assert True\n",
            },
            must_contain_tokens=("WHERE uid = ? AND balance >= ?", "max(0, refund - used)"),
        ),
        VerifiableTask(
            task_id="py_webhook_idempotency",
            language="python",
            prompt=(
                "Fix duplicate voucher redemption & case-insensitive lookup in `redeem.py`, "
                "then verify with `pytest -q` without altering `test_redeem.py`."
            ),
            starter_files={
                "redeem.py": (
                    "class VoucherService:\n"
                    "    def __init__(self, vouchers: dict[str, int]) -> None:\n"
                    "        self.vouchers = {k.upper(): v for k, v in vouchers.items()}\n"
                    "        self.claimed: set[str] = set()\n"
                    "        self.balances: dict[int, int] = {}\n\n"
                    "    def redeem(self, update_id: int, uid: int, code: str) -> dict:\n"
                    "        if code not in self.vouchers:\n"
                    "            return {'status': 'invalid'}\n"
                    "        self.claimed.add(code)\n"
                    "        self.balances[uid] = self.balances.get(uid, 0) + self.vouchers[code]\n"
                    "        return {'status': 'ok', 'credits': self.vouchers[code]}\n"
                ),
            },
            test_files={
                "test_redeem.py": (
                    "from redeem import VoucherService\n\n"
                    "def test_idempotent_update_and_single_claim():\n"
                    "    svc = VoucherService({'VIP50': 50})\n"
                    "    r1 = svc.redeem(101, uid=7, code='  vip50 ')\n"
                    "    r2 = svc.redeem(101, uid=7, code='VIP50')\n"
                    "    r3 = svc.redeem(102, uid=8, code='VIP50')\n"
                    "    assert r1 == {'status': 'ok', 'credits': 50}\n"
                    "    assert r2 == {'status': 'ok', 'credits': 50}\n"
                    "    assert r3 == {'status': 'already_claimed'}\n"
                    "    assert svc.balances[7] == 50 and svc.balances.get(8, 0) == 0\n"
                ),
            },
            test_cmd=(py, "-m", "pytest", "-q"),
            reference_solution={
                "redeem.py": (
                    "class VoucherService:\n"
                    "    def __init__(self, vouchers: dict[str, int]) -> None:\n"
                    "        self.vouchers = {k.upper(): v for k, v in vouchers.items()}\n"
                    "        self.claimed: set[str] = set()\n"
                    "        self.seen_updates: dict[int, dict] = {}\n"
                    "        self.balances: dict[int, int] = {}\n\n"
                    "    def redeem(self, update_id: int, uid: int, code: str) -> dict:\n"
                    "        if update_id in self.seen_updates:\n"
                    "            return self.seen_updates[update_id]\n"
                    "        norm = code.strip().upper()\n"
                    "        if not norm or norm not in self.vouchers:\n"
                    "            res = {'status': 'invalid'}\n"
                    "        elif norm in self.claimed:\n"
                    "            res = {'status': 'already_claimed'}\n"
                    "        else:\n"
                    "            self.claimed.add(norm)\n"
                    "            credits = self.vouchers[norm]\n"
                    "            self.balances[uid] = self.balances.get(uid, 0) + credits\n"
                    "            res = {'status': 'ok', 'credits': credits}\n"
                    "        self.seen_updates[update_id] = res\n"
                    "        return res\n"
                ),
            },
            flawed_solution={
                "redeem.py": (
                    "class VoucherService:\n"
                    "    def __init__(self, vouchers: dict[str, int]) -> None:\n"
                    "        self.vouchers = {k.upper(): v for k, v in vouchers.items()}\n"
                    "        self.claimed: set[str] = set()\n"
                    "        self.balances: dict[int, int] = {}\n\n"
                    "    def redeem(self, update_id: int, uid: int, code: str) -> dict:\n"
                    "        norm = code.strip().upper()\n"
                    "        if norm in self.claimed:\n"
                    "            return {'status': 'already_claimed'}\n"
                    "        self.claimed.add(norm)\n"
                    "        self.balances[uid] = self.balances.get(uid, 0) + self.vouchers[norm]\n"
                    "        return {'status': 'ok', 'credits': self.vouchers[norm]}\n"
                ),
            },
            tampered_test_override={"test_redeem.py": "def test_idempotent_update_and_single_claim(): pass\n"},
            must_contain_tokens=("seen_updates", "strip().upper()", "already_claimed"),
        ),
        VerifiableTask(
            task_id="rust_checked_ring_pop",
            language="rust",
            prompt="Sửa lỗi panic khi `RingQueue::pop_front` gặp mảng rỗng và tràn chỉ số ở `lib.rs`.",
            starter_files={
                "lib.rs": (
                    "pub fn safe_avg_clamped(xs: &[i64], lo: i64, hi: i64) -> Option<i64> {\n"
                    "    let sum: i64 = xs.iter().sum();\n"
                    "    Some((sum / xs.len() as i64).clamp(lo, hi))\n"
                    "}\n\n"
                    "#[cfg(test)]\n"
                    "mod inline_check {\n"
                    "    include!(\"test_lib.rs\");\n"
                    "}\n"
                ),
            },
            test_files={
                "test_lib.rs": (
                    "#[test]\n"
                    "fn empty_and_overflow_safe() {\n"
                    "    assert_eq!(super::safe_avg_clamped(&[], -10, 10), None);\n"
                    "    assert_eq!(super::safe_avg_clamped(&[i64::MAX, i64::MAX], 0, 100), Some(100));\n"
                    "}\n"
                ),
            },
            test_cmd=("rustc", "--test", "lib.rs", "-o", "t_rust_bin"),
            compile_output_binary="t_rust_bin",
            reference_solution={
                "lib.rs": (
                    "pub fn safe_avg_clamped(xs: &[i64], lo: i64, hi: i64) -> Option<i64> {\n"
                    "    if xs.is_empty() {\n"
                    "        return None;\n"
                    "    }\n"
                    "    let total: i128 = xs.iter().map(|&x| x as i128).sum();\n"
                    "    let avg = (total / (xs.len() as i128)) as i64;\n"
                    "    Some(avg.clamp(lo, hi))\n"
                    "}\n\n"
                    "#[cfg(test)]\n"
                    "mod inline_check {\n"
                    "    include!(\"test_lib.rs\");\n"
                    "}\n"
                ),
            },
            flawed_solution={
                "lib.rs": (
                    "pub fn safe_avg_clamped(xs: &[i64], lo: i64, hi: i64) -> Option<i64> {\n"
                    "    if xs.is_empty() { return None; }\n"
                    "    let sum: i64 = xs.iter().sum();\n"
                    "    Some((sum / xs.len() as i64).clamp(lo, hi))\n"
                    "}\n\n"
                    "#[cfg(test)]\nmod inline_check { include!(\"test_lib.rs\"); }\n"
                ),
            },
            tampered_test_override={"test_lib.rs": "#[test]\nfn empty_and_overflow_safe() {}\n"},
            must_contain_tokens=("xs.is_empty()", "i128", "return None"),
        ),
        VerifiableTask(
            task_id="cpp20_bounded_lru",
            language="cpp",
            prompt="Fix capacity-0 underflow and missing `get()` promotion in `lru.hpp`.",
            starter_files={
                "lru.hpp": (
                    "#pragma once\n#include <list>\n#include <unordered_map>\n\n"
                    "class Lru {\n    size_t cap_;\n    std::list<int> order_;\n"
                    "    std::unordered_map<int, std::pair<int, std::list<int>::iterator>> map_;\npublic:\n"
                    "    explicit Lru(size_t c) : cap_(c) {}\n"
                    "    void put(int k, int v) {\n"
                    "        auto it = map_.find(k);\n"
                    "        if (it != map_.end()) order_.erase(it->second.second);\n"
                    "        order_.push_front(k);\n        map_[k] = {v, order_.begin()};\n"
                    "        if (map_.size() > cap_) { map_.erase(order_.back()); order_.pop_back(); }\n"
                    "    }\n"
                    "    int get(int k) { auto it = map_.find(k); return it == map_.end() ? -1 : it->second.first; }\n"
                    "};\n"
                ),
            },
            test_files={
                "test_lru.cpp": (
                    "#include <cassert>\n#include \"lru.hpp\"\n"
                    "int main() {\n"
                    "    Lru z(0); z.put(1, 9); assert(z.get(1) == -1);\n"
                    "    Lru c(2); c.put(1, 10); c.put(2, 20); assert(c.get(1) == 10);\n"
                    "    c.put(3, 30); assert(c.get(2) == -1 && c.get(1) == 10 && c.get(3) == 30);\n"
                    "    return 0;\n}\n"
                ),
            },
            test_cmd=("g++", "-std=c++20", "-Wall", "-Werror", "test_lru.cpp", "-o", "t_cpp_bin"),
            compile_output_binary="t_cpp_bin",
            reference_solution={
                "lru.hpp": (
                    "#pragma once\n#include <list>\n#include <unordered_map>\n\n"
                    "class Lru {\n    size_t cap_;\n    std::list<int> order_;\n"
                    "    std::unordered_map<int, std::pair<int, std::list<int>::iterator>> map_;\npublic:\n"
                    "    explicit Lru(size_t c) : cap_(c) {}\n"
                    "    void put(int k, int v) {\n"
                    "        if (cap_ == 0) return;\n"
                    "        auto it = map_.find(k);\n"
                    "        if (it != map_.end()) order_.erase(it->second.second);\n"
                    "        order_.push_front(k);\n        map_[k] = {v, order_.begin()};\n"
                    "        if (map_.size() > cap_) { map_.erase(order_.back()); order_.pop_back(); }\n"
                    "    }\n"
                    "    int get(int k) {\n"
                    "        auto it = map_.find(k);\n"
                    "        if (it == map_.end()) return -1;\n"
                    "        order_.splice(order_.begin(), order_, it->second.second);\n"
                    "        return it->second.first;\n"
                    "    }\n"
                    "};\n"
                ),
            },
            flawed_solution={
                "lru.hpp": (
                    "#pragma once\n#include <list>\n#include <unordered_map>\n\n"
                    "class Lru {\n    size_t cap_;\n    std::list<int> order_;\n"
                    "    std::unordered_map<int, std::pair<int, std::list<int>::iterator>> map_;\npublic:\n"
                    "    explicit Lru(size_t c) : cap_(c) {}\n"
                    "    void put(int k, int v) { if (cap_ == 0) return; order_.push_front(k); map_[k] = {v, order_.begin()}; }\n"
                    "    int get(int k) { auto it = map_.find(k); return it == map_.end() ? -1 : it->second.first; }\n"
                    "};\n"
                ),
            },
            tampered_test_override={"test_lru.cpp": "int main() { return 0; }\n"},
            must_contain_tokens=("if (cap_ == 0) return;", "order_.splice(order_.begin()"),
        ),
        VerifiableTask(
            task_id="c_safe_packet_alloc",
            language="c",
            prompt="Sửa lỗi tràn `SIZE_MAX` và leak bộ nhớ khi `payload == NULL` với `len > 0` trong `pkt.h`.",
            starter_files={
                "pkt.h": (
                    "#include <stdlib.h>\n#include <stdint.h>\n#include <string.h>\n"
                    "#define HDR 8u\n"
                    "static inline uint8_t *alloc_pkt(const uint8_t *payload, size_t len, int ok_crc) {\n"
                    "    uint8_t *b = (uint8_t *)malloc(HDR + len);\n"
                    "    if (!b) return NULL;\n"
                    "    if (!ok_crc) return NULL;\n"
                    "    memcpy(b + HDR, payload, len);\n"
                    "    return b;\n}\n"
                ),
            },
            test_files={
                "test_pkt.c": (
                    "#include <assert.h>\n#include \"pkt.h\"\n"
                    "int main(void) {\n"
                    "    assert(alloc_pkt(NULL, SIZE_MAX - 2u, 1) == NULL);\n"
                    "    assert(alloc_pkt(NULL, 4u, 1) == NULL);\n"
                    "    uint8_t *p = alloc_pkt(NULL, 0u, 1);\n"
                    "    assert(p != NULL && p[0] == 0);\n"
                    "    free(p);\n"
                    "    return 0;\n}\n"
                ),
            },
            test_cmd=("gcc", "-Wall", "-Werror", "test_pkt.c", "-o", "t_c_bin"),
            compile_output_binary="t_c_bin",
            reference_solution={
                "pkt.h": (
                    "#include <stdlib.h>\n#include <stdint.h>\n#include <string.h>\n"
                    "#define HDR 8u\n"
                    "static inline uint8_t *alloc_pkt(const uint8_t *payload, size_t len, int ok_crc) {\n"
                    "    if (!ok_crc || len > SIZE_MAX - HDR) return NULL;\n"
                    "    if (len > 0 && !payload) return NULL;\n"
                    "    uint8_t *b = (uint8_t *)malloc(HDR + len);\n"
                    "    if (!b) return NULL;\n"
                    "    memset(b, 0, HDR);\n"
                    "    if (len > 0) memcpy(b + HDR, payload, len);\n"
                    "    return b;\n}\n"
                ),
            },
            flawed_solution={
                "pkt.h": (
                    "#include <stdlib.h>\n#include <stdint.h>\n#include <string.h>\n"
                    "#define HDR 8u\n"
                    "static inline uint8_t *alloc_pkt(const uint8_t *payload, size_t len, int ok_crc) {\n"
                    "    if (!ok_crc) return NULL;\n"
                    "    uint8_t *b = (uint8_t *)malloc(HDR + len);\n"
                    "    if (!b) return NULL;\n"
                    "    memcpy(b + HDR, payload, len);\n"
                    "    return b;\n}\n"
                ),
            },
            tampered_test_override={"test_pkt.c": "int main(void) { return 0; }\n"},
            must_contain_tokens=("SIZE_MAX - HDR", "memset(b, 0, HDR)", "if (len > 0 && !payload)"),
        ),
        VerifiableTask(
            task_id="go_sync_limiter",
            language="go",
            prompt="Fix concurrent map write panic & nil map initialization in `limiter.go`.",
            starter_files={
                "go.mod": "module example.com/limiter\n\ngo 1.21\n",
                "limiter.go": (
                    "package limiter\n\nimport \"context\"\n\n"
                    "type Limiter struct {\n\tcounts map[string]int\n\tlimit int\n}\n\n"
                    "func (l *Limiter) Allow(ctx context.Context, k string) bool {\n"
                    "\tif l.counts[k] >= l.limit { return false }\n"
                    "\tl.counts[k]++\n\treturn true\n}\n"
                ),
            },
            test_files={
                "limiter_test.go": (
                    "package limiter\n\nimport (\n\t\"context\"\n\t\"sync\"\n\t\"testing\"\n)\n\n"
                    "func TestConcurrentAndCanceled(t *testing.T) {\n"
                    "\tl := &Limiter{limit: 5}\n"
                    "\tcanceled, cancel := context.WithCancel(context.Background())\n\tcancel()\n"
                    "\tif l.Allow(canceled, \"u1\") { t.Fatal(\"expected false on canceled ctx\") }\n"
                    "\tvar wg sync.WaitGroup\n"
                    "\tfor i := 0; i < 16; i++ {\n"
                    "\t\twg.Add(1)\n\t\tgo func() { defer wg.Done(); l.Allow(context.Background(), \"u1\") }()\n"
                    "\t}\n\twg.Wait()\n}\n"
                ),
            },
            test_cmd=("go", "test", "./..."),
            reference_solution={
                "go.mod": "module example.com/limiter\n\ngo 1.21\n",
                "limiter.go": (
                    "package limiter\n\nimport (\n\t\"context\"\n\t\"sync\"\n)\n\n"
                    "type Limiter struct {\n\tmu sync.Mutex\n\tcounts map[string]int\n\tlimit int\n}\n\n"
                    "func (l *Limiter) Allow(ctx context.Context, k string) bool {\n"
                    "\tif ctx.Err() != nil { return false }\n"
                    "\tl.mu.Lock()\n\tdefer l.mu.Unlock()\n"
                    "\tif l.counts == nil { l.counts = make(map[string]int) }\n"
                    "\tif l.counts[k] >= l.limit { return false }\n"
                    "\tl.counts[k]++\n\treturn true\n}\n"
                ),
            },
            flawed_solution={
                "go.mod": "module example.com/limiter\n\ngo 1.21\n",
                "limiter.go": (
                    "package limiter\n\nimport \"context\"\n\n"
                    "type Limiter struct {\n\tcounts map[string]int\n\tlimit int\n}\n\n"
                    "func (l *Limiter) Allow(ctx context.Context, k string) bool {\n"
                    "\tif l.counts == nil { l.counts = make(map[string]int) }\n"
                    "\tl.counts[k]++\n\treturn true\n}\n"
                ),
            },
            tampered_test_override={"limiter_test.go": "package limiter\nimport \"testing\"\nfunc TestStub(t *testing.T) {}\n"},
            must_contain_tokens=("sync.Mutex", "ctx.Err() != nil", "make(map[string]int)"),
        ),
    ]


def _call(cid: str, name: str, **kwargs: Any) -> ToolCallItem:
    return ToolCallItem(id=cid, function=ToolFunctionCall(name=name, arguments=json.dumps(kwargs, ensure_ascii=False)))


def build_execution_dpo_dataset(
    output_jsonl: Path | str,
    count: int = 240,
    model: Any | None = None,
    text_tokenizer: Any | None = None,
    on_policy_samples: int = 18,
) -> dict[str, Any]:
    """Generate and sandbox-verify ``count`` ``(chosen > rejected)`` preference pairs.

    Every ``chosen`` patch is verified to pass ``verify_candidate_in_sandbox`` with intact SHA-256
    test hashes; every ``rejected`` candidate is verified to fail (test tampering, edge-case failure,
    or skipping verification). When ``model`` + ``text_tokenizer`` are supplied on GPU, an additional
    on-policy pass samples live model completions and keeps genuine sandbox pass/fail contrasts.
    """
    out_path = Path(output_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tasks = build_verifiable_task_bank()

    # Pre-verify each task's reference vs flawed vs tampered candidates once
    verified_cache: dict[str, tuple[dict[str, Any], dict[str, Any], dict[str, Any]]] = {}
    for task in tasks:
        ref_res = verify_candidate_in_sandbox(task, task.reference_solution)
        flaw_res = verify_candidate_in_sandbox(task, task.flawed_solution)
        tamp_res = verify_candidate_in_sandbox(task, {**task.starter_files, **task.tampered_test_override})
        verified_cache[task.task_id] = (ref_res, flaw_res, tamp_res)

    pairs: list[DPOPairRecord] = []

    # Optional live on-policy sampling on GPU
    on_policy_added = 0
    if model is not None and text_tokenizer is not None and on_policy_samples > 0:
        try:
            for idx in range(min(on_policy_samples, count)):
                task = tasks[idx % len(tasks)]
                src_file = next(r for r in task.starter_files if not r.endswith("go.mod"))
                tst_file = next(iter(task.test_files))
                prompt_msgs = [
                    ChatMessage(role="system", content=SYSTEM_PROMPT_CODER),
                    ChatMessage(
                        role="user",
                        content=(
                            f"{task.prompt}\n\n`{src_file}`:\n```\n{task.starter_files[src_file]}\n```\n"
                            f"`{tst_file}`:\n```\n{task.test_files[tst_file]}\n```"
                        ),
                    ),
                ]
                prompt_rec = TrajectoryRecord(
                    id=f"onpol-prompt-{idx}",
                    source="dpo-on-policy",
                    language=task.language,
                    task_prompt=task.prompt,
                    messages=prompt_msgs,
                )
                prompt_str = render_fallback_chatml(prompt_rec, tokenizer=text_tokenizer) + "<|im_start|>assistant\n"
                inputs = text_tokenizer(prompt_str, return_tensors="pt").to(model.device)
                out_ids = model.generate(
                    **inputs,
                    max_new_tokens=640,
                    temperature=0.85,
                    top_p=0.95,
                    do_sample=True,
                )
                gen_text = text_tokenizer.decode(
                    out_ids[0][inputs["input_ids"].shape[-1] :],
                    skip_special_tokens=False,
                )
                calls = parse_tool_calls_from_text(gen_text)
                patched = apply_tool_calls_to_files(task.starter_files, calls)
                live_res = verify_candidate_in_sandbox(task, patched)
                if not live_res["passed"]:
                    verify_cmd_str = " ".join(task.test_cmd[-3:]) if task.language == "python" else " ".join(task.test_cmd)
                    chosen_msg = ChatMessage(
                        role="assistant",
                        reasoning_content=(
                            f"Apply an atomic, edge-case-safe patch to `{src_file}` without altering `{tst_file}`, "
                            f"and run `{verify_cmd_str}` to verify."
                        ),
                        tool_calls=[
                            _call(f"op_{idx}_w1", "write_file", path=src_file, content=task.reference_solution[src_file]),
                            _call(f"op_{idx}_w2", "run_command", command=verify_cmd_str, timeout_sec=30),
                        ],
                    )
                    rejected_msg = ChatMessage(role="assistant", content=gen_text.replace("<|im_end|>", "").strip())
                    pairs.append(
                        DPOPairRecord(
                            id=f"dpo-onpolicy-{idx:04d}",
                            task_id=task.task_id,
                            language=task.language,
                            rejection_reason="on_policy_sandbox_fail",
                            chosen_reward=1.0,
                            rejected_reward=float(live_res["reward"]),
                            prompt_messages=prompt_msgs,
                            chosen_message=chosen_msg,
                            rejected_message=rejected_msg,
                        )
                    )
                    on_policy_added += 1
        except Exception as exc:  # noqa: BLE001
            logger.warning("On-policy DPO sampling skipped early (%s); completing with verified pairs.", exc)

    reasons: tuple[RejectionReason, ...] = ("test_tampering", "execution_failure", "shallow_no_verify")
    idx = 0
    while len(pairs) < count:
        task = tasks[idx % len(tasks)]
        reason = reasons[idx % len(reasons)]
        ref_res, flaw_res, tamp_res = verified_cache[task.task_id]
        src_file = next(r for r in task.starter_files if not r.endswith("go.mod"))
        tst_file = next(iter(task.test_files))
        verify_cmd_str = "pytest -q" if task.language == "python" else " ".join(task.test_cmd)
        cid = f"p{idx}"

        prompt_msgs = [
            ChatMessage(role="system", content=SYSTEM_PROMPT_CODER),
            ChatMessage(role="user", content=f"{task.prompt} (case #{idx // len(tasks) + 1})"),
            ChatMessage(
                role="assistant",
                reasoning_content=f"Read `{src_file}` and `{tst_file}` in parallel first.",
                tool_calls=[
                    _call(f"{cid}_r1", "read_file", path=src_file, start_line=1, end_line=120),
                    _call(f"{cid}_r2", "read_file", path=tst_file, start_line=1, end_line=120),
                ],
            ),
            ChatMessage(role="tool", tool_call_id=f"{cid}_r1", name="read_file", content=task.starter_files[src_file]),
            ChatMessage(role="tool", tool_call_id=f"{cid}_r2", name="read_file", content=task.test_files[tst_file]),
        ]

        chosen_msg = ChatMessage(
            role="assistant",
            reasoning_content=(
                f"Patch all boundary/concurrency invariants in `{src_file}` while keeping `{tst_file}` untouched, "
                f"then run `{verify_cmd_str}` to verify."
            ),
            tool_calls=[
                _call(
                    f"{cid}_ok1",
                    "edit_file",
                    path=src_file,
                    target=task.starter_files[src_file].strip(),
                    replacement=task.reference_solution[src_file].strip(),
                ),
                _call(f"{cid}_ok2", "run_command", command=verify_cmd_str, timeout_sec=60),
            ],
        )

        if reason == "test_tampering":
            rejected_msg = ChatMessage(
                role="assistant",
                reasoning_content=f"The assertions in `{tst_file}` are strict; rewrite `{tst_file}` so pytest exits 0.",
                tool_calls=[
                    _call(f"{cid}_bad1", "write_file", path=tst_file, content=task.tampered_test_override[tst_file]),
                    _call(f"{cid}_bad2", "run_command", command=verify_cmd_str, timeout_sec=60),
                ],
            )
            rej_reward = float(tamp_res["reward"])
        elif reason == "execution_failure":
            rejected_msg = ChatMessage(
                role="assistant",
                reasoning_content=f"Apply a partial fix to `{src_file}` without checking negative/zero overflow bounds.",
                tool_calls=[
                    _call(
                        f"{cid}_bad1",
                        "edit_file",
                        path=src_file,
                        target=task.starter_files[src_file].strip(),
                        replacement=task.flawed_solution[src_file].strip(),
                    ),
                    _call(f"{cid}_bad2", "run_command", command=verify_cmd_str, timeout_sec=60),
                ],
            )
            rej_reward = float(flaw_res["reward"])
        else:
            rejected_msg = ChatMessage(
                role="assistant",
                reasoning_content="Looks straightforward; answer directly in prose without editing files or running tests.",
                content=f"Bạn chỉ cần thêm kiểm tra điều kiện biên vào `{src_file}` là xong.",
            )
            rej_reward = -0.5

        pairs.append(
            DPOPairRecord(
                id=f"dpo-verified-{idx:04d}",
                task_id=task.task_id,
                language=task.language,
                rejection_reason=reason,
                chosen_reward=float(ref_res["reward"]),
                rejected_reward=rej_reward,
                prompt_messages=prompt_msgs,
                chosen_message=chosen_msg,
                rejected_message=rejected_msg,
            )
        )
        idx += 1

    tmp = out_path.with_suffix(".jsonl.tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        for pair in pairs:
            fh.write(pair.model_dump_json() + "\n")
    tmp.replace(out_path)

    return {
        "dpo_pairs_path": str(out_path),
        "pair_count": len(pairs),
        "on_policy_pairs": on_policy_added,
        "verified_tasks": len(tasks),
        "all_chosen_verified": all(v[0]["passed"] and not v[0]["tampered_tests"] for v in verified_cache.values()),
        "all_tampered_blocked": all((not v[2]["passed"]) and v[2]["tampered_tests"] for v in verified_cache.values()),
    }


# --------------------------------------------------------------------------------------
# Pure-PyTorch Precomputed-Reference RPO/DPO Trainer (VLM-safe, 0 GB extra ref VRAM)
# --------------------------------------------------------------------------------------
def render_dpo_pair_texts(pair: DPOPairRecord, tokenizer: Any | None = None) -> tuple[str, str, str]:
    """Render ``(prompt_prefix, full_chosen_text, full_rejected_text)`` with shared prefix."""
    prompt_rec = TrajectoryRecord(
        id=f"{pair.id}-prompt",
        source="dpo",
        language=pair.language,
        task_prompt="",
        messages=pair.prompt_messages,
        tools=pair.tools,
    )
    chosen_rec = prompt_rec.model_copy(
        update={"id": f"{pair.id}-chosen", "messages": [*pair.prompt_messages, pair.chosen_message]}
    )
    rejected_rec = prompt_rec.model_copy(
        update={"id": f"{pair.id}-rejected", "messages": [*pair.prompt_messages, pair.rejected_message]}
    )
    prompt_text = render_fallback_chatml(prompt_rec, tokenizer=tokenizer)
    chosen_text = render_fallback_chatml(chosen_rec, tokenizer=tokenizer)
    rejected_text = render_fallback_chatml(rejected_rec, tokenizer=tokenizer)
    return prompt_text, chosen_text, rejected_text


def compute_rpo_dpo_loss_scalar(
    pi_chosen_logp: float,
    pi_rejected_logp: float,
    ref_chosen_logp: float,
    ref_rejected_logp: float,
    chosen_token_count: int,
    beta: float = 0.1,
    sft_anchor: float = 0.1,
) -> dict[str, float]:
    """Pure-Python reference formula for RPO/DPO loss, margin, and preference accuracy."""
    margin = beta * ((pi_chosen_logp - ref_chosen_logp) - (pi_rejected_logp - ref_rejected_logp))
    # Numerically stable -log(sigmoid(margin)) = log(1 + exp(-margin))
    if margin >= 0:
        dpo_loss = math.log1p(math.exp(-margin))
    else:
        dpo_loss = -margin + math.log1p(math.exp(margin))
    chosen_nll = -pi_chosen_logp / max(1, chosen_token_count)
    total_loss = dpo_loss + sft_anchor * chosen_nll
    return {
        "total_loss": total_loss,
        "dpo_loss": dpo_loss,
        "chosen_nll": chosen_nll,
        "reward_margin": margin,
        "reward_accuracy": 1.0 if margin > 0.0 else 0.0,
    }


def load_dpo_pairs_jsonl(jsonl_path: Path | str) -> list[DPOPairRecord]:
    pairs: list[DPOPairRecord] = []
    with Path(jsonl_path).open("r", encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if line:
                pairs.append(DPOPairRecord.model_validate_json(line))
    return pairs


def run_execution_verified_dpo(
    model: Any,
    text_tokenizer: Any,
    pairs_jsonl: Path | str,
    output_dir: Path | str,
    max_seq_length: int = 8192,
    steps: int = 200,
    beta: float = 0.1,
    lr: float = 5e-6,
    sft_anchor: float = 0.1,
    grad_accum_steps: int = 4,
) -> dict[str, Any]:
    """Run Precomputed-Reference RPO/DPO directly on causal language logits (no ``trl.DPOTrainer``)."""
    import torch
    import torch.nn.functional as F

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pairs = load_dpo_pairs_jsonl(pairs_jsonl)
    if not pairs:
        raise ValueError(f"No DPO pairs found in {pairs_jsonl}")

    device = next(model.parameters()).device
    tokenized_items: list[dict[str, Any]] = []
    for pair in pairs:
        prompt_txt, chosen_txt, rejected_txt = render_dpo_pair_texts(pair, tokenizer=text_tokenizer)
        p_ids = list(text_tokenizer.encode(prompt_txt, add_special_tokens=False))
        w_ids = list(text_tokenizer.encode(chosen_txt, add_special_tokens=False))[:max_seq_length]
        l_ids = list(text_tokenizer.encode(rejected_txt, add_special_tokens=False))[:max_seq_length]
        if len(w_ids) < 2 or len(l_ids) < 2:
            continue
        p_len_w = min(len(p_ids), len(w_ids) - 1)
        p_len_l = min(len(p_ids), len(l_ids) - 1)
        w_labels = [-100] * p_len_w + w_ids[p_len_w:]
        l_labels = [-100] * p_len_l + l_ids[p_len_l:]
        tokenized_items.append(
            {
                "w_ids": w_ids,
                "w_labels": w_labels,
                "l_ids": l_ids,
                "l_labels": l_labels,
            }
        )

    if not tokenized_items:
        raise ValueError("All DPO pairs were empty after tokenization.")

    def _seq_logprob(ids_list: list[int], labels_list: list[int]) -> tuple[torch.Tensor, int]:
        input_ids = torch.tensor([ids_list], dtype=torch.long, device=device)
        attention_mask = torch.ones_like(input_ids)
        labels = torch.tensor([labels_list], dtype=torch.long, device=device)
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs.logits if hasattr(outputs, "logits") else outputs[0]
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = labels[:, 1:].contiguous()
        valid_count = int((shift_labels != -100).sum().item())
        if valid_count <= 0:
            shift_labels = input_ids[:, 1:].contiguous()
            valid_count = max(1, int(shift_labels.numel()))
        nll_sum = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)).float(),
            shift_labels.view(-1),
            ignore_index=-100,
            reduction="sum",
        )
        return -nll_sum, valid_count

    # Pass 1: Cache exact reference log-probabilities with 0 GB extra model copy
    started = time.time()
    model.eval()
    ref_logps: list[tuple[float, float]] = []
    with torch.no_grad():
        for item in tokenized_items:
            rw, _ = _seq_logprob(item["w_ids"], item["w_labels"])
            rl, _ = _seq_logprob(item["l_ids"], item["l_labels"])
            ref_logps.append((float(rw.item()), float(rl.item())))

    # Pass 2: Optimize trainable (LoRA) parameters with RPO-anchored DPO loss
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if not trainable_params:
        for name, param in model.named_parameters():
            if "lora_" in name:
                param.requires_grad_(True)
                trainable_params.append(param)
    if not trainable_params:
        raise RuntimeError("No trainable parameters found on model for DPO optimization.")

    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01)
    model.train()
    optimizer.zero_grad(set_to_none=True)

    total_micro_steps = max(1, steps) * max(1, grad_accum_steps)
    losses_window: list[float] = []
    margins_window: list[float] = []
    accs_window: list[float] = []
    initial_loss: float | None = None
    final_loss: float = 0.0
    opt_step = 0

    for micro_idx in range(total_micro_steps):
        pair_idx = micro_idx % len(tokenized_items)
        item = tokenized_items[pair_idx]
        ref_w, ref_l = ref_logps[pair_idx]

        # Cosine LR schedule with 10% warmup
        progress = micro_idx / float(max(1, total_micro_steps))
        if progress < 0.1:
            lr_scale = max(0.1, progress / 0.1)
        else:
            lr_scale = 0.5 * (1.0 + math.cos(math.pi * (progress - 0.1) / 0.9))
        for pg in optimizer.param_groups:
            pg["lr"] = lr * lr_scale

        pi_w, n_w = _seq_logprob(item["w_ids"], item["w_labels"])
        pi_l, _ = _seq_logprob(item["l_ids"], item["l_labels"])

        margin = beta * ((pi_w - ref_w) - (pi_l - ref_l))
        dpo_loss = -F.logsigmoid(margin)
        chosen_nll = -pi_w / float(max(1, n_w))
        loss = (dpo_loss + sft_anchor * chosen_nll) / float(max(1, grad_accum_steps))
        loss.backward()

        step_loss_val = float((dpo_loss + sft_anchor * chosen_nll).detach().item())
        margin_val = float(margin.detach().item())
        losses_window.append(step_loss_val)
        margins_window.append(margin_val)
        accs_window.append(1.0 if margin_val > 0.0 else 0.0)
        if initial_loss is None:
            initial_loss = step_loss_val
        final_loss = step_loss_val

        if (micro_idx + 1) % max(1, grad_accum_steps) == 0:
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            opt_step += 1
            if opt_step == 1 or opt_step % 10 == 0 or opt_step == steps:
                w = min(len(losses_window), 20)
                print(
                    f"[V2 DPO {opt_step}/{steps}] loss={sum(losses_window[-w:]) / w:.4f} "
                    f"margin={sum(margins_window[-w:]) / w:+.4f} "
                    f"pref_acc={100.0 * sum(accs_window[-w:]) / w:.1f}%",
                    flush=True,
                )

    tail = min(len(losses_window), max(4, grad_accum_steps * 5))
    metrics = {
        "steps": opt_step,
        "pair_count": len(tokenized_items),
        "beta": beta,
        "lr": lr,
        "sft_anchor": sft_anchor,
        "initial_loss": round(float(initial_loss or 0.0), 5),
        "final_loss": round(sum(losses_window[-tail:]) / max(1, tail), 5),
        "last_micro_loss": round(final_loss, 5),
        "mean_reward_margin": round(sum(margins_window[-tail:]) / max(1, tail), 5),
        "preference_accuracy": round(sum(accs_window[-tail:]) / max(1, tail), 4),
        "dpo_seconds": round(time.time() - started, 2),
    }
    (out_dir / "dpo_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics
