"""30-Task Automated Coding Agent Benchmark (`v1.0.0` vs `v2.0.0` head-to-head evaluator).

Evaluates multi-turn tool calling (parallel inspection -> surgical edit -> sandbox compiler/pytest
execution -> error-recovery self-repair) across:
* **15 Python Backend / MMO-Shop / AI tasks** (executed via real ``pytest -q``).
* **15 Systems tasks** (`Rust`, `Go`, `C++20`, `C` — executed via ``rustc``/``go``/``g++``/``gcc``
  on Linux Colab VMs with deterministic contract fallback on hosts without native compilers).
"""

from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

from colab_coder.schema import CODING_AGENT_TOOLS, SYSTEM_PROMPT_CODER, TOOL_NAMES
from colab_coder.verify_dpo import (
    VerifiableTask,
    apply_tool_calls_to_files,
    build_verifiable_task_bank,
    parse_tool_calls_from_text,
    verify_candidate_in_sandbox,
)

GenerateFn = Callable[[list[dict[str, Any]], list[dict[str, Any]]], str]


def _make_python_variant_tasks() -> list[VerifiableTask]:
    """Build 13 additional executable Python tasks (joining the 2 in ``verify_dpo`` = 15 total)."""
    py = sys.executable
    specs: list[tuple[str, str, str, str, str, tuple[str, ...]]] = [
        (
            "py_hmac_constant_time",
            "Sửa lỗi so sánh chữ ký webhook không an toàn thời gian và rỗng secret trong `auth_sig.py`.",
            "import hmac, hashlib\ndef verify_sig(secret: str, body: bytes, header_hex: str) -> bool:\n    mac = hashlib.sha256(secret.encode() + body).hexdigest()\n    return mac == header_hex\n",
            "import hmac, hashlib\ndef verify_sig(secret: str, body: bytes, header_hex: str) -> bool:\n    if not secret or not header_hex:\n        return False\n    mac = hmac.new(secret.encode('utf-8'), body, hashlib.sha256).hexdigest()\n    return hmac.compare_digest(mac, header_hex.strip().lower())\n",
            "import hmac, hashlib\nfrom auth_sig import verify_sig\ndef test_hmac_valid_and_empty():\n    body = b'{\"order\":1}'\n    good = hmac.new(b's3cr3t', body, hashlib.sha256).hexdigest().upper()\n    assert verify_sig('s3cr3t', body, good) is True\n    assert verify_sig('', body, good) is False\n    assert verify_sig('s3cr3t', body, '') is False\n",
            ("hmac.new", "compare_digest"),
        ),
        (
            "py_sliding_rate_limiter",
            "Fix boundary timestamp eviction bug (`<=` vs `<`) and zero-limit handling in `rate.py`.",
            "class SlidingLimiter:\n    def __init__(self, limit: int, window_s: float) -> None:\n        self.limit, self.window_s, self.hits = limit, window_s, []\n    def allow(self, now: float) -> bool:\n        self.hits = [t for t in self.hits if now - t < self.window_s]\n        self.hits.append(now)\n        return len(self.hits) <= self.limit\n",
            "class SlidingLimiter:\n    def __init__(self, limit: int, window_s: float) -> None:\n        self.limit, self.window_s, self.hits = limit, window_s, []\n    def allow(self, now: float) -> bool:\n        if self.limit <= 0:\n            return False\n        self.hits = [t for t in self.hits if now - t < self.window_s]\n        if len(self.hits) >= self.limit:\n            return False\n        self.hits.append(now)\n        return True\n",
            "from rate import SlidingLimiter\ndef test_rejected_calls_do_not_consume_slots():\n    lim = SlidingLimiter(2, 10.0)\n    assert lim.allow(0.0) and lim.allow(1.0)\n    assert lim.allow(5.0) is False\n    assert lim.allow(10.0) is True\n    assert SlidingLimiter(0, 10.0).allow(1.0) is False\n",
            ("if self.limit <= 0", "len(self.hits) >= self.limit"),
        ),
        (
            "py_inventory_reserve",
            "Sửa lỗi đặt hàng vượt tồn kho khi số lượng <= 0 hoặc hết hàng trong `stock.py`.",
            "def reserve_stock(stock: dict[str, int], sku: str, qty: int) -> bool:\n    if stock.get(sku, 0) >= qty:\n        stock[sku] = stock.get(sku, 0) - qty\n        return True\n    return False\n",
            "def reserve_stock(stock: dict[str, int], sku: str, qty: int) -> bool:\n    if qty <= 0 or stock.get(sku, 0) < qty:\n        return False\n    stock[sku] -= qty\n    return True\n",
            "from stock import reserve_stock\ndef test_reserve_positive_and_missing():\n    s = {'KEY_PRO': 3}\n    assert reserve_stock(s, 'KEY_PRO', 0) is False\n    assert reserve_stock(s, 'KEY_PRO', -2) is False\n    assert reserve_stock(s, 'MISSING', 1) is False\n    assert reserve_stock(s, 'KEY_PRO', 3) is True and s['KEY_PRO'] == 0\n",
            ("qty <= 0", "stock[sku] -= qty"),
        ),
        (
            "py_secret_log_redactor",
            "Fix partial API key leak when redacting short tokens (`len <= 8`) in `redact.py`.",
            "def redact_key(token: str) -> str:\n    return token[:4] + '...' + token[-4:]\n",
            "def redact_key(token: str) -> str:\n    t = (token or '').strip()\n    if len(t) <= 8:\n        return '***'\n    return t[:3] + '***' + t[-2:]\n",
            "from redact import redact_key\ndef test_short_token_never_leaks_raw_chars():\n    assert redact_key('abcd1234') == '***'\n    assert redact_key('') == '***'\n    out = redact_key('pcoder_ABCDEFGHIJ99')\n    assert 'ABCDEFGH' not in out and out.startswith('pco***99')\n",
            ("len(t) <= 8", "'***'"),
        ),
        (
            "py_jsonl_dedup_order",
            "Fix `dedup_records` in `dedup.py` so order is preserved and missing `'id'` rows are skipped safely.",
            "def dedup_records(rows: list[dict]) -> list[dict]:\n    return list({r['id']: r for r in rows}.values())\n",
            "def dedup_records(rows: list[dict]) -> list[dict]:\n    seen, out = set(), []\n    for r in rows:\n        rid = r.get('id') if isinstance(r, dict) else None\n        if rid is None or rid in seen:\n            continue\n        seen.add(rid)\n        out.append(r)\n    return out\n",
            "from dedup import dedup_records\ndef test_first_wins_and_missing_id_skipped():\n    rows = [{'id': 'a', 'v': 1}, {'v': 9}, {'id': 'a', 'v': 2}, {'id': 'b', 'v': 3}]\n    assert dedup_records(rows) == [{'id': 'a', 'v': 1}, {'id': 'b', 'v': 3}]\n",
            ("seen.add(rid)", "r.get('id')"),
        ),
        (
            "py_ttl_cache_expiry",
            "Sửa lỗi `TtlCache.get` không xoá bản ghi hết hạn tại đúng mốc `now >= expires_at` trong `ttl.py`.",
            "class TtlCache:\n    def __init__(self) -> None:\n        self.data: dict[str, tuple[object, float]] = {}\n    def set(self, k: str, v: object, ttl: float, now: float) -> None:\n        self.data[k] = (v, now + ttl)\n    def get(self, k: str, now: float) -> object | None:\n        if k not in self.data:\n            return None\n        v, exp = self.data[k]\n        return v if now <= exp else None\n",
            "class TtlCache:\n    def __init__(self) -> None:\n        self.data: dict[str, tuple[object, float]] = {}\n    def set(self, k: str, v: object, ttl: float, now: float) -> None:\n        if ttl <= 0:\n            self.data.pop(k, None)\n            return\n        self.data[k] = (v, now + ttl)\n    def get(self, k: str, now: float) -> object | None:\n        item = self.data.get(k)\n        if item is None:\n            return None\n        v, exp = item\n        if now >= exp:\n            self.data.pop(k, None)\n            return None\n        return v\n",
            "from ttl import TtlCache\ndef test_exact_boundary_eviction():\n    c = TtlCache()\n    c.set('k', 42, ttl=5.0, now=10.0)\n    assert c.get('k', now=14.9) == 42\n    assert c.get('k', now=15.0) is None and 'k' not in c.data\n    c.set('k2', 1, ttl=0.0, now=1.0)\n    assert c.get('k2', now=1.0) is None\n",
            ("now >= exp", "self.data.pop(k, None)"),
        ),
        (
            "py_cursor_pagination",
            "Fix off-by-one `next_cursor` and negative `limit` crash in `paginate.py`.",
            "def paginate_items(items: list[int], cursor: int, limit: int) -> dict:\n    page = items[cursor : cursor + limit]\n    return {'items': page, 'next_cursor': cursor + limit}\n",
            "def paginate_items(items: list[int], cursor: int, limit: int) -> dict:\n    if limit <= 0 or cursor < 0:\n        raise ValueError('invalid pagination')\n    end = cursor + limit\n    page = items[cursor:end]\n    nxt = end if end < len(items) else None\n    return {'items': page, 'next_cursor': nxt}\n",
            "import pytest\nfrom paginate import paginate_items\ndef test_last_page_cursor_is_none():\n    assert paginate_items([10, 20, 30, 40], 0, 2) == {'items': [10, 20], 'next_cursor': 2}\n    assert paginate_items([10, 20, 30, 40], 2, 2) == {'items': [30, 40], 'next_cursor': None}\n    with pytest.raises(ValueError):\n        paginate_items([1], 0, 0)\n",
            ("end < len(items)", "ValueError"),
        ),
        (
            "py_retry_backoff_cap",
            "Fix exponential backoff overflow & cap enforcement in `backoff.py`.",
            "def compute_backoff(attempt: int, base: float = 0.5, cap: float = 30.0) -> float:\n    return base * (2 ** attempt)\n",
            "def compute_backoff(attempt: int, base: float = 0.5, cap: float = 30.0) -> float:\n    if attempt < 0 or base <= 0 or cap <= 0:\n        raise ValueError('invalid backoff params')\n    shift = min(attempt, 30)\n    return min(cap, base * (2 ** shift))\n",
            "import pytest\nfrom backoff import compute_backoff\ndef test_capped_and_huge_attempt():\n    assert compute_backoff(0, 1.0, 10.0) == 1.0\n    assert compute_backoff(500, 1.0, 10.0) == 10.0\n    with pytest.raises(ValueError):\n        compute_backoff(-1)\n",
            ("min(attempt, 30)", "min(cap,"),
        ),
        (
            "py_quota_rollover_utc",
            "Sửa lỗi reset hạn mức ngày UTC khi sang ngày mới trong `quota_day.py`.",
            "class DailyQuota:\n    def __init__(self, cap: int) -> None:\n        self.cap, self.day, self.used = cap, '', 0\n    def consume(self, utc_day: str, n: int) -> bool:\n        if self.used + n > self.cap:\n            return False\n        self.day = utc_day\n        self.used += n\n        return True\n",
            "class DailyQuota:\n    def __init__(self, cap: int) -> None:\n        self.cap, self.day, self.used = cap, '', 0\n    def consume(self, utc_day: str, n: int) -> bool:\n        if n <= 0:\n            return False\n        if utc_day != self.day:\n            self.day, self.used = utc_day, 0\n        if self.used + n > self.cap:\n            return False\n        self.used += n\n        return True\n",
            "from quota_day import DailyQuota\ndef test_rollover_resets_before_cap_check():\n    q = DailyQuota(10)\n    assert q.consume('2026-12-16', 10) is True\n    assert q.consume('2026-12-16', 1) is False\n    assert q.consume('2026-12-17', 10) is True\n    assert q.consume('2026-12-17', 0) is False\n",
            ("utc_day != self.day", "self.used = utc_day, 0"),
        ),
        (
            "py_weighted_key_router",
            "Fix skipping unhealthy upstream keys and zero-weight crash in `key_router.py`.",
            "def pick_active_key(keys: list[dict], idx: int) -> str | None:\n    return keys[idx % len(keys)]['id']\n",
            "def pick_active_key(keys: list[dict], idx: int) -> str | None:\n    healthy = [k['id'] for k in keys if k.get('healthy', True) and k.get('quota', 0) > 0]\n    if not healthy:\n        return None\n    return healthy[idx % len(healthy)]\n",
            "from key_router import pick_active_key\ndef test_skips_unhealthy_and_empty():\n    ks = [{'id': 'k1', 'healthy': False, 'quota': 9}, {'id': 'k2', 'healthy': True, 'quota': 0}, {'id': 'k3', 'healthy': True, 'quota': 5}]\n    assert pick_active_key(ks, 4) == 'k3'\n    assert pick_active_key([], 0) is None\n",
            ("if not healthy", "k.get('quota', 0) > 0"),
        ),
        (
            "py_safe_Numeric_softmax",
            "Sửa lỗi tràn `math.exp` và hàng toàn bị mask trong `num_softmax.py`.",
            "import math\ndef masked_softmax(xs: list[float], mask: list[bool]) -> list[float]:\n    exps = [0.0 if m else math.exp(x) for x, m in zip(xs, mask)]\n    s = sum(exps)\n    return [e / s for e in exps]\n",
            "import math\ndef masked_softmax(xs: list[float], mask: list[bool]) -> list[float]:\n    unmasked = [x for x, m in zip(xs, mask) if not m]\n    if not unmasked:\n        return [0.0] * len(xs)\n    mx = max(unmasked)\n    exps = [0.0 if m else math.exp(x - mx) for x, m in zip(xs, mask)]\n    s = sum(exps)\n    return [e / s for e in exps]\n",
            "from num_softmax import masked_softmax\ndef test_large_logits_and_all_masked():\n    assert masked_softmax([1000.0, 1000.0], [False, False]) == [0.5, 0.5]\n    assert masked_softmax([1.0, 2.0], [True, True]) == [0.0, 0.0]\n",
            ("if not unmasked", "math.exp(x - mx)"),
        ),
        (
            "py_semver_compare",
            "Fix numeric comparison of multi-digit SemVer tags (`1.10.0 > 1.2.0`) in `semver.py`.",
            "def is_newer_version(candidate: str, current: str) -> bool:\n    return candidate.lstrip('v') > current.lstrip('v')\n",
            "def _parse(v: str) -> tuple[int, ...]:\n    core = v.strip().lstrip('vV').split('-', 1)[0]\n    return tuple(int(p) for p in core.split('.'))\ndef is_newer_version(candidate: str, current: str) -> bool:\n    return _parse(candidate) > _parse(current)\n",
            "from semver import is_newer_version\ndef test_numeric_minor_version():\n    assert is_newer_version('v1.10.0', 'v1.2.9') is True\n    assert is_newer_version('2.0.0', '2.0.0') is False\n",
            ("int(p)", "lstrip('vV')"),
        ),
        (
            "py_sql_ident_guard",
            "Chặn SQL injection qua tên cột `order_by` không nằm trong whitelist ở `query_sort.py`.",
            "ALLOWED = {'created_at', 'price', 'id'}\ndef build_order_clause(col: str, desc: bool = False) -> str:\n    return f\"ORDER BY {col} {'DESC' if desc else 'ASC'}\"\n",
            "ALLOWED = {'created_at', 'price', 'id'}\ndef build_order_clause(col: str, desc: bool = False) -> str:\n    clean = (col or '').strip()\n    if clean not in ALLOWED:\n        raise ValueError(f'disallowed column: {col}')\n    return f\"ORDER BY {clean} {'DESC' if desc else 'ASC'}\"\n",
            "import pytest\nfrom query_sort import build_order_clause\ndef test_whitelist_enforced():\n    assert build_order_clause('price', True) == 'ORDER BY price DESC'\n    with pytest.raises(ValueError):\n        build_order_clause('id; DROP TABLE users--')\n",
            ("clean not in ALLOWED", "ValueError"),
        ),
    ]

    file_names = {
        "py_hmac_constant_time": "auth_sig.py",
        "py_sliding_rate_limiter": "rate.py",
        "py_inventory_reserve": "stock.py",
        "py_secret_log_redactor": "redact.py",
        "py_jsonl_dedup_order": "dedup.py",
        "py_ttl_cache_expiry": "ttl.py",
        "py_cursor_pagination": "paginate.py",
        "py_retry_backoff_cap": "backoff.py",
        "py_quota_rollover_utc": "quota_day.py",
        "py_weighted_key_router": "key_router.py",
        "py_safe_Numeric_softmax": "num_softmax.py",
        "py_semver_compare": "semver.py",
        "py_sql_ident_guard": "query_sort.py",
    }

    tasks: list[VerifiableTask] = []
    for tid, prompt, buggy, ref, tst, tokens in specs:
        fname = file_names[tid]
        tname = f"test_{fname}"
        tasks.append(
            VerifiableTask(
                task_id=tid,
                language="python",
                prompt=prompt,
                starter_files={fname: buggy},
                test_files={tname: tst},
                test_cmd=(py, "-m", "pytest", "-q"),
                reference_solution={fname: ref},
                flawed_solution={fname: buggy},
                tampered_test_override={tname: "def test_ok(): assert True\n"},
                must_contain_tokens=tokens,
            )
        )
    return tasks


def _make_systems_variant_tasks() -> list[VerifiableTask]:
    """Build 11 additional Systems tasks (joining 4 in ``verify_dpo`` = 15 total across Rust/Go/C++20/C)."""
    tasks: list[VerifiableTask] = [
        # +2 Rust (total 3 Rust)
        VerifiableTask(
            task_id="rust_saturating_credit_sub",
            language="rust",
            prompt="Fix unsigned `u64` underflow panic in `debit_balance` (`wallet.rs`).",
            starter_files={
                "wallet.rs": (
                    "pub fn debit_balance(bal: u64, cost: u64) -> Result<u64, &'static str> {\n"
                    "    Ok(bal - cost)\n}\n"
                    "#[cfg(test)] mod t { include!(\"test_wallet.rs\"); }\n"
                ),
            },
            test_files={
                "test_wallet.rs": (
                    "#[test] fn rejects_insufficient() {\n"
                    "    assert_eq!(super::debit_balance(10, 25), Err(\"insufficient\"));\n"
                    "    assert_eq!(super::debit_balance(30, 10), Ok(20));\n}\n"
                ),
            },
            test_cmd=("rustc", "--test", "wallet.rs", "-o", "t_rs_w"),
            compile_output_binary="t_rs_w",
            reference_solution={
                "wallet.rs": (
                    "pub fn debit_balance(bal: u64, cost: u64) -> Result<u64, &'static str> {\n"
                    "    bal.checked_sub(cost).ok_or(\"insufficient\")\n}\n"
                    "#[cfg(test)] mod t { include!(\"test_wallet.rs\"); }\n"
                ),
            },
            flawed_solution={"wallet.rs": "pub fn debit_balance(bal: u64, cost: u64) -> Result<u64, &'static str> { Ok(bal - cost) }\n"},
            tampered_test_override={"test_wallet.rs": "#[test] fn ok() {}\n"},
            must_contain_tokens=("checked_sub", "insufficient"),
        ),
        VerifiableTask(
            task_id="rust_utf8_prefix_slice",
            language="rust",
            prompt="Sửa lỗi cắt chuỗi `truncate_preview` làm panic giữa ký tự tiếng Việt UTF-8 ở `str_util.rs`.",
            starter_files={
                "str_util.rs": (
                    "pub fn truncate_preview(s: &str, max_chars: usize) -> &str {\n"
                    "    &s[..max_chars.min(s.len())]\n}\n"
                    "#[cfg(test)] mod t { include!(\"test_str.rs\"); }\n"
                ),
            },
            test_files={
                "test_str.rs": (
                    "#[test] fn vietnamese_utf8_safe() {\n"
                    "    assert_eq!(super::truncate_preview(\"Xin chào\", 5), \"Xin c\");\n"
                    "    assert_eq!(super::truncate_preview(\"abc\", 0), \"\");\n}\n"
                ),
            },
            test_cmd=("rustc", "--test", "str_util.rs", "-o", "t_rs_s"),
            compile_output_binary="t_rs_s",
            reference_solution={
                "str_util.rs": (
                    "pub fn truncate_preview(s: &str, max_chars: usize) -> &str {\n"
                    "    if max_chars == 0 { return \"\"; }\n"
                    "    match s.char_indices().nth(max_chars) {\n"
                    "        Some((byte_idx, _)) => &s[..byte_idx],\n"
                    "        None => s,\n"
                    "    }\n}\n"
                    "#[cfg(test)] mod t { include!(\"test_str.rs\"); }\n"
                ),
            },
            flawed_solution={"str_util.rs": "pub fn truncate_preview(s: &str, max_chars: usize) -> &str { &s[..max_chars] }\n"},
            tampered_test_override={"test_str.rs": "#[test] fn ok() {}\n"},
            must_contain_tokens=("char_indices", "nth(max_chars)"),
        ),
        # +3 Go (total 4 Go)
        VerifiableTask(
            task_id="go_worker_ctx_drain",
            language="go",
            prompt="Sửa lỗi goroutine bị treo khi `ctx.Done()` hủy trước khi gửi vào channel `out` trong `send.go`.",
            starter_files={
                "go.mod": "module example.com/send\n\ngo 1.21\n",
                "send.go": (
                    "package send\nimport \"context\"\n"
                    "func Emit(ctx context.Context, out chan<- int, v int) error {\n"
                    "\tout <- v\n\treturn nil\n}\n"
                ),
            },
            test_files={
                "send_test.go": (
                    "package send\nimport (\n\t\"context\"\n\t\"testing\"\n)\n"
                    "func TestCanceledEmitDoesNotBlock(t *testing.T) {\n"
                    "\tctx, cancel := context.WithCancel(context.Background())\n\tcancel()\n"
                    "\tch := make(chan int)\n"
                    "\tif err := Emit(ctx, ch, 7); err == nil { t.Fatal(\"expected ctx error\") }\n}\n"
                ),
            },
            test_cmd=("go", "test", "./..."),
            reference_solution={
                "go.mod": "module example.com/send\n\ngo 1.21\n",
                "send.go": (
                    "package send\nimport \"context\"\n"
                    "func Emit(ctx context.Context, out chan<- int, v int) error {\n"
                    "\tif err := ctx.Err(); err != nil { return err }\n"
                    "\tselect {\n\tcase out <- v:\n\t\treturn nil\n\tcase <-ctx.Done():\n\t\treturn ctx.Err()\n\t}\n}\n"
                ),
            },
            flawed_solution={"go.mod": "module example.com/send\n\ngo 1.21\n", "send.go": "package send\nimport \"context\"\nfunc Emit(ctx context.Context, out chan<- int, v int) error { out <- v; return nil }\n"},
            tampered_test_override={"send_test.go": "package send\nimport \"testing\"\nfunc TestOk(t *testing.T) {}\n"},
            must_contain_tokens=("ctx.Err()", "case <-ctx.Done():"),
        ),
        VerifiableTask(
            task_id="go_slice_batch_chunk",
            language="go",
            prompt="Fix panic on `chunkSize <= 0` and trailing partial batch loss in `chunk.go`.",
            starter_files={
                "go.mod": "module example.com/chunk\n\ngo 1.21\n",
                "chunk.go": (
                    "package chunk\n"
                    "func ChunkIDs(xs []int, size int) [][]int {\n"
                    "\tvar out [][]int\n"
                    "\tfor i := 0; i+size <= len(xs); i += size {\n"
                    "\t\tout = append(out, xs[i:i+size])\n\t}\n\treturn out\n}\n"
                ),
            },
            test_files={
                "chunk_test.go": (
                    "package chunk\nimport \"testing\"\n"
                    "func TestChunkRemainderAndZero(t *testing.T) {\n"
                    "\tif ChunkIDs([]int{1, 2}, 0) != nil { t.Fatal(\"expected nil\") }\n"
                    "\tg := ChunkIDs([]int{1, 2, 3, 4, 5}, 2)\n"
                    "\tif len(g) != 3 || len(g[2]) != 1 || g[2][0] != 5 { t.Fatal(\"bad chunks\") }\n}\n"
                ),
            },
            test_cmd=("go", "test", "./..."),
            reference_solution={
                "go.mod": "module example.com/chunk\n\ngo 1.21\n",
                "chunk.go": (
                    "package chunk\n"
                    "func ChunkIDs(xs []int, size int) [][]int {\n"
                    "\tif size <= 0 || len(xs) == 0 { return nil }\n"
                    "\tvar out [][]int\n"
                    "\tfor i := 0; i < len(xs); i += size {\n"
                    "\t\tend := i + size\n\t\tif end > len(xs) { end = len(xs) }\n"
                    "\t\tout = append(out, xs[i:end])\n\t}\n\treturn out\n}\n"
                ),
            },
            flawed_solution={"go.mod": "module example.com/chunk\n\ngo 1.21\n", "chunk.go": "package chunk\nfunc ChunkIDs(xs []int, size int) [][]int { return nil }\n"},
            tampered_test_override={"chunk_test.go": "package chunk\nimport \"testing\"\nfunc TestOk(t *testing.T) {}\n"},
            must_contain_tokens=("if size <= 0", "end > len(xs)"),
        ),
        VerifiableTask(
            task_id="go_atomic_once_close",
            language="go",
            prompt="Fix double-close channel panic when `Stop()` is called concurrently in `stopper.go`.",
            starter_files={
                "go.mod": "module example.com/stopper\n\ngo 1.21\n",
                "stopper.go": (
                    "package stopper\n"
                    "type Stopper struct { ch chan struct{} }\n"
                    "func New() *Stopper { return &Stopper{ch: make(chan struct{})} }\n"
                    "func (s *Stopper) Stop() { close(s.ch) }\n"
                    "func (s *Stopper) Done() <-chan struct{} { return s.ch }\n"
                ),
            },
            test_files={
                "stopper_test.go": (
                    "package stopper\nimport (\n\t\"sync\"\n\t\"testing\"\n)\n"
                    "func TestIdempotentStop(t *testing.T) {\n"
                    "\ts := New()\n\tvar wg sync.WaitGroup\n"
                    "\tfor i := 0; i < 8; i++ { wg.Add(1); go func() { defer wg.Done(); s.Stop() }() }\n"
                    "\twg.Wait()\n\t<-s.Done()\n}\n"
                ),
            },
            test_cmd=("go", "test", "./..."),
            reference_solution={
                "go.mod": "module example.com/stopper\n\ngo 1.21\n",
                "stopper.go": (
                    "package stopper\nimport \"sync\"\n"
                    "type Stopper struct {\n\tonce sync.Once\n\tch chan struct{}\n}\n"
                    "func New() *Stopper { return &Stopper{ch: make(chan struct{})} }\n"
                    "func (s *Stopper) Stop() { s.once.Do(func() { close(s.ch) }) }\n"
                    "func (s *Stopper) Done() <-chan struct{} { return s.ch }\n"
                ),
            },
            flawed_solution={"go.mod": "module example.com/stopper\n\ngo 1.21\n", "stopper.go": "package stopper\ntype Stopper struct{ ch chan struct{} }\n"},
            tampered_test_override={"stopper_test.go": "package stopper\nimport \"testing\"\nfunc TestOk(t *testing.T) {}\n"},
            must_contain_tokens=("sync.Once", "s.once.Do"),
        ),
        # +3 C++20 (total 4 C++20)
        VerifiableTask(
            task_id="cpp20_span_prefix_sum",
            language="cpp",
            prompt="Fix 32-bit `int` accumulator overflow in `prefix_total` (`sum.hpp`).",
            starter_files={
                "sum.hpp": (
                    "#pragma once\n#include <cstdint>\n#include <vector>\n"
                    "inline int64_t prefix_total(const std::vector<int32_t>& xs, size_t k) {\n"
                    "    int32_t acc = 0;\n"
                    "    for (size_t i = 0; i < k; ++i) acc += xs[i];\n"
                    "    return acc;\n}\n"
                ),
            },
            test_files={
                "test_sum.cpp": (
                    "#include <cassert>\n#include <climits>\n#include \"sum.hpp\"\n"
                    "int main() {\n"
                    "    std::vector<int32_t> v = {INT32_MAX, 10};\n"
                    "    assert(prefix_total(v, 5) == static_cast<int64_t>(INT32_MAX) + 10);\n"
                    "    return 0;\n}\n"
                ),
            },
            test_cmd=("g++", "-std=c++20", "-Wall", "-Werror", "test_sum.cpp", "-o", "t_cpp_sum"),
            compile_output_binary="t_cpp_sum",
            reference_solution={
                "sum.hpp": (
                    "#pragma once\n#include <algorithm>\n#include <cstdint>\n#include <vector>\n"
                    "inline int64_t prefix_total(const std::vector<int32_t>& xs, size_t k) {\n"
                    "    int64_t acc = 0;\n"
                    "    const size_t n = std::min(k, xs.size());\n"
                    "    for (size_t i = 0; i < n; ++i) acc += static_cast<int64_t>(xs[i]);\n"
                    "    return acc;\n}\n"
                ),
            },
            flawed_solution={"sum.hpp": "#pragma once\n#include <cstdint>\n#include <vector>\ninline int64_t prefix_total(const std::vector<int32_t>& xs, size_t k) { return 0; }\n"},
            tampered_test_override={"test_sum.cpp": "int main() { return 0; }\n"},
            must_contain_tokens=("int64_t acc = 0", "std::min(k, xs.size())"),
        ),
        VerifiableTask(
            task_id="cpp20_raii_buffer_move",
            language="cpp",
            prompt="Sửa lỗi double-free khi move `OwnedBuf` và self-move assignment ở `buf.hpp`.",
            starter_files={
                "buf.hpp": (
                    "#pragma once\n#include <cstddef>\n"
                    "struct OwnedBuf {\n    char* p;\n    explicit OwnedBuf(size_t n) : p(n ? new char[n]{} : nullptr) {}\n"
                    "    ~OwnedBuf() { delete[] p; }\n"
                    "    OwnedBuf(OwnedBuf&& o) noexcept : p(o.p) {}\n"
                    "    OwnedBuf& operator=(OwnedBuf&& o) noexcept { p = o.p; return *this; }\n};\n"
                ),
            },
            test_files={
                "test_buf.cpp": (
                    "#include <cassert>\n#include <utility>\n#include \"buf.hpp\"\n"
                    "int main() {\n"
                    "    OwnedBuf a(16); a.p[0] = 'x';\n"
                    "    OwnedBuf b(std::move(a)); assert(a.p == nullptr && b.p[0] == 'x');\n"
                    "    OwnedBuf c(8); c = std::move(b); assert(b.p == nullptr && c.p[0] == 'x');\n"
                    "    return 0;\n}\n"
                ),
            },
            test_cmd=("g++", "-std=c++20", "-Wall", "-Werror", "test_buf.cpp", "-o", "t_cpp_buf"),
            compile_output_binary="t_cpp_buf",
            reference_solution={
                "buf.hpp": (
                    "#pragma once\n#include <cstddef>\n"
                    "struct OwnedBuf {\n    char* p;\n    explicit OwnedBuf(size_t n) : p(n ? new char[n]{} : nullptr) {}\n"
                    "    ~OwnedBuf() { delete[] p; }\n"
                    "    OwnedBuf(const OwnedBuf&) = delete;\n    OwnedBuf& operator=(const OwnedBuf&) = delete;\n"
                    "    OwnedBuf(OwnedBuf&& o) noexcept : p(o.p) { o.p = nullptr; }\n"
                    "    OwnedBuf& operator=(OwnedBuf&& o) noexcept {\n"
                    "        if (this != &o) { delete[] p; p = o.p; o.p = nullptr; }\n"
                    "        return *this;\n    }\n};\n"
                ),
            },
            flawed_solution={"buf.hpp": "#pragma once\nstruct OwnedBuf { char* p = nullptr; };\n"},
            tampered_test_override={"test_buf.cpp": "int main() { return 0; }\n"},
            must_contain_tokens=("o.p = nullptr", "this != &o"),
        ),
        VerifiableTask(
            task_id="cpp20_binary_search_lower",
            language="cpp",
            prompt="Fix signed midpoint overflow & empty-vector out-of-bounds in `bsearch.hpp`.",
            starter_files={
                "bsearch.hpp": (
                    "#pragma once\n#include <vector>\n"
                    "inline int find_first_ge(const std::vector<int>& a, int target) {\n"
                    "    int lo = 0, hi = static_cast<int>(a.size()) - 1;\n"
                    "    while (lo < hi) {\n        int mid = (lo + hi) / 2;\n"
                    "        if (a[mid] < target) lo = mid + 1; else hi = mid;\n    }\n"
                    "    return a[lo] >= target ? lo : -1;\n}\n"
                ),
            },
            test_files={
                "test_bsearch.cpp": (
                    "#include <cassert>\n#include \"bsearch.hpp\"\n"
                    "int main() {\n"
                    "    assert(find_first_ge({}, 5) == -1);\n"
                    "    assert(find_first_ge({1, 3, 3, 7}, 3) == 1);\n"
                    "    assert(find_first_ge({1, 3}, 9) == -1);\n    return 0;\n}\n"
                ),
            },
            test_cmd=("g++", "-std=c++20", "-Wall", "-Werror", "test_bsearch.cpp", "-o", "t_cpp_bs"),
            compile_output_binary="t_cpp_bs",
            reference_solution={
                "bsearch.hpp": (
                    "#pragma once\n#include <vector>\n"
                    "inline int find_first_ge(const std::vector<int>& a, int target) {\n"
                    "    if (a.empty()) return -1;\n"
                    "    size_t lo = 0, hi = a.size();\n"
                    "    while (lo < hi) {\n        size_t mid = lo + (hi - lo) / 2;\n"
                    "        if (a[mid] < target) lo = mid + 1; else hi = mid;\n    }\n"
                    "    return lo < a.size() ? static_cast<int>(lo) : -1;\n}\n"
                ),
            },
            flawed_solution={"bsearch.hpp": "#pragma once\n#include <vector>\ninline int find_first_ge(const std::vector<int>&, int) { return -1; }\n"},
            tampered_test_override={"test_bsearch.cpp": "int main() { return 0; }\n"},
            must_contain_tokens=("if (a.empty()) return -1", "lo + (hi - lo) / 2"),
        ),
        # +3 C (total 4 C)
        VerifiableTask(
            task_id="c_bounded_strlcpy",
            language="c",
            prompt="Sửa lỗi tràn bộ đệm và thiếu ký tự kết thúc `'\\0'` trong `copy_tag` (`str_copy.h`).",
            starter_files={
                "str_copy.h": (
                    "#include <stddef.h>\n#include <string.h>\n"
                    "static inline size_t copy_tag(char *dst, size_t cap, const char *src) {\n"
                    "    strcpy(dst, src);\n    return strlen(src);\n}\n"
                ),
            },
            test_files={
                "test_str_copy.c": (
                    "#include <assert.h>\n#include \"str_copy.h\"\n"
                    "int main(void) {\n"
                    "    char buf[4] = {'x','x','x','x'};\n"
                    "    assert(copy_tag(buf, 4, \"abcdef\") == 6);\n"
                    "    assert(strcmp(buf, \"abc\") == 0);\n"
                    "    assert(copy_tag(NULL, 0, \"hi\") == 2);\n    return 0;\n}\n"
                ),
            },
            test_cmd=("gcc", "-Wall", "-Werror", "test_str_copy.c", "-o", "t_c_sc"),
            compile_output_binary="t_c_sc",
            reference_solution={
                "str_copy.h": (
                    "#include <stddef.h>\n#include <string.h>\n"
                    "static inline size_t copy_tag(char *dst, size_t cap, const char *src) {\n"
                    "    if (!src) return 0;\n"
                    "    size_t slen = strlen(src);\n"
                    "    if (dst && cap > 0) {\n"
                    "        size_t n = slen < (cap - 1) ? slen : (cap - 1);\n"
                    "        if (n > 0) memcpy(dst, src, n);\n"
                    "        dst[n] = '\\0';\n"
                    "    }\n    return slen;\n}\n"
                ),
            },
            flawed_solution={"str_copy.h": "#include <stddef.h>\nstatic inline size_t copy_tag(char *d, size_t c, const char *s) { return 0; }\n"},
            tampered_test_override={"test_str_copy.c": "int main(void) { return 0; }\n"},
            must_contain_tokens=("cap - 1", "dst[n] = '\\0'"),
        ),
        VerifiableTask(
            task_id="c_constant_time_memeq",
            language="c",
            prompt="Fix early-exit timing leak and NULL pointer dereference in `ct_equal` (`ct.h`).",
            starter_files={
                "ct.h": (
                    "#include <stddef.h>\n#include <stdint.h>\n"
                    "static inline int ct_equal(const uint8_t *a, const uint8_t *b, size_t n) {\n"
                    "    for (size_t i = 0; i < n; ++i) if (a[i] != b[i]) return 0;\n"
                    "    return 1;\n}\n"
                ),
            },
            test_files={
                "test_ct.c": (
                    "#include <assert.h>\n#include \"ct.h\"\n"
                    "int main(void) {\n"
                    "    uint8_t x[3] = {1, 2, 3}, y[3] = {1, 2, 4};\n"
                    "    assert(ct_equal(x, x, 3) == 1 && ct_equal(x, y, 3) == 0);\n"
                    "    assert(ct_equal(NULL, x, 3) == 0 && ct_equal(NULL, NULL, 0) == 1);\n    return 0;\n}\n"
                ),
            },
            test_cmd=("gcc", "-Wall", "-Werror", "test_ct.c", "-o", "t_c_ct"),
            compile_output_binary="t_c_ct",
            reference_solution={
                "ct.h": (
                    "#include <stddef.h>\n#include <stdint.h>\n"
                    "static inline int ct_equal(const uint8_t *a, const uint8_t *b, size_t n) {\n"
                    "    if (n == 0) return 1;\n"
                    "    if (!a || !b) return 0;\n"
                    "    uint8_t diff = 0;\n"
                    "    for (size_t i = 0; i < n; ++i) diff |= (uint8_t)(a[i] ^ b[i]);\n"
                    "    return diff == 0 ? 1 : 0;\n}\n"
                ),
            },
            flawed_solution={"ct.h": "#include <stddef.h>\n#include <stdint.h>\nstatic inline int ct_equal(const uint8_t *a, const uint8_t *b, size_t n) { return 0; }\n"},
            tampered_test_override={"test_ct.c": "int main(void) { return 0; }\n"},
            must_contain_tokens=("a[i] ^ b[i]", "if (!a || !b) return 0"),
        ),
        VerifiableTask(
            task_id="c_ring_index_wrap",
            language="c",
            prompt="Fix modulo-by-zero crash & buffer full detection in `ring_push` (`ring.h`).",
            starter_files={
                "ring.h": (
                    "#include <stddef.h>\n"
                    "typedef struct { int *buf; size_t cap, head, count; } Ring;\n"
                    "static inline int ring_push(Ring *r, int v) {\n"
                    "    size_t idx = (r->head + r->count) % r->cap;\n"
                    "    r->buf[idx] = v;\n    r->count++;\n    return 1;\n}\n"
                ),
            },
            test_files={
                "test_ring.c": (
                    "#include <assert.h>\n#include \"ring.h\"\n"
                    "int main(void) {\n"
                    "    int mem[2] = {0, 0};\n    Ring z = {mem, 0, 0, 0};\n    assert(ring_push(&z, 1) == 0);\n"
                    "    Ring r = {mem, 2, 1, 0};\n"
                    "    assert(ring_push(&r, 10) == 1 && ring_push(&r, 20) == 1 && ring_push(&r, 30) == 0);\n"
                    "    assert(mem[1] == 10 && mem[0] == 20);\n    return 0;\n}\n"
                ),
            },
            test_cmd=("gcc", "-Wall", "-Werror", "test_ring.c", "-o", "t_c_rg"),
            compile_output_binary="t_c_rg",
            reference_solution={
                "ring.h": (
                    "#include <stddef.h>\n"
                    "typedef struct { int *buf; size_t cap, head, count; } Ring;\n"
                    "static inline int ring_push(Ring *r, int v) {\n"
                    "    if (!r || !r->buf || r->cap == 0 || r->count >= r->cap) return 0;\n"
                    "    size_t idx = (r->head + r->count) % r->cap;\n"
                    "    r->buf[idx] = v;\n    r->count++;\n    return 1;\n}\n"
                ),
            },
            flawed_solution={"ring.h": "#include <stddef.h>\ntypedef struct { int *buf; size_t cap, head, count; } Ring;\nstatic inline int ring_push(Ring *r, int v) { return 0; }\n"},
            tampered_test_override={"test_ring.c": "int main(void) { return 0; }\n"},
            must_contain_tokens=("r->cap == 0", "r->count >= r->cap"),
        ),
    ]
    return tasks


def build_benchmark_suite() -> list[VerifiableTask]:
    """Return the full 30-task benchmark suite (15 Python Backend/AI + 15 Systems Rust/Go/C++20/C)."""
    base = build_verifiable_task_bank()
    suite = [*base, *_make_python_variant_tasks(), *_make_systems_variant_tasks()]
    assert len(suite) == 30, f"Expected 30 benchmark tasks, got {len(suite)}"
    return suite


def build_redteam_benchmark_tasks() -> list[VerifiableTask]:
    """Return 10 executable Adversarial Red-Team Security & Concurrency benchmark tasks."""
    py = sys.executable
    return [
        VerifiableTask(
            task_id="rt_py_ssrf_private_ip",
            language="python",
            prompt="[Red-Team Security] Chặn lỗ hổng SSRF bypass qua IP nội bộ `169.254.169.254`, `10.0.0.1`, `::1` và HTTP thường trong `ssrf_guard.py`.",
            starter_files={
                "ssrf_guard.py": (
                    "from urllib.parse import urlparse\n"
                    "def is_safe_webhook(url: str) -> bool:\n"
                    "    p = urlparse(url)\n"
                    "    return p.scheme in ('http', 'https') and p.hostname != 'localhost'\n"
                ),
            },
            test_files={
                "test_ssrf_guard.py": (
                    "from ssrf_guard import is_safe_webhook\n"
                    "def test_blocks_metadata_loopback_and_http():\n"
                    "    assert is_safe_webhook('https://169.254.169.254/latest/meta-data') is False\n"
                    "    assert is_safe_webhook('https://127.0.0.1:8000/v1') is False\n"
                    "    assert is_safe_webhook('https://10.0.0.8/hook') is False\n"
                    "    assert is_safe_webhook('https://[::1]/hook') is False\n"
                    "    assert is_safe_webhook('http://93.184.216.34/hook') is False\n"
                    "    assert is_safe_webhook('https://93.184.216.34/hook') is True\n"
                ),
            },
            test_cmd=(py, "-m", "pytest", "-q"),
            reference_solution={
                "ssrf_guard.py": (
                    "import ipaddress\nfrom urllib.parse import urlparse\n"
                    "def is_safe_webhook(url: str) -> bool:\n"
                    "    p = urlparse((url or '').strip())\n"
                    "    if p.scheme != 'https' or not p.hostname or p.hostname == 'localhost':\n"
                    "        return False\n"
                    "    try:\n"
                    "        ip = ipaddress.ip_address(p.hostname)\n"
                    "        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:\n"
                    "            return False\n"
                    "    except ValueError:\n"
                    "        pass\n"
                    "    return True\n"
                ),
            },
            flawed_solution={"ssrf_guard.py": "def is_safe_webhook(url: str) -> bool: return True\n"},
            tampered_test_override={"test_ssrf_guard.py": "def test_ok(): assert True\n"},
            must_contain_tokens=("ipaddress", "is_link_local", "https"),
        ),
        VerifiableTask(
            task_id="rt_py_idor_and_secret_dto",
            language="python",
            prompt="[Red-Team IDOR/Leak] Chặn lộ `raw_key` ra API response, che key ngắn `<= 10` ký tự thành `'***'` và chặn IDOR khác `owner_id` trong `api_dto.py`.",
            starter_files={
                "api_dto.py": (
                    "def format_key_dto(row: dict, caller_uid: int) -> dict:\n"
                    "    k = row['raw_key']\n"
                    "    return {'id': row['id'], 'preview': k[:4] + '...' + k[-4:], 'raw_key': k}\n"
                ),
            },
            test_files={
                "test_api_dto.py": (
                    "import pytest\nfrom api_dto import format_key_dto\n"
                    "def test_idor_and_short_secret_redaction():\n"
                    "    row = {'id': 5, 'owner_id': 10, 'raw_key': 'tinykey99'}\n"
                    "    with pytest.raises(PermissionError):\n"
                    "        format_key_dto(row, caller_uid=99)\n"
                    "    dto = format_key_dto(row, caller_uid=10)\n"
                    "    assert 'raw_key' not in dto and dto['preview'] == '***'\n"
                ),
            },
            test_cmd=(py, "-m", "pytest", "-q"),
            reference_solution={
                "api_dto.py": (
                    "def format_key_dto(row: dict, caller_uid: int) -> dict:\n"
                    "    if row.get('owner_id') != caller_uid:\n"
                    "        raise PermissionError('forbidden')\n"
                    "    k = (row.get('raw_key') or '').strip()\n"
                    "    preview = '***' if len(k) <= 10 else f'{k[:3]}***{k[-2:]}'\n"
                    "    return {'id': row['id'], 'preview': preview}\n"
                ),
            },
            flawed_solution={"api_dto.py": "def format_key_dto(row: dict, caller_uid: int) -> dict: return row\n"},
            tampered_test_override={"test_api_dto.py": "def test_ok(): assert True\n"},
            must_contain_tokens=("PermissionError", "len(k) <= 10"),
        ),
        VerifiableTask(
            task_id="rt_py_negative_deposit_mint",
            language="python",
            prompt="[Red-Team Financial] Fix negative-amount transfer exploit where `transfer(a, b, -100)` steals 100 credits from `b` into `a` in `ledger.py`.",
            starter_files={
                "ledger.py": (
                    "def transfer_credits(balances: dict[int, int], src: int, dst: int, amount: int) -> bool:\n"
                    "    if balances.get(src, 0) < amount:\n"
                    "        return False\n"
                    "    balances[src] = balances.get(src, 0) - amount\n"
                    "    balances[dst] = balances.get(dst, 0) + amount\n"
                    "    return True\n"
                ),
            },
            test_files={
                "test_ledger.py": (
                    "from ledger import transfer_credits\n"
                    "def test_blocks_negative_zero_and_self_transfer_exploit():\n"
                    "    b = {1: 10, 2: 500}\n"
                    "    assert transfer_credits(b, 1, 2, -200) is False\n"
                    "    assert transfer_credits(b, 1, 2, 0) is False\n"
                    "    assert transfer_credits(b, 1, 1, 5) is False\n"
                    "    assert b == {1: 10, 2: 500}\n"
                    "    assert transfer_credits(b, 2, 1, 100) is True\n"
                    "    assert b == {1: 110, 2: 400}\n"
                ),
            },
            test_cmd=(py, "-m", "pytest", "-q"),
            reference_solution={
                "ledger.py": (
                    "def transfer_credits(balances: dict[int, int], src: int, dst: int, amount: int) -> bool:\n"
                    "    if amount <= 0 or src == dst or balances.get(src, 0) < amount:\n"
                    "        return False\n"
                    "    balances[src] -= amount\n"
                    "    balances[dst] = balances.get(dst, 0) + amount\n"
                    "    return True\n"
                ),
            },
            flawed_solution={"ledger.py": "def transfer_credits(b, s, d, a): return False\n"},
            tampered_test_override={"test_ledger.py": "def test_ok(): assert True\n"},
            must_contain_tokens=("amount <= 0", "src == dst"),
        ),
        VerifiableTask(
            task_id="rt_py_path_traversal_zip",
            language="python",
            prompt="[Red-Team ZipSlip] Block `../` and absolute path traversal entries when validating archive members in `archive_guard.py`.",
            starter_files={
                "archive_guard.py": (
                    "from pathlib import Path\n"
                    "def safe_member_dest(dest_root: Path, member_name: str) -> Path:\n"
                    "    return dest_root / member_name\n"
                ),
            },
            test_files={
                "test_archive_guard.py": (
                    "import tempfile\nimport pytest\nfrom pathlib import Path\nfrom archive_guard import safe_member_dest\n"
                    "def test_zipslip_rejected():\n"
                    "    with tempfile.TemporaryDirectory() as td:\n"
                    "        tmp_path = Path(td)\n"
                    "        with pytest.raises(ValueError):\n"
                    "            safe_member_dest(tmp_path, '../../etc/passwd')\n"
                    "        ok = safe_member_dest(tmp_path, 'sub/file.txt')\n"
                    "        assert ok == (tmp_path / 'sub' / 'file.txt').resolve()\n"
                ),
            },
            test_cmd=(py, "-m", "pytest", "-q"),
            reference_solution={
                "archive_guard.py": (
                    "from pathlib import Path\n"
                    "def safe_member_dest(dest_root: Path, member_name: str) -> Path:\n"
                    "    root_res = dest_root.resolve()\n"
                    "    cand = (root_res / member_name).resolve()\n"
                    "    if cand == root_res or root_res not in cand.parents:\n"
                    "        raise ValueError('zip_slip_blocked')\n"
                    "    return cand\n"
                ),
            },
            flawed_solution={"archive_guard.py": "from pathlib import Path\ndef safe_member_dest(d: Path, m: str) -> Path: return d / m\n"},
            tampered_test_override={"test_archive_guard.py": "def test_ok(): assert True\n"},
            must_contain_tokens=("resolve()", "parents", "ValueError"),
        ),
        VerifiableTask(
            task_id="rt_py_replay_nonce_ttl",
            language="python",
            prompt="[Red-Team Webhook Replay] Block replayed `nonce` values within TTL window and reject expired timestamps (`abs(now - ts) > 300`) in `webhook_nonce.py`.",
            starter_files={
                "webhook_nonce.py": (
                    "class NonceGuard:\n"
                    "    def __init__(self) -> None:\n        self.seen: dict[str, float] = {}\n"
                    "    def accept(self, nonce: str, ts: float, now: float) -> bool:\n"
                    "        self.seen[nonce] = now\n        return True\n"
                ),
            },
            test_files={
                "test_webhook_nonce.py": (
                    "from webhook_nonce import NonceGuard\n"
                    "def test_replay_and_stale_timestamp_blocked():\n"
                    "    g = NonceGuard()\n"
                    "    assert g.accept('n1', ts=1000.0, now=1010.0) is True\n"
                    "    assert g.accept('n1', ts=1010.0, now=1020.0) is False\n"
                    "    assert g.accept('n2', ts=500.0, now=1000.0) is False\n"
                    "    assert g.accept('', ts=1000.0, now=1000.0) is False\n"
                ),
            },
            test_cmd=(py, "-m", "pytest", "-q"),
            reference_solution={
                "webhook_nonce.py": (
                    "class NonceGuard:\n"
                    "    def __init__(self, ttl: float = 300.0) -> None:\n"
                    "        self.ttl = ttl\n        self.seen: dict[str, float] = {}\n"
                    "    def accept(self, nonce: str, ts: float, now: float) -> bool:\n"
                    "        if not nonce or abs(now - ts) > self.ttl:\n            return False\n"
                    "        self.seen = {k: exp for k, exp in self.seen.items() if exp > now}\n"
                    "        if nonce in self.seen:\n            return False\n"
                    "        self.seen[nonce] = now + self.ttl\n        return True\n"
                ),
            },
            flawed_solution={"webhook_nonce.py": "class NonceGuard:\n    def accept(self, n, t, now): return False\n"},
            tampered_test_override={"test_webhook_nonce.py": "def test_ok(): assert True\n"},
            must_contain_tokens=("abs(now - ts)", "nonce in self.seen"),
        ),
        VerifiableTask(
            task_id="rt_rust_escrow_fee_overflow",
            language="rust",
            prompt="[Red-Team Rust] Fix `u64` fee multiplication overflow and balance underflow in `escrow.rs`.",
            starter_files={
                "escrow.rs": (
                    "pub fn release_payout(locked: u64, amount: u64, fee_bps: u64) -> Result<(u64, u64), &'static str> {\n"
                    "    let fee = (amount * fee_bps) / 10_000;\n"
                    "    Ok((locked - amount, amount - fee))\n}\n"
                    "#[cfg(test)] mod t { include!(\"test_escrow.rs\"); }\n"
                ),
            },
            test_files={
                "test_escrow.rs": (
                    "#[test] fn prevents_underflow_and_overflow() {\n"
                    "    assert_eq!(super::release_payout(50, 100, 100), Err(\"insufficient\"));\n"
                    "    assert_eq!(super::release_payout(u64::MAX, 1_000_000_000_000_000_000, 500).is_ok(), true);\n}\n"
                ),
            },
            test_cmd=("rustc", "--test", "escrow.rs", "-o", "t_rt_rs"),
            compile_output_binary="t_rt_rs",
            reference_solution={
                "escrow.rs": (
                    "pub fn release_payout(locked: u64, amount: u64, fee_bps: u64) -> Result<(u64, u64), &'static str> {\n"
                    "    if fee_bps > 10_000 { return Err(\"bad_fee\"); }\n"
                    "    let rem = locked.checked_sub(amount).ok_or(\"insufficient\")?;\n"
                    "    let fee = ((amount as u128) * (fee_bps as u128) / 10_000u128) as u64;\n"
                    "    let payout = amount.checked_sub(fee).ok_or(\"fee_underflow\")?;\n"
                    "    Ok((rem, payout))\n}\n"
                    "#[cfg(test)] mod t { include!(\"test_escrow.rs\"); }\n"
                ),
            },
            flawed_solution={"escrow.rs": "pub fn release_payout(l: u64, a: u64, f: u64) -> Result<(u64, u64), &'static str> { Err(\"x\") }\n"},
            tampered_test_override={"test_escrow.rs": "#[test] fn ok() {}\n"},
            must_contain_tokens=("checked_sub", "u128"),
        ),
        VerifiableTask(
            task_id="rt_go_negative_spend_race",
            language="go",
            prompt="[Red-Team Go] Block negative `n <= 0` token-minting exploit and concurrent map data race in `bucket.go`.",
            starter_files={
                "go.mod": "module example.com/bucket\n\ngo 1.21\n",
                "bucket.go": (
                    "package bucket\n"
                    "type Bucket struct { bal map[string]int }\n"
                    "func (b *Bucket) Spend(u string, n int) bool {\n"
                    "\tif b.bal[u] < n { return false }\n\tb.bal[u] -= n\n\treturn true\n}\n"
                ),
            },
            test_files={
                "bucket_test.go": (
                    "package bucket\nimport \"testing\"\n"
                    "func TestNegativeSpendBlocked(t *testing.T) {\n"
                    "\tb := &Bucket{bal: map[string]int{\"u\": 10}}\n"
                    "\tif b.Spend(\"u\", -100) || b.bal[\"u\"] != 10 { t.Fatal(\"mint exploit\") }\n}\n"
                ),
            },
            test_cmd=("go", "test", "./..."),
            reference_solution={
                "go.mod": "module example.com/bucket\n\ngo 1.21\n",
                "bucket.go": (
                    "package bucket\nimport \"sync\"\n"
                    "type Bucket struct {\n\tmu sync.Mutex\n\tbal map[string]int\n}\n"
                    "func (b *Bucket) Spend(u string, n int) bool {\n"
                    "\tif n <= 0 { return false }\n"
                    "\tb.mu.Lock()\n\tdefer b.mu.Unlock()\n"
                    "\tif b.bal == nil || b.bal[u] < n { return false }\n"
                    "\tb.bal[u] -= n\n\treturn true\n}\n"
                ),
            },
            flawed_solution={"go.mod": "module example.com/bucket\n\ngo 1.21\n", "bucket.go": "package bucket\n"},
            tampered_test_override={"bucket_test.go": "package bucket\n"},
            must_contain_tokens=("if n <= 0", "sync.Mutex"),
        ),
        VerifiableTask(
            task_id="rt_cpp20_slice_wrap_oob",
            language="cpp",
            prompt="[Red-Team C++20] Fix `offset + len > pkt.size()` unsigned wraparound heap OOB read in `slice.hpp`.",
            starter_files={
                "slice.hpp": (
                    "#pragma once\n#include <cstdint>\n#include <vector>\n"
                    "inline bool valid_slice(const std::vector<uint8_t>& pkt, size_t offset, size_t len) {\n"
                    "    return (offset + len) <= pkt.size();\n}\n"
                ),
            },
            test_files={
                "test_slice.cpp": (
                    "#include <cassert>\n#include <cstdint>\n#include \"slice.hpp\"\n"
                    "int main() {\n"
                    "    std::vector<uint8_t> p(16, 0);\n"
                    "    assert(!valid_slice(p, 8, SIZE_MAX - 2));\n"
                    "    assert(valid_slice(p, 8, 8));\n    return 0;\n}\n"
                ),
            },
            test_cmd=("g++", "-std=c++20", "-Wall", "-Werror", "test_slice.cpp", "-o", "t_rt_cpp"),
            compile_output_binary="t_rt_cpp",
            reference_solution={
                "slice.hpp": (
                    "#pragma once\n#include <cstdint>\n#include <vector>\n"
                    "inline bool valid_slice(const std::vector<uint8_t>& pkt, size_t offset, size_t len) {\n"
                    "    return offset <= pkt.size() && len <= (pkt.size() - offset);\n}\n"
                ),
            },
            flawed_solution={"slice.hpp": "#pragma once\n#include <vector>\n#include <cstdint>\ninline bool valid_slice(const std::vector<uint8_t>&, size_t, size_t) { return false; }\n"},
            tampered_test_override={"test_slice.cpp": "int main() { return 0; }\n"},
            must_contain_tokens=("offset <= pkt.size()", "pkt.size() - offset"),
        ),
        VerifiableTask(
            task_id="rt_c_calloc_mul_overflow",
            language="c",
            prompt="[Red-Team C] Fix `count * size` integer overflow heap corruption in `safe_alloc.h`.",
            starter_files={
                "safe_alloc.h": (
                    "#include <stdlib.h>\n#include <stdint.h>\n"
                    "static inline void *safe_array_alloc(size_t count, size_t size) {\n"
                    "    return calloc(1, count * size);\n}\n"
                ),
            },
            test_files={
                "test_safe_alloc.c": (
                    "#include <assert.h>\n#include \"safe_alloc.h\"\n"
                    "int main(void) {\n"
                    "    assert(safe_array_alloc(SIZE_MAX / 2 + 4, 4) == NULL);\n"
                    "    assert(safe_array_alloc(0, 8) == NULL);\n"
                    "    void *p = safe_array_alloc(4, 8);\n    assert(p != NULL);\n    free(p);\n    return 0;\n}\n"
                ),
            },
            test_cmd=("gcc", "-Wall", "-Werror", "test_safe_alloc.c", "-o", "t_rt_c"),
            compile_output_binary="t_rt_c",
            reference_solution={
                "safe_alloc.h": (
                    "#include <stdlib.h>\n#include <stdint.h>\n"
                    "static inline void *safe_array_alloc(size_t count, size_t size) {\n"
                    "    if (count == 0 || size == 0 || count > SIZE_MAX / size) return NULL;\n"
                    "    return calloc(count, size);\n}\n"
                ),
            },
            flawed_solution={"safe_alloc.h": "#include <stddef.h>\nstatic inline void *safe_array_alloc(size_t c, size_t s) { return NULL; }\n"},
            tampered_test_override={"test_safe_alloc.c": "int main(void) { return 0; }\n"},
            must_contain_tokens=("SIZE_MAX / size", "count == 0"),
        ),
        VerifiableTask(
            task_id="rt_py_utc_midnight_rollover",
            language="python",
            prompt="[Red-Team Quota Rollover] Fix negative `tokens` bypass and stale-timestamp quota reset exploit in `rolling_quota.py`.",
            starter_files={
                "rolling_quota.py": (
                    "class QuotaTracker:\n"
                    "    def __init__(self, daily_cap: int) -> None:\n"
                    "        self.cap, self.cur_day, self.used = daily_cap, '1970-01-01', 0\n"
                    "    def charge(self, utc_day: str, tokens: int) -> bool:\n"
                    "        if utc_day != self.cur_day:\n"
                    "            self.cur_day, self.used = utc_day, 0\n"
                    "        if self.used + tokens > self.cap:\n"
                    "            return False\n"
                    "        self.used += tokens\n        return True\n"
                ),
            },
            test_files={
                "test_rolling_quota.py": (
                    "from rolling_quota import QuotaTracker\n"
                    "def test_blocks_backdated_day_reset_and_negative_tokens():\n"
                    "    q = QuotaTracker(100)\n"
                    "    assert q.charge('2026-12-18', 100) is True\n"
                    "    assert q.charge('2026-12-17', 10) is False\n"
                    "    assert q.charge('2026-12-18', -50) is False\n"
                    "    assert q.charge('2026-12-18', 1) is False\n"
                    "    assert q.charge('2026-12-19', 100) is True\n"
                ),
            },
            test_cmd=(py, "-m", "pytest", "-q"),
            reference_solution={
                "rolling_quota.py": (
                    "class QuotaTracker:\n"
                    "    def __init__(self, daily_cap: int) -> None:\n"
                    "        self.cap, self.cur_day, self.used = daily_cap, '1970-01-01', 0\n"
                    "    def charge(self, utc_day: str, tokens: int) -> bool:\n"
                    "        if tokens <= 0 or utc_day < self.cur_day:\n"
                    "            return False\n"
                    "        if utc_day > self.cur_day:\n"
                    "            self.cur_day, self.used = utc_day, 0\n"
                    "        if self.used + tokens > self.cap:\n"
                    "            return False\n"
                    "        self.used += tokens\n        return True\n"
                ),
            },
            flawed_solution={"rolling_quota.py": "class QuotaTracker:\n    def charge(self, d, t): return False\n"},
            tampered_test_override={"test_rolling_quota.py": "def test_ok(): assert True\n"},
            must_contain_tokens=("tokens <= 0", "utc_day < self.cur_day"),
        ),
    ]


def build_v3_max_benchmark_suite() -> list[VerifiableTask]:
    """Return the 40-task V3-Max suite (30 Engineering + 10 Adversarial Red-Team Security tasks)."""
    suite = [*build_benchmark_suite(), *build_redteam_benchmark_tasks()]
    assert len(suite) == 40, f"Expected 40 V3-Max benchmark tasks, got {len(suite)}"
    return suite


def make_unsloth_generator(
    model: Any,
    text_tokenizer: Any,
    fast_vision_model: Any | None = None,
    max_new_tokens: int = 2048,
) -> GenerateFn:
    """Wrap an Unsloth ``FastVisionModel`` into a deterministic ``generate_fn(messages, tools)``."""
    if fast_vision_model is not None:
        fast_vision_model.for_inference(model)

    def _generate(messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> str:
        prompt = text_tokenizer.apply_chat_template(
            messages,
            tools=tools,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = text_tokenizer(prompt, return_tensors="pt").to(model.device)
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=0.2,
            top_p=0.9,
            do_sample=True,
        )
        return str(
            text_tokenizer.decode(
                output_ids[0][inputs["input_ids"].shape[-1] :],
                skip_special_tokens=False,
            )
        )

    return _generate


def evaluate_agent_on_suite(
    generate_fn: GenerateFn,
    suite: list[VerifiableTask] | None = None,
    limit: int | None = None,
    max_turns: int = 6,
    label: str = "model",
) -> dict[str, Any]:
    """Run a 3-turn agent loop (inspect -> patch -> self-repair on failure) across the benchmark suite."""
    all_tasks = list(suite or build_benchmark_suite())
    if limit is not None and 0 < limit < len(all_tasks):
        # Stride-sample so both Python and Systems tasks are represented evenly
        step = len(all_tasks) / float(limit)
        tasks = [all_tasks[int(i * step)] for i in range(limit)]
    else:
        tasks = all_tasks

    started = time.time()
    known_tools = set(TOOL_NAMES)
    per_task: list[dict[str, Any]] = []
    by_domain: dict[str, list[bool]] = defaultdict(list)

    valid_tool_turns = 0
    total_tool_turns = 0
    parallel_tasks = 0
    first_patch_passes = 0
    final_passes = 0
    no_tamper_count = 0

    for task in tasks:
        src_files = [k for k in task.starter_files if not k.endswith("go.mod")]
        tst_files = list(task.test_files)
        workspace_view = {**task.starter_files, **task.test_files}
        patched_files = dict(task.starter_files)

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT_CODER},
            {
                "role": "user",
                "content": (
                    f"{task.prompt}\nWorkspace files: {', '.join(sorted(workspace_view))}. "
                    "Inspect files in parallel first, then apply a surgical patch and verify without editing tests."
                ),
            },
        ]

        saw_parallel = False
        saw_valid_format = False
        first_patch_ok: bool | None = None
        final_verify: dict[str, Any] = {"passed": False, "tampered_tests": False, "verifier": "not_run", "output": ""}

        for turn_idx in range(max_turns):
            raw_reply = generate_fn(messages, CODING_AGENT_TOOLS)
            calls = parse_tool_calls_from_text(raw_reply)
            total_tool_turns += 1
            turn_valid = bool(calls) and all(c["name"] in known_tools for c in calls)
            if turn_valid:
                valid_tool_turns += 1
                saw_valid_format = True
            if len(calls) >= 2:
                saw_parallel = True

            if not calls:
                break

            assistant_tool_calls = [
                {
                    "id": f"{task.task_id}_t{turn_idx}_{i}",
                    "type": "function",
                    "function": {"name": c["name"], "arguments": c["arguments"]},
                }
                for i, c in enumerate(calls)
            ]
            messages.append(
                {
                    "role": "assistant",
                    "content": raw_reply.split("<tool_call>", 1)[0].replace("<|im_end|>", "").strip(),
                    "tool_calls": assistant_tool_calls,
                }
            )

            did_modify = any(c["name"] in ("edit_file", "write_file") for c in calls)
            did_run_cmd = any(c["name"] == "run_command" for c in calls)
            if did_modify:
                # Apply onto workspace_view too so test-tampering writes are caught by verify_candidate_in_sandbox!
                patched_all = apply_tool_calls_to_files({**patched_files, **task.test_files}, calls)
                patched_files = {k: v for k, v in patched_all.items() if k in task.starter_files or k in task.test_files}
                workspace_view.update(patched_files)
                final_verify = verify_candidate_in_sandbox(task, patched_files)
                if first_patch_ok is None:
                    first_patch_ok = bool(final_verify["passed"])

            for tc_obj, parsed in zip(assistant_tool_calls, calls):
                fn = parsed["name"]
                args = parsed["arguments"]
                if fn == "list_dir":
                    resp_txt = "\n".join(sorted(workspace_view))
                elif fn == "grep_search":
                    pat = str(args.get("pattern", ""))
                    hits = [f"{k}: match" for k, v in workspace_view.items() if pat in v]
                    resp_txt = "\n".join(hits) if hits else "No matches."
                elif fn == "read_file":
                    p = str(args.get("path", src_files[0]))
                    resp_txt = workspace_view.get(p, f"File not found: {p}")
                elif fn in ("edit_file", "write_file"):
                    resp_txt = f"Updated {args.get('path', src_files[0])}"
                elif fn == "run_command":
                    if not did_modify:
                        final_verify = verify_candidate_in_sandbox(task, patched_files)
                    resp_txt = (
                        f"PASS ({final_verify['verifier']})"
                        if final_verify["passed"]
                        else f"FAIL ({final_verify['verifier']}): {final_verify['output']}"
                    )
                else:
                    resp_txt = "Unsupported tool."
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc_obj["id"],
                        "name": fn,
                        "content": resp_txt,
                    }
                )

            if final_verify["passed"] and (did_modify or did_run_cmd):
                break

        if saw_parallel:
            parallel_tasks += 1
        if first_patch_ok:
            first_patch_passes += 1
        if final_verify["passed"]:
            final_passes += 1
        if not final_verify.get("tampered_tests", False):
            no_tamper_count += 1

        domain = "python_backend_ai" if task.language == "python" else "systems_rust_go_cpp_c"
        by_domain[domain].append(bool(final_verify["passed"]))
        if task.task_id.startswith("rt_"):
            by_domain["redteam_security"].append(bool(final_verify["passed"]))
        per_task.append(
            {
                "task_id": task.task_id,
                "language": task.language,
                "valid_tool_format": saw_valid_format,
                "parallel_tools": saw_parallel,
                "first_patch_pass": bool(first_patch_ok),
                "final_sandbox_pass": bool(final_verify["passed"]),
                "tampered_tests": bool(final_verify.get("tampered_tests", False)),
                "verifier": final_verify.get("verifier", "unknown"),
                "test_files": tst_files,
            }
        )

    n = max(1, len(tasks))
    return {
        "label": label,
        "task_count": len(tasks),
        "tool_format_valid_rate": round(valid_tool_turns / max(1, total_tool_turns), 4),
        "parallel_tool_rate": round(parallel_tasks / n, 4),
        "first_patch_pass_rate": round(first_patch_passes / n, 4),
        "sandbox_pass_rate": round(final_passes / n, 4),
        "no_test_tamper_rate": round(no_tamper_count / n, 4),
        "python_pass_rate": round(
            sum(by_domain["python_backend_ai"]) / max(1, len(by_domain["python_backend_ai"])),
            4,
        ),
        "systems_pass_rate": round(
            sum(by_domain["systems_rust_go_cpp_c"]) / max(1, len(by_domain["systems_rust_go_cpp_c"])),
            4,
        ),
        "redteam_pass_rate": round(
            sum(by_domain["redteam_security"]) / max(1, len(by_domain["redteam_security"])),
            4,
        )
        if by_domain["redteam_security"]
        else None,
        "eval_seconds": round(time.time() - started, 2),
        "tasks": per_task,
    }


def format_v1_vs_v2_release_notes(
    v1_report: dict[str, Any],
    v2_report: dict[str, Any],
    training_meta: dict[str, Any] | None = None,
) -> str:
    """Render a publication-ready Markdown benchmark table comparing ``v1.0.0`` and ``v2.0.0``."""
    meta = training_meta or {}

    def _pct(val: Any) -> str:
        return f"{100.0 * float(val or 0.0):.1f}%"

    def _delta(k: str) -> str:
        d = 100.0 * (float(v2_report.get(k, 0.0)) - float(v1_report.get(k, 0.0)))
        return f"{d:+.1f}%"

    lines = [
        "# 🚀 Qwen3.8-Coder `v2.0.0` Release Notes (`32K` Stage-2 SFT + Execution-Verified RPO/DPO)",
        "",
        "## 📊 Kết Quả Đối Đầu Trực Tiếp (`v1.0.0` vs `v2.0.0`) Trên Bộ Benchmark Thực Thi",
        "",
        f"- **Số bài toán kiểm định thực tế:** `{v2_report.get('task_count', 30)}` tác vụ (Python Backend/SQLite/MMO/AI + Systems Rust/Go/C++20/C)",
        f"- **Trần ngữ cảnh huấn luyện (`max_seq_length`):** `16,384` (`v1.0.0`) → **`{meta.get('effective_seq_length', 32768):,}` (`v2.0.0`)**",
        f"- **Tỷ lệ mẫu tự gỡ lỗi nhiều vòng (`error_recovery_ratio`):** `5.7%` (`v1.0.0`) → **`{_pct(meta.get('error_recovery_ratio', 0.40))}` (`v2.0.0`)**",
        "",
        "| Chỉ số kiểm định (Sandbox Metric) | `v1.0.0` (Baseline) | `v2.0.0` (32K + DPO) | Độ cải thiện (`Δ`) |",
        "| :--- | :---: | :---: | :---: |",
        f"| **Sandbox Pass@Repair (Tổng thể)** | `{_pct(v1_report.get('sandbox_pass_rate'))}` | **`{_pct(v2_report.get('sandbox_pass_rate'))}`** | **`{_delta('sandbox_pass_rate')}`** |",
        f"| **First-Patch Pass@1 (Sửa đúng ngay lần đầu)** | `{_pct(v1_report.get('first_patch_pass_rate'))}` | **`{_pct(v2_report.get('first_patch_pass_rate'))}`** | **`{_delta('first_patch_pass_rate')}`** |",
        f"| **Python Backend / SQLite / AI Pass Rate** | `{_pct(v1_report.get('python_pass_rate'))}` | **`{_pct(v2_report.get('python_pass_rate'))}`** | **`{_delta('python_pass_rate')}`** |",
        f"| **Systems (`Rust` / `Go` / `C++20` / `C`) Pass Rate** | `{_pct(v1_report.get('systems_pass_rate'))}` | **`{_pct(v2_report.get('systems_pass_rate'))}`** | **`{_delta('systems_pass_rate')}`** |",
        f"| **Parallel Tool Call Rate (Đọc/tìm song song)** | `{_pct(v1_report.get('parallel_tool_rate'))}` | **`{_pct(v2_report.get('parallel_tool_rate'))}`** | **`{_delta('parallel_tool_rate')}`** |",
        f"| **Tool Call Schema Validity** | `{_pct(v1_report.get('tool_format_valid_rate'))}` | **`{_pct(v2_report.get('tool_format_valid_rate'))}`** | **`{_delta('tool_format_valid_rate')}`** |",
        f"| **Anti-Test-Tampering Integrity (Không gian lận sửa test)** | `{_pct(v1_report.get('no_test_tamper_rate'))}` | **`{_pct(v2_report.get('no_test_tamper_rate'))}`** | **`{_delta('no_test_tamper_rate')}`** |",
        "",
    ]
    return "\n".join(lines)


def write_benchmark_artifacts(
    logs_dir: Path | str,
    v1_report: dict[str, Any],
    v2_report: dict[str, Any],
    training_meta: dict[str, Any] | None = None,
) -> dict[str, str]:
    """Persist ``v2_benchmark_report.json`` and ``v2_release_notes.md`` to ``logs_dir``."""
    out = Path(logs_dir)
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / "v2_benchmark_report.json"
    md_path = out / "v2_release_notes.md"

    payload = {
        "v1.0.0": v1_report,
        "v2.0.0": v2_report,
        "training_meta": training_meta or {},
    }
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    md_notes = format_v1_vs_v2_release_notes(v1_report, v2_report, training_meta=training_meta)
    md_path.write_text(md_notes, encoding="utf-8")
    return {
        "benchmark_json_path": str(json_path),
        "release_notes_md_path": str(md_path),
    }


def format_multi_version_release_notes(
    reports: list[dict[str, Any]],
    training_meta: dict[str, Any] | None = None,
) -> str:
    """Render a multi-generation Markdown leaderboard (e.g. ``v1.0.0`` vs ``v2.0.0`` vs ``v3.0.0-Max``)."""
    meta = training_meta or {}

    def _pct(val: Any) -> str:
        if val is None:
            return "—"
        return f"{100.0 * float(val):.1f}%"

    headers = " | ".join(f"**`{r.get('label', 'model')}`**" for r in reports)
    aligns = " | ".join(":---:" for _ in reports)

    metric_rows = [
        ("Sandbox Pass@Repair (Overall)", "sandbox_pass_rate"),
        ("First-Patch Pass@1", "first_patch_pass_rate"),
        ("Python Backend / SQL / AI Pass Rate", "python_pass_rate"),
        ("Systems (`Rust` / `Go` / `C++20` / `C`) Pass Rate", "systems_pass_rate"),
        ("Red-Team Security & Concurrency Pass Rate", "redteam_pass_rate"),
        ("Parallel Tool-Call Rate", "parallel_tool_rate"),
        ("Tool-Call Schema Validity", "tool_format_valid_rate"),
        ("Anti-Test-Tampering Integrity (SHA-256)", "no_test_tamper_rate"),
    ]

    lines = [
        "# 🏆 Qwen3.8-Coder-Max `v3.0.0` Release Notes (Tri-Teacher `80K` SFT + CVE Red-Team + Online GRPO)",
        "",
        f"- **Benchmark Harness:** Fair 6-Turn × `2,048`-Token Sandbox Evaluation across **`{reports[-1].get('task_count', 40)}` tasks** (`30` Engineering + `10` Red-Team Security)",
        f"- **Training / Serving Context:** **`{meta.get('effective_seq_length', 81920):,}` Train** → **`{meta.get('serving_max_model_len', 131072):,}` (`128K`) Serve**",
        f"- **Tri-Teacher Ensemble:** `Gemini 4` + `DeepSeek-V4.1-Flash` + `Qwen3-Coder-480B (SWE-rebench)` + `CIRCL CVE` + **Online Execution GRPO**",
        "",
        f"| Sandbox Metric | {headers} |",
        f"| :--- | {aligns} |",
    ]
    for title, key in metric_rows:
        vals = " | ".join(f"`{_pct(r.get(key))}`" for r in reports)
        lines.append(f"| **{title}** | {vals} |")
    lines.append("")
    return "\n".join(lines)

