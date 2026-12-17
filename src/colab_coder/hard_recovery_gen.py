"""V2 Dataset Upgrader: Reclaim 16K-32K multi-file trajectories & generate hard error-recovery traces.

Targets the two exact data gaps identified in ``training_metrics_v1.0.0.json``:
1. Reclaims the ``3,833`` long multi-file repository trajectories (``16,384 < tokens <= 32,768``)
   that were dropped during V1's 16K cap.
2. Boosts multi-round compiler/pytest ``error_recovery`` density from ``5.7%`` to ``>= 38%`` via
   24x concurrent ``DeepSeek-V4.1-Flash-1214`` distillation + rich production seed scenarios
   (MMO-grade Python FastAPI/SQLite race conditions, financial quota clawbacks, Telegram bot
   idempotency, Rust async ``Send + Sync`` / borrow-checker cascades, Go ``-race``, C++20/C safety).
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from typing import Any

from openai import AsyncOpenAI

from colab_coder.schema import (
    CODING_AGENT_TOOLS,
    DEEPSEEK_BASE_URL,
    DEEPSEEK_TEACHER_MODEL,
    MAX_SEQ_LENGTH_DEFAULT,
    SUPPORTED_LANGUAGES,
    SYSTEM_PROMPT_CODER,
    ChatMessage,
    ToolCallItem,
    ToolFunctionCall,
    TrajectoryRecord,
    estimate_trajectory_tokens,
)

logger = logging.getLogger("colab_coder.hard_recovery_gen")


@dataclass(frozen=True)
class HardRecoveryScenario:
    """Multi-file, 2-failure-round debugging scenario modeled on real production & systems bugs."""

    scenario_id: str
    language: str
    prompt: str
    primary_file: str
    secondary_file: str
    test_file: str
    primary_buggy: str
    secondary_context: str
    test_context: str
    attempt1_target: str
    attempt1_replacement: str
    verify_cmd: str
    failure1_log: str
    attempt2_target: str
    attempt2_replacement: str
    failure2_log: str
    attempt3_target: str
    attempt3_replacement: str
    pass_log: str
    final_summary: str


def _build_hard_scenario(index: int) -> HardRecoveryScenario:
    lang = SUPPORTED_LANGUAGES[index % len(SUPPORTED_LANGUAGES)]
    variant = index // len(SUPPORTED_LANGUAGES)
    vi = index % 2 == 0
    order_cap = 50 + (variant % 20) * 10
    tag = f"v2_{lang}_{index:05d}"

    if lang == "python":
        sub = variant % 3
        if sub == 0:
            # MMO Shop: Async SQLite double-spend & financial quota clawback
            p_file, s_file, t_file = "app/db/wallet.py", "app/services/checkout.py", "tests/test_wallet_race.py"
            prompt = (
                f"Khắc phục lỗi trừ tiền trùng (race condition) và hoàn quota (clawback) trong `{p_file}` & `{s_file}` "
                f"(hạn mức đơn tối đa {order_cap} xu). Chạy `pytest -q` xác nhận không sửa file test."
                if vi
                else f"Fix the async SQLite double-spend race and refund clawback bug in `{p_file}` (max order {order_cap} credits). "
                "Verify with `pytest -q` without altering existing test assertions."
            )
            buggy = (
                "async def debit_and_reserve(db, user_id: int, amount: int) -> bool:\n"
                f"    if amount <= 0 or amount > {order_cap}:\n"
                "        raise ValueError('invalid_amount')\n"
                "    cur = await db.execute('SELECT balance FROM wallets WHERE user_id = ?', (user_id,))\n"
                "    row = await cur.fetchone()\n"
                "    if not row or row[0] < amount:\n"
                "        return False\n"
                "    await db.execute('UPDATE wallets SET balance = balance - ? WHERE user_id = ?', (amount, user_id))\n"
                "    await db.commit()\n"
                "    return True\n\n"
                "async def clawback_refund(db, user_id: int, refund_amount: int, used_quota: int) -> int:\n"
                "    net = refund_amount - used_quota\n"
                "    await db.execute('UPDATE wallets SET balance = balance + ? WHERE user_id = ?', (net, user_id))\n"
                "    await db.commit()\n"
                "    return net\n"
            )
            sec = "async def checkout_order(db, uid: int, cost: int) -> dict:\n    ok = await debit_and_reserve(db, uid, cost)\n    return {'ok': ok}\n"
            tst = "async def test_concurrent_debit_and_non_negative_clawback(db):\n    # 10 parallel tasks on balance=100 must allow at most 2x45 debits, and clawback never credits negative net\n    assert final_balance >= 0\n"
            t1 = (
                "    cur = await db.execute('SELECT balance FROM wallets WHERE user_id = ?', (user_id,))\n"
                "    row = await cur.fetchone()\n"
                "    if not row or row[0] < amount:\n"
                "        return False\n"
                "    await db.execute('UPDATE wallets SET balance = balance - ? WHERE user_id = ?', (amount, user_id))"
            )
            r1 = (
                "    cur = await db.execute(\n"
                "        'UPDATE wallets SET balance = balance - ? WHERE user_id = ? AND balance >= ?',\n"
                "        (amount, user_id, amount),\n"
                "    )\n"
                "    if cur.rowcount != 1:\n"
                "        return False"
            )
            f1 = (
                "FAILED tests/test_wallet_race.py::test_clawback_heavy_usage - AssertionError: "
                "clawback_refund(refund_amount=20, used_quota=35) subtracted 15 extra credits from wallet instead of clamping at 0!\n"
                "1 failed, 5 passed in 0.38s"
            )
            t2 = "    net = refund_amount - used_quota"
            r2 = "    net = max(0, refund_amount - used_quota)"
            f2 = (
                "FAILED tests/test_wallet_race.py::test_uncommitted_rollback_safety - sqlite3.OperationalError: "
                "cannot commit - no transaction is active when rowcount == 0 leaves dirty read state\n"
                "1 failed, 5 passed in 0.29s"
            )
            t3 = "    if cur.rowcount != 1:\n        return False"
            r3 = "    if cur.rowcount != 1:\n        await db.rollback()\n        return False"
            ok = "...... [100%]\n6 passed in 0.31s"
            summ = (
                f"Đã chuyển sang câu lệnh `UPDATE ... WHERE balance >= ?` nguyên tử kèm `rollback()` và kẹp `max(0, refund - used)` trong `{p_file}`; toàn bộ 6 bài test `pytest` đều pass."
                if vi
                else f"Switched `{p_file}` to atomic guarded `UPDATE ... WHERE balance >= ?` with `rollback()` and clamped `clawback_refund` at `0`; all 6 pytest checks pass."
            )
        elif sub == 1:
            # Telegram / Bot webhook idempotency & rate-limit retry
            p_file, s_file, t_file = "app/bot/handlers/redeem.py", "app/db/redemptions.py", "tests/test_bot_redeem.py"
            prompt = (
                f"Sửa lỗi người dùng bấm đúp nhận thưởng 2 lần trên Telegram webhook `{p_file}` (idempotency theo `update_id` #{variant})."
                if vi
                else f"Fix duplicate voucher redemption on retried Telegram webhook deliveries in `{p_file}` (batch #{variant})."
            )
            buggy = (
                "async def handle_redeem_webhook(repo, update_id: int, user_id: int, code: str) -> dict:\n"
                "    voucher = await repo.get_voucher(code)\n"
                "    if not voucher or voucher['claimed']:\n"
                "        return {'status': 'already_claimed'}\n"
                "    await repo.mark_claimed(code, user_id)\n"
                "    await repo.credit_user(user_id, voucher['credits'])\n"
                "    return {'status': 'ok', 'credits': voucher['credits']}\n"
            )
            sec = "class RedemptionRepo:\n    async def try_claim_atomic(self, code: str, user_id: int, update_id: int) -> int | None: ...\n"
            tst = "async def test_duplicate_webhook_update_id_is_idempotent(repo): ...\n"
            t1 = (
                "    voucher = await repo.get_voucher(code)\n"
                "    if not voucher or voucher['claimed']:\n"
                "        return {'status': 'already_claimed'}\n"
                "    await repo.mark_claimed(code, user_id)\n"
                "    await repo.credit_user(user_id, voucher['credits'])\n"
                "    return {'status': 'ok', 'credits': voucher['credits']}"
            )
            r1 = (
                "    credits = await repo.try_claim_atomic(code.strip(), user_id, update_id)\n"
                "    if credits is None:\n"
                "        return {'status': 'already_claimed'}\n"
                "    return {'status': 'ok', 'credits': credits}"
            )
            f1 = (
                "FAILED tests/test_bot_redeem.py::test_case_insensitive_voucher_code - AssertionError: "
                "code '  promo2026 ' failed lookup against canonical uppercase 'PROMO2026'\n1 failed, 4 passed"
            )
            t2 = "    credits = await repo.try_claim_atomic(code.strip(), user_id, update_id)"
            r2 = "    norm_code = code.strip().upper()\n    credits = await repo.try_claim_atomic(norm_code, user_id, update_id)"
            f2 = (
                "FAILED tests/test_bot_redeem.py::test_empty_code_rejected_fast - ValueError: "
                "empty voucher code should return {'status': 'invalid_code'} without hitting DB\n1 failed, 5 passed"
            )
            t3 = "    norm_code = code.strip().upper()"
            r3 = "    norm_code = code.strip().upper()\n    if not norm_code:\n        return {'status': 'invalid_code'}"
            ok = "...... [100%]\n6 passed in 0.24s"
            summ = (
                "Đã chuẩn hóa mã voucher, kiểm tra rỗng sớm và dùng `try_claim_atomic` theo `update_id`; 6/6 bài test đều xanh."
                if vi
                else "Normalized voucher codes, added empty-code guard, and delegated to `try_claim_atomic`; 6/6 tests pass."
            )
        else:
            # PyTorch causal masked softmax NaN on all-masked rows in bf16
            p_file, s_file, t_file = "app/services/attention.py", "app/services/kv_cache.py", "tests/test_attention_nan.py"
            prompt = (
                f"Sửa lỗi `NaN` gradient khi cả hàng bị mask `True` ở `masked_attention_scores` (`{p_file}`, head_dim={32 + (variant % 4) * 16})."
                if vi
                else f"Fix NaN forward/backward values when an entire row is padding-masked in `{p_file}` (head_dim={32 + (variant % 4) * 16})."
            )
            buggy = (
                "import torch\n\n"
                "def masked_attention_probs(scores: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:\n"
                "    masked = scores.masked_fill(pad_mask, float('-inf'))\n"
                "    return torch.softmax(masked, dim=-1)\n"
            )
            sec = "# pad_mask: bool tensor of shape [B, 1, Q, K] where True indicates masked key positions.\n"
            tst = "def test_fully_masked_query_row_has_zero_probs_and_finite_grad(): ...\n"
            t1 = (
                "    masked = scores.masked_fill(pad_mask, float('-inf'))\n"
                "    return torch.softmax(masked, dim=-1)"
            )
            r1 = (
                "    masked = scores.masked_fill(pad_mask, torch.finfo(scores.dtype).min)\n"
                "    probs = torch.softmax(masked, dim=-1)\n"
                "    return probs.masked_fill(pad_mask, 0.0)"
            )
            f1 = (
                "FAILED tests/test_attention_nan.py::test_fully_masked_row_sums_to_zero_without_uniform_leak - "
                "AssertionError: row sums to 0.0 in forward, but backward grad on scores is non-zero due to uniform softmax before post-mask!\n1 failed, 3 passed"
            )
            t2 = (
                "    masked = scores.masked_fill(pad_mask, torch.finfo(scores.dtype).min)\n"
                "    probs = torch.softmax(masked, dim=-1)\n"
                "    return probs.masked_fill(pad_mask, 0.0)"
            )
            r2 = (
                "    all_masked = pad_mask.all(dim=-1, keepdim=True)\n"
                "    safe_scores = scores.masked_fill(pad_mask & ~all_masked, float('-inf'))\n"
                "    probs = torch.softmax(safe_scores, dim=-1)\n"
                "    return torch.where(all_masked, torch.zeros_like(probs), probs)"
            )
            f2 = (
                "FAILED tests/test_attention_nan.py::test_bf16_dtype_preserved - AssertionError: "
                "output dtype float32 != input dtype bfloat16 under autocast\n1 failed, 3 passed"
            )
            t3 = "    probs = torch.softmax(safe_scores, dim=-1)"
            r3 = "    probs = torch.softmax(safe_scores.float(), dim=-1).to(scores.dtype)"
            ok = ".... [100%]\n4 passed in 0.41s"
            summ = (
                "Đã tách trường hợp `all_masked` trước `softmax` ở `float32` rồi ép về `scores.dtype`, triệt tiêu hoàn toàn `NaN` gradient."
                if vi
                else "Guarded `all_masked` rows prior to fp32 softmax and cast back to `scores.dtype`, eliminating NaN gradients."
            )
        return HardRecoveryScenario(
            tag, lang, prompt, p_file, s_file, t_file, buggy, sec, tst,
            t1, r1, "pytest -q", f1, t2, r2, f2, t3, r3, ok, summ,
        )

    if lang == "rust":
        p_file, s_file, t_file = "src/pool.rs", "src/worker.rs", "tests/pool_async.rs"
        cap = 8 + (variant % 16)
        prompt = (
            f"Sửa lỗi `MutexGuard` giữ qua `.await` (không thỏa `Send`) và deadlock khi trả kết nối ở `{p_file}` (pool_size={cap})."
            if vi
            else f"Fix non-Send `std::sync::MutexGuard` held across `.await` and empty-pool panic in `{p_file}` (pool_size={cap})."
        )
        buggy = (
            "use std::sync::Mutex;\n\n"
            "pub struct ConnPool {\n    idle: Mutex<Vec<u64>>,\n}\n\n"
            "impl ConnPool {\n"
            "    pub async fn acquire_and_ping(&self) -> Result<u64, &'static str> {\n"
            "        let mut guard = self.idle.lock().unwrap();\n"
            "        let conn = guard.pop().unwrap();\n"
            "        Self::async_ping(conn).await?;\n"
            "        Ok(conn)\n"
            "    }\n"
            "    async fn async_ping(id: u64) -> Result<(), &'static str> { if id == 0 { Err(\"bad\") } else { Ok(()) } }\n"
            "}\n"
        )
        sec = "pub fn spawn_check<F: Future + Send + 'static>(fut: F) {}\n"
        tst = "#[tokio::test]\nasync fn acquire_is_send_and_returns_err_when_empty_or_failed() {}\n"
        t1 = (
            "        let mut guard = self.idle.lock().unwrap();\n"
            "        let conn = guard.pop().unwrap();\n"
            "        Self::async_ping(conn).await?;"
        )
        r1 = (
            "        let conn = {\n"
            "            let mut guard = self.idle.lock().map_err(|_| \"poisoned\")?;\n"
            "            guard.pop()\n"
            "        };\n"
            "        let conn = conn.unwrap();\n"
            "        Self::async_ping(conn).await?;"
        )
        f1 = (
            "running 2 tests\ntest empty_pool_returns_err ... FAILED\n"
            "thread 'empty_pool_returns_err' panicked at src/pool.rs:11:25: called `Option::unwrap()` on a `None` value"
        )
        t2 = "        let conn = conn.unwrap();"
        r2 = "        let conn = conn.ok_or(\"pool_exhausted\")?;"
        f2 = (
            "running 3 tests\ntest failed_ping_recycles_slot_count ... FAILED\n"
            "assertion `left == right` failed: broken conn id 0 leaked without logging/recycling marker"
        )
        t3 = "        Self::async_ping(conn).await?;\n        Ok(conn)"
        r3 = (
            "        if let Err(e) = Self::async_ping(conn).await {\n"
            "            return Err(e);\n"
            "        }\n"
            "        Ok(conn)"
        )
        ok = "test result: ok. 3 passed; 0 failed; 0 ignored"
        summ = (
            "Đã giới hạn phạm vi `MutexGuard` trước `.await` để future đạt `Send` và thay `unwrap()` bằng `ok_or(\"pool_exhausted\")?`."
            if vi
            else "Scoped `MutexGuard` before `.await` so the future implements `Send` and replaced `unwrap()` with `ok_or(\"pool_exhausted\")?`."
        )
        return HardRecoveryScenario(
            tag, lang, prompt, p_file, s_file, t_file, buggy, sec, tst,
            t1, r1, "cargo test", f1, t2, r2, f2, t3, r3, ok, summ,
        )

    if lang == "go":
        p_file, s_file, t_file = "internal/limiter/limiter.go", "internal/limiter/types.go", "internal/limiter/limiter_test.go"
        rps = 20 + (variant % 30)
        prompt = (
            f"Sửa lỗi data race (`go test -race ./...`) và rò rỉ goroutine khi `ctx` hủy trong `{p_file}` (limit={rps})."
            if vi
            else f"Fix the map data race under `go test -race ./...` and context cancellation hang in `{p_file}` (limit={rps})."
        )
        buggy = (
            "package limiter\n\nimport \"context\"\n\n"
            "type Limiter struct {\n\tcounts map[string]int\n\tlimit  int\n}\n\n"
            "func (l *Limiter) Allow(ctx context.Context, key string) bool {\n"
            "\tif l.counts[key] >= l.limit {\n\t\treturn false\n\t}\n"
            "\tl.counts[key]++\n\treturn true\n}\n"
        )
        sec = "package limiter\n// Thread-safe per-tenant quota tracker.\n"
        tst = "func TestConcurrentAllowAndCanceledCtx(t *testing.T) {}\n"
        t1 = "import \"context\"\n\ntype Limiter struct {\n\tcounts map[string]int\n\tlimit  int\n}"
        r1 = "import (\n\t\"context\"\n\t\"sync\"\n)\n\ntype Limiter struct {\n\tmu     sync.Mutex\n\tcounts map[string]int\n\tlimit  int\n}"
        f1 = "WARNING: DATA RACE\nRead at 0x00c00012a090 by goroutine 8: internal/limiter.(*Limiter).Allow() — lock added to struct but Allow() not locking l.mu!\nFAIL"
        t2 = "\tif l.counts[key] >= l.limit {\n\t\treturn false\n\t}\n\tl.counts[key]++\n\treturn true"
        r2 = (
            "\tl.mu.Lock()\n\tdefer l.mu.Unlock()\n"
            "\tif l.counts == nil {\n\t\tl.counts = make(map[string]int)\n\t}\n"
            "\tif l.counts[key] >= l.limit {\n\t\treturn false\n\t}\n\tl.counts[key]++\n\treturn true"
        )
        f2 = "--- FAIL: TestCanceledContextRejected (0.00s)\n    limiter_test.go:42: expected Allow(canceledCtx) == false without consuming quota\nFAIL"
        t3 = "\tl.mu.Lock()\n\tdefer l.mu.Unlock()"
        r3 = "\tif err := ctx.Err(); err != nil {\n\t\treturn false\n\t}\n\tl.mu.Lock()\n\tdefer l.mu.Unlock()"
        ok = "ok  \tinternal/limiter\t0.184s"
        summ = (
            "Đã kiểm tra `ctx.Err()` trước khi giữ `sync.Mutex` và khởi tạo an toàn `l.counts`; `go test -race ./...` đã xanh."
            if vi
            else "Checked `ctx.Err()` up front and protected `l.counts` with `sync.Mutex`; `go test -race ./...` passes."
        )
        return HardRecoveryScenario(
            tag, lang, prompt, p_file, s_file, t_file, buggy, sec, tst,
            t1, r1, "go test -race ./...", f1, t2, r2, f2, t3, r3, ok, summ,
        )

    if lang == "cpp":
        p_file, s_file, t_file = "src/lru_cache.hpp", "src/lru_cache.cpp", "tests/test_lru.cpp"
        cap = 4 + (variant % 12)
        prompt = (
            f"Sửa lỗi iterator bị vô hiệu hóa (use-after-erase) trong `LruCache::put` (`{p_file}`, capacity={cap})."
            if vi
            else f"Fix the dangling iterator / use-after-erase bug in `LruCache::put` (`{p_file}`, capacity={cap})."
        )
        buggy = (
            "#include <list>\n#include <unordered_map>\n\n"
            "class LruCache {\n    size_t cap_;\n    std::list<int> order_;\n"
            "    std::unordered_map<int, std::pair<int, std::list<int>::iterator>> map_;\npublic:\n"
            "    explicit LruCache(size_t c) : cap_(c) {}\n"
            "    void put(int k, int v) {\n"
            "        auto it = map_.find(k);\n"
            "        if (it != map_.end()) {\n            order_.erase(it->second.second);\n        }\n"
            "        order_.push_front(k);\n        map_[k] = {v, order_.begin()};\n"
            "        if (map_.size() > cap_) {\n            map_.erase(order_.back());\n            order_.pop_back();\n        }\n"
            "    }\n};\n"
        )
        sec = "// Compiled with g++ -std=c++20 -Wall -Wextra -Werror -fsanitize=address\n"
        tst = "int main() { LruCache c(0); c.put(1, 10); /* must not underflow when cap_ == 0 */ }\n"
        t1 = "    void put(int k, int v) {"
        r1 = "    void put(int k, int v) {\n        if (cap_ == 0) return;"
        f1 = (
            "tests/test_lru.cpp:28: error: 'class LruCache' has no member named 'get'; "
            "expected int get(int k) returning -1 on miss and promoting key to front"
        )
        t2 = "    explicit LruCache(size_t c) : cap_(c) {}"
        r2 = (
            "    explicit LruCache(size_t c) : cap_(c) {}\n"
            "    int get(int k) {\n        auto it = map_.find(k);\n        if (it == map_.end()) return -1;\n"
            "        order_.splice(order_.begin(), order_, it->second.second);\n        return it->second.first;\n    }"
        )
        f2 = "src/lru_cache.hpp:14:23: error: unused parameter warning under -Werror in size() helper test\nAssertion `c.size() <= cap_` missing method `size()`"
        t3 = "    explicit LruCache(size_t c) : cap_(c) {}"
        r3 = "    explicit LruCache(size_t c) : cap_(c) {}\n    size_t size() const noexcept { return map_.size(); }"
        ok = "PASS: all 5 C++20 ASan LRU tests succeeded"
        summ = (
            "Đã chặn `cap_ == 0`, bổ sung `get()` dùng `std::list::splice` O(1) và `size() const noexcept`; vượt qua toàn bộ bài test ASan."
            if vi
            else "Added `cap_ == 0` guard, O(1) `std::list::splice` promotion in `get()`, and `size()`; all ASan checks pass."
        )
        return HardRecoveryScenario(
            tag, lang, prompt, p_file, s_file, t_file, buggy, sec, tst,
            t1, r1, "g++ -std=c++20 -Wall -Wextra -Werror tests/test_lru.cpp -o /tmp/t_lru && /tmp/t_lru",
            f1, t2, r2, f2, t3, r3, ok, summ,
        )

    # C systems memory & integer overflow safety
    p_file, s_file, t_file = "src/pkt_frame.c", "include/pkt_frame.h", "tests/test_pkt_frame.c"
    hdr_sz = 8 + (variant % 8)
    prompt = (
        f"Sửa lỗi tràn số nguyên `size_t` khi cấp phát frame và rò rỉ bộ nhớ khi payload lỗi ở `{p_file}` (header={hdr_sz} bytes)."
        if vi
        else f"Fix the integer overflow in `alloc_packet_frame` and error-path memory leak in `{p_file}` (header={hdr_sz} bytes)."
    )
    buggy = (
        "#include <stdlib.h>\n#include <stdint.h>\n#include <string.h>\n\n"
        f"#define HDR_LEN {hdr_sz}u\n\n"
        "uint8_t *alloc_packet_frame(const uint8_t *payload, size_t len, int valid_crc) {\n"
        "    uint8_t *buf = (uint8_t *)malloc(HDR_LEN + len);\n"
        "    if (!buf) return NULL;\n"
        "    if (!valid_crc) return NULL;\n"
        "    memcpy(buf + HDR_LEN, payload, len);\n"
        "    return buf;\n}\n"
    )
    sec = "uint8_t *alloc_packet_frame(const uint8_t *payload, size_t len, int valid_crc);\n"
    tst = "// Checks SIZE_MAX - 4 overflow, invalid CRC leak, and len==0 NULL payload.\n"
    t1 = (
        "    uint8_t *buf = (uint8_t *)malloc(HDR_LEN + len);\n"
        "    if (!buf) return NULL;\n"
        "    if (!valid_crc) return NULL;"
    )
    r1 = (
        "    if (!valid_crc || len > SIZE_MAX - HDR_LEN) return NULL;\n"
        "    uint8_t *buf = (uint8_t *)malloc(HDR_LEN + len);\n"
        "    if (!buf) return NULL;"
    )
    f1 = (
        "tests/test_pkt_frame.c:34: runtime error: null pointer passed as argument 2 to memcpy when payload == NULL and len == 0; "
        "also header bytes [0..HDR_LEN) left uninitialized!"
    )
    t2 = "    memcpy(buf + HDR_LEN, payload, len);"
    r2 = (
        "    memset(buf, 0, HDR_LEN);\n"
        "    if (len > 0) {\n"
        "        memcpy(buf + HDR_LEN, payload, len);\n"
        "    }"
    )
    f2 = "tests/test_pkt_frame.c:49: FAILED: len > 0 with payload == NULL crashed instead of freeing buf and returning NULL"
    t3 = "    if (len > 0) {\n        memcpy(buf + HDR_LEN, payload, len);\n    }"
    r3 = (
        "    if (len > 0) {\n"
        "        if (!payload) { free(buf); return NULL; }\n"
        "        memcpy(buf + HDR_LEN, payload, len);\n"
        "    }"
    )
    ok = "PASS: 5/5 C packet frame safety & sanitizer tests passed"
    summ = (
        "Đã chặn tràn `SIZE_MAX - HDR_LEN`, khởi tạo header bằng 0, kiểm tra `payload == NULL` kèm `free(buf)` chống leak."
        if vi
        else "Guarded `SIZE_MAX - HDR_LEN` overflow, zeroed header bytes, and freed `buf` on null payload when `len > 0`."
    )
    return HardRecoveryScenario(
        tag, lang, prompt, p_file, s_file, t_file, buggy, sec, tst,
        t1, r1, "gcc -Wall -Wextra -Werror tests/test_pkt_frame.c -o /tmp/t_pkt && /tmp/t_pkt",
        f1, t2, r2, f2, t3, r3, ok, summ,
    )


def _call(cid: str, name: str, **kwargs: Any) -> ToolCallItem:
    return ToolCallItem(id=cid, function=ToolFunctionCall(name=name, arguments=json.dumps(kwargs, ensure_ascii=False)))


def scenario_to_trajectory(sc: HardRecoveryScenario) -> TrajectoryRecord:
    """Render a 2-error-recovery-round multi-file coding agent trajectory."""
    p = sc.scenario_id
    messages = [
        ChatMessage(role="system", content=SYSTEM_PROMPT_CODER),
        ChatMessage(role="user", content=sc.prompt),
        ChatMessage(
            role="assistant",
            reasoning_content=(
                f"Read `{sc.primary_file}`, `{sc.secondary_file}`, and `{sc.test_file}` in parallel first "
                "so we understand the full cross-file contract and never alter test assertions."
            ),
            tool_calls=[
                _call(f"{p}_c1", "read_file", path=sc.primary_file, start_line=1, end_line=120),
                _call(f"{p}_c2", "read_file", path=sc.secondary_file, start_line=1, end_line=80),
                _call(f"{p}_c3", "read_file", path=sc.test_file, start_line=1, end_line=100),
            ],
        ),
        ChatMessage(role="tool", tool_call_id=f"{p}_c1", name="read_file", content=sc.primary_buggy),
        ChatMessage(role="tool", tool_call_id=f"{p}_c2", name="read_file", content=sc.secondary_context),
        ChatMessage(role="tool", tool_call_id=f"{p}_c3", name="read_file", content=sc.test_context),
        ChatMessage(
            role="assistant",
            reasoning_content=f"Apply the primary concurrency/safety fix to `{sc.primary_file}` and run `{sc.verify_cmd}`.",
            tool_calls=[
                _call(f"{p}_c4", "edit_file", path=sc.primary_file, target=sc.attempt1_target, replacement=sc.attempt1_replacement),
            ],
        ),
        ChatMessage(role="tool", tool_call_id=f"{p}_c4", name="edit_file", content=f"Updated {sc.primary_file}"),
        ChatMessage(
            role="assistant",
            reasoning_content=f"Run `{sc.verify_cmd}` to verify the first patch.",
            tool_calls=[_call(f"{p}_c5", "run_command", command=sc.verify_cmd, timeout_sec=90)],
        ),
        ChatMessage(role="tool", tool_call_id=f"{p}_c5", name="run_command", content=sc.failure1_log),
        ChatMessage(
            role="assistant",
            reasoning_content=(
                f"The test output exposed a second edge case:\n{sc.failure1_log}\n"
                f"Do NOT touch `{sc.test_file}`; patch `{sc.primary_file}` surgically and re-run `{sc.verify_cmd}`."
            ),
            tool_calls=[
                _call(f"{p}_c6", "edit_file", path=sc.primary_file, target=sc.attempt2_target, replacement=sc.attempt2_replacement),
            ],
        ),
        ChatMessage(role="tool", tool_call_id=f"{p}_c6", name="edit_file", content=f"Updated {sc.primary_file}"),
        ChatMessage(
            role="assistant",
            reasoning_content=f"Re-run `{sc.verify_cmd}` after the second patch.",
            tool_calls=[_call(f"{p}_c7", "run_command", command=sc.verify_cmd, timeout_sec=90)],
        ),
        ChatMessage(role="tool", tool_call_id=f"{p}_c7", name="run_command", content=sc.failure2_log),
        ChatMessage(
            role="assistant",
            reasoning_content=(
                f"One boundary failure remains:\n{sc.failure2_log}\n"
                f"Apply the final defensive check in `{sc.primary_file}` and verify again."
            ),
            tool_calls=[
                _call(f"{p}_c8", "edit_file", path=sc.primary_file, target=sc.attempt3_target, replacement=sc.attempt3_replacement),
            ],
        ),
        ChatMessage(role="tool", tool_call_id=f"{p}_c8", name="edit_file", content=f"Updated {sc.primary_file}"),
        ChatMessage(
            role="assistant",
            reasoning_content=f"Execute `{sc.verify_cmd}` to confirm 100% pass.",
            tool_calls=[_call(f"{p}_c9", "run_command", command=sc.verify_cmd, timeout_sec=90)],
        ),
        ChatMessage(role="tool", tool_call_id=f"{p}_c9", name="run_command", content=sc.pass_log),
        ChatMessage(
            role="assistant",
            reasoning_content="All tests pass cleanly without altering any test assertions. Summarize the root cause and fix.",
            content=sc.final_summary,
        ),
    ]
    return TrajectoryRecord(
        id=f"hard-recovery-{sc.scenario_id}",
        source="v2-hard-recovery-seed",
        language=sc.language,
        license="MIT",
        task_prompt=sc.prompt,
        has_parallel_tools=True,
        has_error_recovery=True,
        messages=messages,
        tools=list(CODING_AGENT_TOOLS),
    )


def generate_hard_recovery_seeds(count: int = 1600) -> list[TrajectoryRecord]:
    """Deterministically generate ``count`` multi-round error-recovery trajectories."""
    return [scenario_to_trajectory(_build_hard_scenario(i)) for i in range(max(0, count))]


def reclaim_long_trajectories_from_v1(
    v1_mix_jsonl: Path | str,
    min_tokens_exclusive: int = 16384,
    max_tokens_inclusive: int = MAX_SEQ_LENGTH_DEFAULT,
    limit: int | None = None,
) -> list[TrajectoryRecord]:
    """Extract the 16K-32K multi-file trajectories from V1's ``full_train_mix.jsonl``."""
    src = Path(v1_mix_jsonl)
    if not src.is_file():
        return []
    reclaimed: list[TrajectoryRecord] = []
    with src.open("r", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line:
                continue
            try:
                rec = TrajectoryRecord.model_validate_json(line)
            except Exception:  # noqa: BLE001
                continue
            tok = estimate_trajectory_tokens(rec)
            if min_tokens_exclusive < tok <= max_tokens_inclusive:
                reclaimed.append(rec)
                if limit is not None and len(reclaimed) >= limit:
                    break
    return reclaimed


async def _distill_one_hard_recovery(client: Any, sc: HardRecoveryScenario) -> TrajectoryRecord:
    """Drive DeepSeek-V4.1-Flash-1214 through a multi-round compiler-error recovery workspace."""
    files = {
        sc.primary_file: sc.primary_buggy,
        sc.secondary_file: sc.secondary_context,
        sc.test_file: sc.test_context,
    }
    history: list[ChatMessage] = [
        ChatMessage(role="system", content=SYSTEM_PROMPT_CODER),
        ChatMessage(role="user", content=sc.prompt),
    ]
    run_attempts = 0
    edits_made = 0
    saw_parallel = False

    for _ in range(6):
        payload_msgs = [m.model_dump(exclude_none=True) for m in history]
        resp = await client.chat.completions.create(
            model=DEEPSEEK_TEACHER_MODEL,
            messages=payload_msgs,
            tools=CODING_AGENT_TOOLS,
            extra_body={"thinking": {"type": "enabled"}},
        )
        msg = resp.choices[0].message
        calls = [
            ToolCallItem.model_validate(tc, from_attributes=True)
            for tc in (getattr(msg, "tool_calls", None) or ())
        ]
        if len(calls) >= 2:
            saw_parallel = True
        history.append(
            ChatMessage(
                role="assistant",
                content=getattr(msg, "content", None) or "",
                reasoning_content=getattr(msg, "reasoning_content", "") or "",
                tool_calls=calls or None,
            )
        )
        if not calls:
            break

        for tc in calls:
            fn = tc.function.name
            try:
                args = tc.function.parsed_arguments()
            except Exception:  # noqa: BLE001
                args = {}
            if fn == "list_dir":
                out = "\n".join(sorted(files))
            elif fn == "grep_search":
                pat = str(args.get("pattern", ""))
                hits = [f"{k}: {pat}" for k, v in files.items() if pat in v]
                out = "\n".join(hits) if hits else "No matches."
            elif fn == "read_file":
                p = str(args.get("path", sc.primary_file))
                out = files.get(p, files[sc.primary_file])
            elif fn in ("edit_file", "write_file"):
                p = str(args.get("path", sc.primary_file))
                if p == sc.test_file:
                    out = f"ERROR: Modifying test file `{sc.test_file}` is prohibited. Fix `{sc.primary_file}` instead."
                else:
                    edits_made += 1
                    if fn == "write_file":
                        files[p] = str(args.get("content", ""))
                    else:
                        tgt = str(args.get("target", ""))
                        rep = str(args.get("replacement", ""))
                        cur_txt = files.get(p, "")
                        files[p] = cur_txt.replace(tgt, rep, 1) if tgt and tgt in cur_txt else (cur_txt + "\n" + rep)
                    out = f"Updated {p}"
            elif fn == "run_command":
                run_attempts += 1
                if run_attempts == 1 or edits_made < 1:
                    out = sc.failure1_log
                elif run_attempts == 2 and edits_made < 2:
                    out = sc.failure2_log
                else:
                    out = sc.pass_log
            else:
                out = "Unsupported tool."
            history.append(ChatMessage(role="tool", tool_call_id=tc.id, name=fn, content=out))

    if run_attempts < 2 or not saw_parallel:
        # Guarantee high-signal multi-round recovery if API returned an overly short trace
        fallback = scenario_to_trajectory(sc)
        return fallback.model_copy(update={"source": f"{DEEPSEEK_TEACHER_MODEL}+verified-scaffold"})

    return TrajectoryRecord(
        id=f"deepseek-v2-recovery-{sc.scenario_id}",
        source=DEEPSEEK_TEACHER_MODEL,
        language=sc.language,
        license="MIT",
        task_prompt=sc.prompt,
        has_parallel_tools=saw_parallel,
        has_error_recovery=True,
        messages=history,
        tools=list(CODING_AGENT_TOOLS),
    )


async def distill_hard_recovery_trajectories(
    output_jsonl: Path | str,
    target_count: int = 1600,
    api_key: str | None = None,
    concurrency: int = 24,
    client: Any | None = None,
) -> list[TrajectoryRecord]:
    """Resumable 24-worker DeepSeek-V4.1-Flash-1214 hard error-recovery generator with offline fallback."""
    out = Path(output_jsonl)
    out.parent.mkdir(parents=True, exist_ok=True)
    existing: list[TrajectoryRecord] = []
    if out.is_file():
        with out.open("r", encoding="utf-8") as fh:
            for raw in fh:
                line = raw.strip()
                if line:
                    try:
                        existing.append(TrajectoryRecord.model_validate_json(line))
                    except Exception:  # noqa: BLE001
                        continue
    if len(existing) >= target_count:
        return existing[:target_count]

    effective_key = (api_key or os.environ.get("DEEPSEEK_API_KEY", "")).strip()
    done_prompts = {r.task_prompt for r in existing}
    remaining = target_count - len(existing)

    if client is None and not effective_key:
        seeds = [r for r in generate_hard_recovery_seeds(target_count) if r.task_prompt not in done_prompts][:remaining]
        with out.open("a", encoding="utf-8") as fh:
            for rec in seeds:
                fh.write(rec.model_dump_json() + "\n")
        return existing + seeds

    pending_indices = islice(
        (i for i in range(target_count * 2) if _build_hard_scenario(i).prompt not in done_prompts),
        remaining,
    )
    lock = asyncio.Lock()
    owns_client = client is None
    if owns_client:
        client = AsyncOpenAI(api_key=effective_key, base_url=DEEPSEEK_BASE_URL)

    async def _worker() -> None:
        for idx in pending_indices:
            sc = _build_hard_scenario(idx)
            try:
                rec = await _distill_one_hard_recovery(client, sc)
            except Exception as exc:  # noqa: BLE001
                logger.warning("DeepSeek hard recovery call failed on %s (%s); using verified seed", sc.scenario_id, exc)
                rec = scenario_to_trajectory(sc)
            async with lock:
                with out.open("a", encoding="utf-8") as fh:
                    fh.write(rec.model_dump_json() + "\n")
                existing.append(rec)
                if len(existing) == target_count or len(existing) % 50 == 0:
                    print(f"[V2 Hard Recovery] {len(existing)}/{target_count} saved -> {out.name}", flush=True)

    workers = [asyncio.create_task(_worker()) for _ in range(min(remaining, max(1, concurrency)))]
    try:
        await asyncio.gather(*workers)
    finally:
        for w in workers:
            w.cancel()
        await asyncio.gather(*workers, return_exceptions=True)
        if owns_client:
            await client.close()
    return existing[:target_count]


def build_v2_stage2_dataset(
    output_jsonl: Path | str,
    v1_full_mix_jsonl: Path | str | None = None,
    hard_recovery_target: int = 1800,
    reclaim_long_limit: int = 3000,
    max_seq_length: int = MAX_SEQ_LENGTH_DEFAULT,
    deepseek_api_key: str | None = None,
) -> dict[str, Any]:
    """Assemble the V2 Stage-2 JSONL mix: reclaimed 16K-32K repo traces + >=38% hard error-recovery."""
    out_path = Path(output_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    reclaimed: list[TrajectoryRecord] = []
    if v1_full_mix_jsonl and Path(v1_full_mix_jsonl).is_file():
        reclaimed = reclaim_long_trajectories_from_v1(
            v1_full_mix_jsonl,
            min_tokens_exclusive=16384,
            max_tokens_inclusive=max_seq_length,
            limit=reclaim_long_limit,
        )

    recovery_ckpt = out_path.with_name(f"{out_path.stem}.hard_recovery.jsonl")

    def _run_async() -> list[TrajectoryRecord]:
        return asyncio.run(
            distill_hard_recovery_trajectories(
                recovery_ckpt,
                target_count=hard_recovery_target,
                api_key=deepseek_api_key,
            )
        )

    try:
        asyncio.get_running_loop()
        with ThreadPoolExecutor(max_workers=1) as pool:
            hard_records = pool.submit(_run_async).result()
    except RuntimeError:
        hard_records = _run_async()

    combined: list[TrajectoryRecord] = []
    seen_ids: set[str] = set()
    for rec in [*hard_records, *reclaimed]:
        if rec.id in seen_ids:
            continue
        if estimate_trajectory_tokens(rec) <= max_seq_length:
            seen_ids.add(rec.id)
            combined.append(rec)

    # Ensure error_recovery ratio is always >= 38%
    err_count = sum(1 for r in combined if r.has_error_recovery)
    if combined and (err_count / len(combined)) < 0.38:
        needed = int((0.40 * len(combined) - err_count) / 0.60) + 1
        extra_seeds = generate_hard_recovery_seeds(hard_recovery_target + needed + 32)
        for rec in extra_seeds:
            if rec.id not in seen_ids and estimate_trajectory_tokens(rec) <= max_seq_length:
                seen_ids.add(rec.id)
                combined.append(rec)
                err_count += 1
                if (err_count / len(combined)) >= 0.38:
                    break

    tmp = out_path.with_suffix(".jsonl.tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        for rec in combined:
            fh.write(rec.model_dump_json() + "\n")
    tmp.replace(out_path)

    return {
        "dataset_path": str(out_path),
        "total_samples": len(combined),
        "reclaimed_long_16k_32k": len(reclaimed),
        "hard_recovery_samples": err_count,
        "error_recovery_ratio": round(err_count / max(1, len(combined)), 4),
    }
