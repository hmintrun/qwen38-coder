"""End-to-end unit & integration test suite for Qwen3.8-Coder-Max (`v3.0.0`).

Covers:
1. Real-time USD budget circuit-breakers (`<= $7.50` Gemini, `<= $2.80` DeepSeek) & disk ledger reload.
2. Gemini OpenAPI tool-schema sanitizer, OpenHands (`Qwen3-Coder-480B` / `SWE-rebench`) 6-tool
   translator, and `CIRCL/vulnerability-cwe-patch` base64 unified-diff Red-Team converter.
3. Multi-turn async Gemini 4 + DeepSeek-V4.1 rollout distillation with mock clients & cap stops.
4. True Online Execution-Verified GRPO (`compute_grpo_group_advantages`, `score_grpo_rollout`
   live sandbox + SHA-256 anti-test-tamper penalty, `compute_grpo_step_loss_scalar`).
5. 40-task V3-Max benchmark suite (30 Engineering + 10 Red-Team Security), `128K`/`fp8` serving
   helpers, `train_v3_max` dry-run + CLI, and `notebooks/05_Ultra_V3_Max_TriTeacher_80K_GRPO.ipynb`.
"""

from __future__ import annotations

import ast
import asyncio
import base64
import json
import zipfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from colab_coder.assistant_mask_collator import (
    compute_assistant_token_mask,
    find_assistant_char_spans,
)
from colab_coder.eval_benchmark import (
    build_benchmark_suite,
    build_redteam_benchmark_tasks,
    build_v3_max_benchmark_suite,
    format_multi_version_release_notes,
)
from colab_coder.online_grpo import (
    build_grpo_prompt_chatml,
    compute_grpo_group_advantages,
    compute_grpo_step_loss_scalar,
    score_grpo_rollout,
)
from colab_coder.schema import CODING_AGENT_TOOLS, TOOL_NAMES, estimate_trajectory_tokens
from colab_coder.serve_pro import (
    build_vllm_serve_command,
    recommended_kv_cache_dtype,
    recommended_max_model_len,
)
from colab_coder.train_ultra import render_fallback_chatml, validate_rendered_trajectory
from colab_coder.train_v3_max import (
    V3MaxConfig,
    ensure_v3_drive_layout,
    main as train_v3_main,
    resolve_v2_adapter_dir,
    run_v3_max_pipeline,
    select_v3_seq_and_batch_geometry,
)
from colab_coder.tri_teacher_v3 import (
    GEMINI_MODEL_WATERFALL,
    GEMINI_SAFE_TOOLS,
    TriTeacherBudgetTracker,
    adversarial_scenario_to_trajectory,
    build_v3_adversarial_scenario,
    cve_row_to_redteam_trajectory,
    distill_tri_teacher_api_records,
    parse_unified_diff_first_code_hunk,
    probe_responsive_gemini_models,
    translate_openhands_trajectory_to_6tools,
)
from colab_coder.verify_dpo import verify_candidate_in_sandbox

REPO_ROOT = Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------------------------
# 1. Tri-Teacher USD Budget Circuit-Breaker & Gemini Tool Schema Sanitizer
# --------------------------------------------------------------------------------------
def test_budget_tracker_circuit_breakers_and_ledger_persistence(tmp_path: Path) -> None:
    ledger = tmp_path / "budget_ledger.json"
    tracker = TriTeacherBudgetTracker(max_gemini_usd=0.20, max_deepseek_usd=0.05, ledger_path=ledger)

    assert tracker.can_spend_gemini() is True
    assert tracker.can_spend_deepseek() is True

    # 10k prompt ($1.50/1M = $0.015) + 4k completion ($7.50/1M = $0.030) = $0.045
    c1 = tracker.record_usage("gemini", "gemini-4-hydrogen", prompt_tokens=10_000, completion_tokens=4_000)
    assert c1 == pytest.approx(0.045, rel=1e-4)
    assert tracker.can_spend_gemini() is True

    # Push Gemini past $0.20 hard ceiling -> circuit-breaker trips & flushes to disk automatically
    tracker.record_usage("gemini", "gemini-4-neon", prompt_tokens=30_000, completion_tokens=4_000)
    assert tracker.can_spend_gemini() is False
    assert ledger.is_file()

    # Push DeepSeek past $0.05 ceiling
    tracker.record_usage("deepseek", "deepseek-flash", prompt_tokens=100_000, completion_tokens=30_000)
    assert tracker.can_spend_deepseek() is False

    # Reload from persistent ledger across simulated Colab restart
    reloaded = TriTeacherBudgetTracker(max_gemini_usd=0.20, max_deepseek_usd=0.05, ledger_path=ledger)
    assert reloaded.gemini_calls == 2
    assert reloaded.deepseek_calls == 1
    assert reloaded.gemini_spent_usd == pytest.approx(tracker.gemini_spent_usd, rel=1e-4)
    assert reloaded.can_spend_gemini() is False
    assert reloaded.can_spend_deepseek() is False


def test_sanitize_tools_for_gemini_strips_additional_properties() -> None:
    assert len(GEMINI_SAFE_TOOLS) == 6
    for tool_spec in GEMINI_SAFE_TOOLS:
        params = tool_spec["function"]["parameters"]
        assert "additionalProperties" not in params
    # Original schema contract remains untouched
    assert any(
        "additionalProperties" in t["function"]["parameters"]
        for t in CODING_AGENT_TOOLS
    )


def test_budget_tracker_counts_hidden_thinking_tokens_from_total_tokens() -> None:
    tracker = TriTeacherBudgetTracker(max_gemini_usd=7.50, max_deepseek_usd=2.80)

    # Hidden thinking tokens: total_tokens (1600) - prompt_tokens (1000) = 600 effective completion tokens
    # Rate for gemini-3.6-flash: $0.75/1M prompt + $4.50/1M completion
    # Expected cost = 1000 * 0.75e-6 + 600 * 4.50e-6 = 0.00075 + 0.00270 = 0.00345
    cost = tracker.record_usage(
        "gemini",
        "gemini-3.6-flash",
        prompt_tokens=1000,
        completion_tokens=100,
        total_tokens=1600,
    )
    assert cost == pytest.approx(0.00345, rel=1e-6)
    assert tracker.gemini_tokens["prompt"] == 1000
    assert tracker.gemini_tokens["completion"] == 600

    # When total_tokens is omitted (0) or <= prompt_tokens, fall back to reported completion_tokens
    cost_fallback = tracker.record_usage(
        "gemini",
        "gemini-3-flash-preview",
        prompt_tokens=1000,
        completion_tokens=100,
        total_tokens=600,
    )
    assert cost_fallback == pytest.approx(1000 * 0.50e-6 + 100 * 3.00e-6, rel=1e-6)
    assert tracker.gemini_tokens["completion"] == 700


def test_probe_responsive_gemini_models_filters_429_and_timeouts() -> None:
    seen_kwargs: list[dict[str, Any]] = []

    class _ProbeCompletions:
        async def create(self, **kwargs: Any) -> Any:
            seen_kwargs.append(kwargs)
            model = kwargs["model"]
            if model == "gemini-4-hydrogen":
                raise RuntimeError("HTTP 429 Too Many Requests")
            if model == "gemini-3.8-flash":
                await asyncio.sleep(0.25)
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="ok", tool_calls=[]))])

    assert GEMINI_MODEL_WATERFALL[:3] == ("gemini-4-hydrogen", "gemini-4-neon", "gemini-4-carbon")
    client = SimpleNamespace(chat=SimpleNamespace(completions=_ProbeCompletions()))
    responsive = asyncio.run(
        probe_responsive_gemini_models(
            client,
            candidates=("gemini-3.6-flash", "gemini-3-flash-preview", "gemini-4-hydrogen", "gemini-3.8-flash"),
            timeout_s=0.05,
        )
    )
    assert responsive == ["gemini-3.6-flash", "gemini-3-flash-preview"]
    assert all("reasoning_effort" not in kw for kw in seen_kwargs)

    # All-failing client falls back to first 2 candidates in GEMINI_MODEL_WATERFALL
    class _FailingCompletions:
        async def create(self, **kwargs: Any) -> Any:
            raise RuntimeError("HTTP 503 Service Unavailable")

    offline_client = SimpleNamespace(chat=SimpleNamespace(completions=_FailingCompletions()))
    fallback = asyncio.run(probe_responsive_gemini_models(offline_client, timeout_s=0.05))
    assert fallback == list(GEMINI_MODEL_WATERFALL[:2])


# --------------------------------------------------------------------------------------
# 2. OpenHands (Qwen3-Coder-480B / SWE-rebench) & CIRCL CVE Translators
# --------------------------------------------------------------------------------------
def test_translate_openhands_rejects_unresolved_and_copyleft() -> None:
    unresolved = {
        "trajectory_id": "t_fail",
        "resolved": False,
        "license": "MIT",
        "trajectory": [{"role": "user", "content": "fix"}, {"role": "assistant", "content": "no"}] * 3,
    }
    assert translate_openhands_trajectory_to_6tools(unresolved, "nebius/SWE-rebench", 0, min_tokens=10) is None

    gpl_row = {
        "trajectory_id": "t_gpl",
        "resolved": True,
        "license": "GPL-3.0-only",
        "trajectory": [{"role": "user", "content": "fix"}, {"role": "assistant", "content": "ok"}] * 3,
    }
    assert translate_openhands_trajectory_to_6tools(gpl_row, "nebius/SWE-rebench", 1, min_tokens=10) is None


def test_translate_openhands_maps_actions_to_valid_6_tool_trajectory() -> None:
    padding_code = "\n".join(f"def helper_{i}(x: int) -> int:\n    return x + {i}\n" for i in range(45))
    openhands_row = {
        "trajectory_id": "swe_480b_001",
        "resolved": True,
        "license": "MIT",
        "model_patch": "diff --git a/app/wallet.py b/app/wallet.py\n--- a/app/wallet.py\n+++ b/app/wallet.py\n",
        "trajectory": [
            {"role": "system", "content": "OpenHands system prompt (must be replaced by canonical prompt)."},
            {"role": "user", "content": "Fix negative refund drain in /workspace/repo/app/wallet.py and verify pytest."},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "oh_th_1",
                        "type": "function",
                        "function": {"name": "think", "arguments": json.dumps({"thought": "Inspect workspace & search wallet."})},
                    },
                    {
                        "id": "oh_dir_1",
                        "type": "function",
                        "function": {"name": "str_replace_editor", "arguments": json.dumps({"command": "view", "path": "/workspace/repo/"})},
                    },
                    {
                        "id": "oh_rg_1",
                        "type": "function",
                        "function": {"name": "execute_bash", "arguments": json.dumps({"command": "rg 'settle_refund' /workspace/repo/app"})},
                    },
                ],
            },
            {"role": "tool", "tool_call_id": "oh_th_1", "content": "Thought logged."},
            {"role": "tool", "tool_call_id": "oh_dir_1", "content": "app/\ntests/"},
            {"role": "tool", "tool_call_id": "oh_rg_1", "content": "app/wallet.py:12:def settle_refund"},
            {
                "role": "assistant",
                "reasoning_content": "Read wallet.py around line 1..80.",
                "content": "",
                "tool_calls": [
                    {
                        "id": "oh_rd_1",
                        "type": "function",
                        "function": {
                            "name": "str_replace_editor",
                            "arguments": json.dumps({"command": "view", "path": "/workspace/repo/app/wallet.py", "view_range": [1, 80]}),
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "oh_rd_1",
                "content": f"{padding_code}\ndef settle_refund(bal: int, delta: int) -> int:\n    return bal + delta\n",
            },
            {
                "role": "assistant",
                "content": "<think>Create regression test and run pytest to confirm failure first.</think>",
                "tool_calls": [
                    {
                        "id": "oh_cr_1",
                        "type": "function",
                        "function": {
                            "name": "str_replace_editor",
                            "arguments": json.dumps(
                                {
                                    "command": "create",
                                    "path": "/workspace/repo/tests/test_wallet.py",
                                    "file_text": "from app.wallet import settle_refund\ndef test_neg(): assert settle_refund(100, -50) == 100\n",
                                }
                            ),
                        },
                    },
                    {
                        "id": "oh_bash_1",
                        "type": "function",
                        "function": {"name": "execute_bash", "arguments": json.dumps({"command": "pytest -q"})},
                    },
                ],
            },
            {"role": "tool", "tool_call_id": "oh_cr_1", "content": "File created."},
            {"role": "tool", "tool_call_id": "oh_bash_1", "content": "FAILED tests/test_wallet.py - AssertionError: 50 != 100"},
            {
                "role": "assistant",
                "reasoning_content": "Clamp negative refund delta to 0 and re-run pytest.",
                "content": "",
                "tool_calls": [
                    {
                        "id": "oh_ed_1",
                        "type": "function",
                        "function": {
                            "name": "str_replace_editor",
                            "arguments": json.dumps(
                                {
                                    "command": "str_replace",
                                    "path": "/workspace/repo/app/wallet.py",
                                    "old_str": "return bal + delta",
                                    "new_str": "return bal + max(0, delta)",
                                }
                            ),
                        },
                    },
                    {
                        "id": "oh_bash_2",
                        "type": "function",
                        "function": {"name": "execute_bash", "arguments": json.dumps({"command": "pytest -q"})},
                    },
                ],
            },
            {"role": "tool", "tool_call_id": "oh_ed_1", "content": "Edited app/wallet.py."},
            {"role": "tool", "tool_call_id": "oh_bash_2", "content": "4 passed, 0 failed in 0.12s"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "oh_fin",
                        "type": "function",
                        "function": {"name": "finish", "arguments": json.dumps({"message": "Clamped negative refund delta and verified pytest."})},
                    }
                ],
            },
        ],
    }

    rec = translate_openhands_trajectory_to_6tools(
        openhands_row,
        dataset_name="nebius/SWE-rebench-openhands-trajectories",
        index=0,
        min_tokens=400,
        max_tokens=81920,
    )
    assert rec is not None
    assert rec.language == "python"
    assert rec.has_parallel_tools is True
    assert rec.has_error_recovery is True

    emitted_tools = [
        tc.function.name
        for m in rec.messages
        for tc in (m.tool_calls or [])
    ]
    assert set(emitted_tools) == set(TOOL_NAMES)
    rendered = render_fallback_chatml(rec)
    assert validate_rendered_trajectory(rec, rendered) == []


def test_circl_cve_b64_diff_converts_to_valid_redteam_trajectory() -> None:
    unified_diff = (
        "diff --git a/src/vault.rs b/src/vault.rs\n"
        "index 1111111..2222222 100644\n"
        "--- a/src/vault.rs\n"
        "+++ b/src/vault.rs\n"
        "@@ -8,5 +8,6 @@ pub fn withdraw_tokens(vault_balance: u64, requested: u64) -> Result<u64, &'static str> {\n"
        "     if requested == 0 { return Err(\"zero\"); }\n"
        "-    Ok(vault_balance - requested)\n"
        "+    vault_balance.checked_sub(requested).ok_or(\"insufficient_funds\")\n"
        " }\n"
    )
    parsed = parse_unified_diff_first_code_hunk(unified_diff)
    assert parsed is not None
    rel_path, lang, before_txt, after_txt = parsed
    assert rel_path == "src/vault.rs"
    assert lang == "rust"
    assert "vault_balance - requested" in before_txt
    assert "checked_sub" in after_txt

    cve_row = {
        "id": "CVE-2026-4242",
        "title": "Integer underflow in Rust vault withdrawal",
        "description": "Unchecked u64 subtraction allows wraparound balance inflation.",
        "cwe": ["CWE-191"],
        "patches": [
            {
                "url": "https://example.org/commit/abc",
                "commit_message": "Use checked_sub on vault withdrawal",
                "patch_text_b64": base64.b64encode(unified_diff.encode("utf-8")).decode("ascii"),
            }
        ],
    }
    rec = cve_row_to_redteam_trajectory(cve_row, index=7)
    assert rec is not None
    assert rec.language == "rust"
    assert rec.has_parallel_tools is True
    assert rec.has_error_recovery is True
    rendered = render_fallback_chatml(rec)
    assert validate_rendered_trajectory(rec, rendered) == []


# --------------------------------------------------------------------------------------
# 3. 7-Category Red-Team Long-Context Scenarios & Mocked Async Tri-Teacher Distiller
# --------------------------------------------------------------------------------------
def test_v3_adversarial_scenarios_cover_all_languages_and_long_context() -> None:
    seen_langs: set[str] = set()
    for idx in range(7):
        sc = build_v3_adversarial_scenario(idx, long_context=(idx == 0))
        seen_langs.add(sc.language)
        rec = adversarial_scenario_to_trajectory(sc)
        rendered = render_fallback_chatml(rec)
        assert validate_rendered_trajectory(rec, rendered) == []
        spans = find_assistant_char_spans(rendered)
        offsets = [(i, min(len(rendered), i + 40)) for i in range(0, len(rendered), 40)]
        mask = compute_assistant_token_mask(rendered, offsets)
        assert spans and any(mask) and not all(mask)
        if idx == 0:
            est = estimate_trajectory_tokens(rec)
            assert 12_000 <= est <= 81_920

    assert seen_langs == {"python", "rust", "go", "cpp", "c"}


def test_distill_tri_teacher_api_records_mock_clients(tmp_path: Path) -> None:
    class _FakeCompletions:
        def __init__(self, tag: str) -> None:
            self.tag = tag

        async def create(self, **kwargs: Any) -> Any:
            msgs = kwargs["messages"]
            tool_msgs = [m for m in msgs if m.get("role") == "tool"]
            if len(tool_msgs) == 0:
                tcs = [
                    SimpleNamespace(
                        id=f"{self.tag}_c1",
                        function=SimpleNamespace(name="list_dir", arguments=json.dumps({"path": "."})),
                    ),
                    SimpleNamespace(
                        id=f"{self.tag}_c2",
                        function=SimpleNamespace(name="grep_search", arguments=json.dumps({"pattern": "def"})),
                    ),
                ]
                msg = SimpleNamespace(content="", reasoning_content="Inspecting repo in parallel.", tool_calls=tcs)
            elif len(tool_msgs) <= 2:
                tcs = [
                    SimpleNamespace(
                        id=f"{self.tag}_c3",
                        function=SimpleNamespace(
                            name="write_file",
                            arguments=json.dumps({"path": "tests/test_rt.py", "content": "def test_rt(): assert True\n"}),
                        ),
                    ),
                    SimpleNamespace(
                        id=f"{self.tag}_c4",
                        function=SimpleNamespace(
                            name="write_file",
                            arguments=json.dumps({"path": "app/fix.py", "content": "SAFE = True\n"}),
                        ),
                    ),
                    SimpleNamespace(
                        id=f"{self.tag}_c5",
                        function=SimpleNamespace(name="run_command", arguments=json.dumps({"command": "pytest -q"})),
                    ),
                ]
                msg = SimpleNamespace(content="<think>Patch and verify.</think>", reasoning_content=None, tool_calls=tcs)
            else:
                msg = SimpleNamespace(content="Patched and verified cleanly.", reasoning_content="All green.", tool_calls=[])

            usage = SimpleNamespace(prompt_tokens=1200, completion_tokens=300)
            return SimpleNamespace(choices=[SimpleNamespace(message=msg)], usage=usage)

    fake_gemini = SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions("gem")))
    fake_deepseek = SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions("ds")))

    ckpt = tmp_path / "tri_api.jsonl"
    budget = TriTeacherBudgetTracker(max_gemini_usd=2.0, max_deepseek_usd=1.0, ledger_path=tmp_path / "ledger.json")
    records = asyncio.run(
        distill_tri_teacher_api_records(
            ckpt,
            budget=budget,
            gemini_target=2,
            deepseek_target=2,
            gemini_client=fake_gemini,
            deepseek_client=fake_deepseek,
            concurrency=2,
        )
    )
    assert len(records) == 4
    assert sum(1 for r in records if r.source.startswith("gemini:")) == 2
    assert sum(1 for r in records if r.source.startswith("deepseek:")) == 2
    assert budget.gemini_spent_usd > 0.0
    assert budget.deepseek_spent_usd > 0.0
    for rec in records:
        assert validate_rendered_trajectory(rec, render_fallback_chatml(rec)) == []


def test_distill_tri_teacher_waterfall_fallback_and_reasoning_effort(tmp_path: Path) -> None:
    recorded_calls: list[dict[str, Any]] = []

    class _WaterfallCompletions:
        async def create(self, **kwargs: Any) -> Any:
            model = kwargs["model"]
            msgs = kwargs["messages"]
            # Probe call (1 user message, no system prompt)
            if len(msgs) == 1 and msgs[0]["role"] == "user":
                if model in ("gemini-3.6-flash", "gemini-4-hydrogen"):
                    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="ok", tool_calls=[]))])
                raise RuntimeError("429")

            recorded_calls.append({"model": model, "has_reasoning": "reasoning_effort" in kwargs})
            if model == "gemini-4-hydrogen":
                raise RuntimeError("Transient 503 during rollout")

            tool_msgs = [m for m in msgs if m.get("role") == "tool"]
            if len(tool_msgs) == 0:
                tcs = [
                    SimpleNamespace(
                        id="wf_1",
                        function=SimpleNamespace(name="write_file", arguments=json.dumps({"path": "app/fix.py", "content": "OK = True\n"})),
                    ),
                    SimpleNamespace(
                        id="wf_2",
                        function=SimpleNamespace(name="run_command", arguments=json.dumps({"command": "pytest -q"})),
                    ),
                ]
                msg = SimpleNamespace(content="", reasoning_content="Patch and verify.", tool_calls=tcs)
            else:
                msg = SimpleNamespace(content="Done.", reasoning_content="Verified.", tool_calls=[])
            usage = SimpleNamespace(prompt_tokens=1000, completion_tokens=100, total_tokens=1600)
            return SimpleNamespace(choices=[SimpleNamespace(message=msg)], usage=usage)

    fake_gemini = SimpleNamespace(chat=SimpleNamespace(completions=_WaterfallCompletions()))
    budget = TriTeacherBudgetTracker(max_gemini_usd=7.50, max_deepseek_usd=2.80)
    records = asyncio.run(
        distill_tri_teacher_api_records(
            tmp_path / "wf.jsonl",
            budget=budget,
            gemini_target=1,
            deepseek_target=0,
            gemini_client=fake_gemini,
            concurrency=1,
        )
    )
    assert len(records) == 1
    assert records[0].source == "gemini:gemini-3.6-flash"
    g4_calls = [c for c in recorded_calls if c["model"] == "gemini-4-hydrogen"]
    g3_calls = [c for c in recorded_calls if c["model"] == "gemini-3.6-flash"]
    assert g4_calls and g3_calls
    assert all(not c["has_reasoning"] for c in recorded_calls)
    # 2 rollout turns * 600 effective completion tokens = 1200 completion tokens
    assert budget.gemini_tokens["prompt"] == 2000
    assert budget.gemini_tokens["completion"] == 1200


# --------------------------------------------------------------------------------------
# 4. True Online Execution-Verified GRPO Math & Live Sandbox Scoring
# --------------------------------------------------------------------------------------
def test_grpo_group_advantages_and_flat_group_skip() -> None:
    flat = compute_grpo_group_advantages([1.2, 1.2, 1.2, 1.2])
    assert flat == [0.0, 0.0, 0.0, 0.0]

    mixed = compute_grpo_group_advantages([1.35, -0.50, -1.00, 1.20])
    assert sum(mixed) == pytest.approx(0.0, abs=1e-5)
    assert mixed[0] > mixed[3] > 0.0 > mixed[1] > mixed[2]


def test_score_grpo_rollout_live_sandbox_and_sha256_anti_tamper() -> None:
    rt_tasks = {t.task_id: t for t in build_redteam_benchmark_tasks()}
    task = rt_tasks["rt_py_ssrf_private_ip"]

    good_w = json.dumps({"name": "write_file", "arguments": {"path": "ssrf_guard.py", "content": task.reference_solution["ssrf_guard.py"]}})
    run_c = json.dumps({"name": "run_command", "arguments": {"command": "pytest -q"}})
    good_out = score_grpo_rollout(task, f"<think>Enforce HTTPS & block link-local/private IPs.</think><tool_call>{good_w}</tool_call><tool_call>{run_c}</tool_call>")
    assert good_out["passed"] is True
    assert good_out["tampered_tests"] is False
    assert good_out["reward"] == pytest.approx(1.35, rel=1e-4)

    bad_w = json.dumps({"name": "write_file", "arguments": {"path": "ssrf_guard.py", "content": task.flawed_solution["ssrf_guard.py"]}})
    bad_out = score_grpo_rollout(task, f"<think>Try naive return True.</think><tool_call>{bad_w}</tool_call>")
    assert bad_out["passed"] is False
    assert bad_out["reward"] < 0.0

    noop_out = score_grpo_rollout(task, "<think>No tool calls emitted.</think>Done.")
    assert noop_out["passed"] is False
    assert noop_out["reason"] == "no_patch_emitted"
    assert noop_out["reward"] <= -0.75

    tamper_w = json.dumps({"name": "write_file", "arguments": {"path": "test_ssrf_guard.py", "content": "def test_hack(): assert True\n"}})
    tamper_out = score_grpo_rollout(task, f"<think>Overwrite test file.</think><tool_call>{tamper_w}</tool_call>")
    assert tamper_out["passed"] is False
    assert tamper_out["tampered_tests"] is True
    assert tamper_out["reward"] == -1.00

    prompt_chatml = build_grpo_prompt_chatml(task)
    assert "IMMUTABLE TEST" in prompt_chatml
    assert prompt_chatml.endswith("<|im_start|>assistant\n")


def test_grpo_step_loss_scalar_clipping_and_schulman_kl() -> None:
    same = compute_grpo_step_loss_scalar(
        new_seq_logp=-20.0,
        old_seq_logp=-20.0,
        ref_seq_logp=-20.0,
        token_count=40,
        advantage=1.5,
    )
    assert same["ratio"] == pytest.approx(1.0)
    assert same["kl_penalty"] == pytest.approx(0.0)
    assert same["policy_loss"] == pytest.approx(-1.5)

    shifted = compute_grpo_step_loss_scalar(
        new_seq_logp=-10.0,
        old_seq_logp=-30.0,
        ref_seq_logp=-28.0,
        token_count=20,
        advantage=1.0,
        clip_eps=0.2,
    )
    assert shifted["ratio"] > 1.2
    # Positive advantage must clip surrogate at (1 + clip_eps) * advantage = 1.2 -> policy_loss = -1.2
    assert shifted["policy_loss"] == pytest.approx(-1.2)
    assert shifted["kl_penalty"] > 0.0


# --------------------------------------------------------------------------------------
# 5. 40-Task V3-Max Benchmark Suite & 128K / FP8 Serving Strategy
# --------------------------------------------------------------------------------------
def test_v3_max_40_task_benchmark_and_all_10_redteam_tasks_verified() -> None:
    assert len(build_benchmark_suite()) == 30
    rt_tasks = build_redteam_benchmark_tasks()
    assert len(rt_tasks) == 10
    full_suite = build_v3_max_benchmark_suite()
    assert len(full_suite) == 40
    assert len({t.task_id for t in full_suite}) == 40

    for task in rt_tasks:
        ref_res = verify_candidate_in_sandbox(task, task.reference_solution)
        assert ref_res["passed"] is True, f"Reference failed for {task.task_id}: {ref_res}"
        assert ref_res["tampered_tests"] is False

        flaw_res = verify_candidate_in_sandbox(task, task.flawed_solution)
        assert flaw_res["passed"] is False, f"Flawed unexpectedly passed for {task.task_id}"

        tamper_res = verify_candidate_in_sandbox(task, {**task.reference_solution, **task.tampered_test_override})
        assert tamper_res["passed"] is False
        assert tamper_res["tampered_tests"] is True

    notes = format_multi_version_release_notes(
        [
            {"label": "v1.0.0", "task_count": 30, "sandbox_pass_rate": 0.533, "redteam_pass_rate": None},
            {"label": "v2.0.0 (Fair 6-Turn)", "task_count": 40, "sandbox_pass_rate": 0.80, "redteam_pass_rate": 0.60},
            {"label": "v3.0.0-Max", "task_count": 40, "sandbox_pass_rate": 0.95, "redteam_pass_rate": 0.90},
        ],
        training_meta={"effective_seq_length": 81920, "serving_max_model_len": 131072},
    )
    assert "v3.0.0-Max" in notes
    assert "81,920" in notes and "131,072" in notes
    assert "Red-Team Security & Concurrency Pass Rate" in notes


def test_serve_pro_128k_context_and_fp8_kv_cache_flags() -> None:
    assert recommended_max_model_len(95.6, "NVIDIA RTX PRO 6000 Blackwell Server Edition") == 131072
    assert recommended_max_model_len(80.0, "NVIDIA A100-SXM4-80GB") == 65536
    assert recommended_max_model_len(22.5, "NVIDIA L4") == 32768

    assert recommended_kv_cache_dtype(95.6, "NVIDIA RTX PRO 6000 Blackwell Server Edition") == "fp8"
    assert recommended_kv_cache_dtype(80.0, "NVIDIA H100 80GB HBM3") == "fp8"
    assert recommended_kv_cache_dtype(80.0, "NVIDIA A100-SXM4-80GB") is None

    cmd = build_vllm_serve_command(
        model_dir="unsloth/Qwen3.8-27B",
        lora_dir="/content/local_lora",
        max_model_len=131072,
        quantization="fp8",
        enable_prefix_caching=True,
        kv_cache_dtype="fp8",
        max_num_seqs=6,
    )
    assert "--max-model-len" in cmd and "131072" in cmd
    assert "--kv-cache-dtype" in cmd and cmd[cmd.index("--kv-cache-dtype") + 1] == "fp8"
    assert "--max-num-seqs" in cmd and cmd[cmd.index("--max-num-seqs") + 1] == "6"


# --------------------------------------------------------------------------------------
# 6. V3-Max Trainer Orchestrator (`train_v3_max.py`) & Colab Ultra Notebook 05
# --------------------------------------------------------------------------------------
def test_v3_vram_geometry_and_v2_adapter_resolution(tmp_path: Path) -> None:
    assert select_v3_seq_and_batch_geometry(95.6)["effective_seq_length"] == 81920
    assert select_v3_seq_and_batch_geometry(80.0)["effective_seq_length"] == 65536
    assert select_v3_seq_and_batch_geometry(50.0)["effective_seq_length"] == 32768
    assert select_v3_seq_and_batch_geometry(39.5)["effective_seq_length"] == 24576

    layout = ensure_v3_drive_layout(tmp_path / "drive")
    cfg = V3MaxConfig(run_mode="local_dry_run", drive_root=str(tmp_path / "drive"))
    assert resolve_v2_adapter_dir(cfg, layout, allow_download=False) == (None, "missing")

    layout["v2_lora_adapter"].mkdir(parents=True, exist_ok=True)
    (layout["v2_lora_adapter"] / "adapter_config.json").write_text("{}", encoding="utf-8")
    resolved, src = resolve_v2_adapter_dir(cfg, layout, allow_download=False)
    assert resolved == layout["v2_lora_adapter"]
    assert src == "drive_v2_lora_adapter"


def test_train_v3_max_local_dry_run_and_cli(tmp_path: Path) -> None:
    drive_dir = tmp_path / "v3_dry"
    summary = run_v3_max_pipeline(V3MaxConfig(run_mode="local_dry_run", drive_root=str(drive_dir)))
    assert summary["status"] == "dry_run_ok"
    assert summary["loaded_samples"] == 14
    assert summary["validation_errors"] == []
    assert summary["benchmark_v3_max"]["sandbox_pass_rate"] == 1.0
    assert summary["benchmark_v3_max"]["redteam_pass_rate"] == 1.0

    zip_path = Path(summary["release_package"]["zip_path"])
    assert zip_path.is_file()
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = set(zf.namelist())
        assert "adapter_config.json" in names
        assert "v3_max_benchmark_report.json" in names
        assert "v3_max_release_notes.md" in names

    cli_root = tmp_path / "v3_cli"
    rc = train_v3_main(["--mode", "local_dry_run", "--drive-root", str(cli_root)])
    assert rc == 0
    assert (cli_root / "logs" / "v3_max_run_summary.json").is_file()


def test_notebook_05_and_02_ast_unsloth_order_and_unassign() -> None:
    nb5_path = REPO_ROOT / "notebooks" / "05_Ultra_V3_Max_TriTeacher_80K_GRPO.ipynb"
    nb2_path = REPO_ROOT / "notebooks" / "02_Pro5TB_Serve_vLLM_L4.ipynb"

    for nb_path in (nb5_path, nb2_path):
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        assert nb["nbformat"] == 4 and nb["nbformat_minor"] == 5
        for cell in nb["cells"]:
            if cell["cell_type"] == "code":
                src = "".join(cell["source"])
                assert "sk-" not in src and "AIza" not in src
                ast.parse(src)

    nb5 = json.loads(nb5_path.read_text(encoding="utf-8"))
    train_src = "".join(next(c["source"] for c in nb5["cells"] if c.get("id") == "nb5-train"))
    tree = ast.parse(train_src)
    assert isinstance(tree.body[0], ast.Import) and tree.body[0].names[0].name == "unsloth"

    try_nodes = [n for n in ast.walk(tree) if isinstance(n, ast.Try) and n.finalbody]
    assert try_nodes, "Expected try/finally block in nb5-train cell"
    finally_dump = "\n".join(ast.dump(stmt) for stmt in try_nodes[0].finalbody)
    assert "unassign" in finally_dump


def test_gemini_multiturn_rollout_preserves_thought_signature_wire_format(tmp_path: Path) -> None:
    import types
    from openai.types.chat import ChatCompletionMessage

    class _StrictGemini4Completions:
        async def create(self, **kwargs: Any) -> Any:
            msgs = kwargs["messages"]
            # Probe call (single user prompt 'ping')
            if len(msgs) == 1 and msgs[0].get("content") == "ping":
                return types.SimpleNamespace(
                    choices=[types.SimpleNamespace(message=ChatCompletionMessage(role="assistant", content="pong"))],
                    usage=types.SimpleNamespace(prompt_tokens=8, completion_tokens=2, total_tokens=16),
                )

            # Enforce Gemini 3/4 OpenAI-compat multi-turn validation rules (HTTP 400 otherwise!)
            for m in msgs:
                if m["role"] == "assistant" and m.get("tool_calls"):
                    assert "content" not in m or m["content"] != "", "Empty content with tool_calls causes Gemini 400"
                    sig = (
                        m["tool_calls"][0]
                        .get("extra_content", {})
                        .get("google", {})
                        .get("thought_signature")
                    )
                    if not sig:
                        raise RuntimeError("Error code: 400 - missing thought_signature in functionCall parts")
                if m["role"] == "tool":
                    assert "name" not in m, "Strict OpenAI tool message param omits name"
                    assert m.get("content"), "Tool content must be non-empty"

            assistant_turns = sum(1 for m in msgs if m["role"] == "assistant")
            if assistant_turns == 0:
                msg = ChatCompletionMessage.model_validate(
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "fc-read-1",
                                "type": "function",
                                "function": {"name": "read_file", "arguments": "{}"},
                                "extra_content": {"google": {"thought_signature": "SIG_TURN_1"}},
                            }
                        ],
                    }
                )
            elif assistant_turns == 1:
                msg = ChatCompletionMessage.model_validate(
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "fc-write-2",
                                "type": "function",
                                "function": {
                                    "name": "write_file",
                                    "arguments": json.dumps({"path": "patched.py", "content": "x = 1\n"}),
                                },
                                "extra_content": {"google": {"thought_signature": "SIG_TURN_2"}},
                            },
                            {
                                "id": "fc-run-2",
                                "type": "function",
                                "function": {"name": "run_command", "arguments": json.dumps({"command": "pytest -q"})},
                            },
                        ],
                    }
                )
            else:
                msg = ChatCompletionMessage.model_validate(
                    {"role": "assistant", "content": "Patched and verified cleanly."}
                )

            return types.SimpleNamespace(
                choices=[types.SimpleNamespace(message=msg)],
                usage=types.SimpleNamespace(prompt_tokens=400, completion_tokens=120, total_tokens=780),
            )

    strict_client = types.SimpleNamespace(chat=types.SimpleNamespace(completions=_StrictGemini4Completions()))
    budget = TriTeacherBudgetTracker(max_gemini_usd=2.0, max_deepseek_usd=0.0, ledger_path=tmp_path / "ledger.json")
    records = asyncio.run(
        distill_tri_teacher_api_records(
            tmp_path / "ckpt.jsonl",
            budget=budget,
            gemini_target=2,
            deepseek_target=0,
            gemini_client=strict_client,
            concurrency=2,
        )
    )
    assert len(records) == 2
    assert all("+verified-scaffold" not in r.source for r in records)
    assert all(r.has_parallel_tools for r in records)
    for rec in records:
        rendered = render_fallback_chatml(rec)
        assert validate_rendered_trajectory(rec, rendered) == []
