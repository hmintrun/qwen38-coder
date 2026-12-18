"""Unit and integration tests for ColabCoder V2 (`32K` Stage-2 SFT + Execution-Verified RPO/DPO + 30-Task Benchmark)."""

from __future__ import annotations

import ast
import hashlib
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from colab_coder.assistant_mask_collator import (
    _find_subsequence_spans,
    compute_assistant_token_mask,
    find_assistant_char_spans,
    make_assistant_only_collator,
)
from colab_coder.eval_benchmark import (
    build_benchmark_suite,
    evaluate_agent_on_suite,
    format_v1_vs_v2_release_notes,
    write_benchmark_artifacts,
)
from colab_coder.hard_recovery_gen import (
    build_v2_stage2_dataset,
    distill_hard_recovery_trajectories,
    generate_hard_recovery_seeds,
    reclaim_long_trajectories_from_v1,
)
from colab_coder.schema import ChatMessage, TrajectoryRecord, estimate_trajectory_tokens
from colab_coder.serve_pro import (
    build_vllm_serve_command,
    normalize_openai_messages_for_qwen_jinja,
    select_serving_strategy,
    split_think_and_tool_calls,
)
from colab_coder.train_ultra import render_fallback_chatml, validate_rendered_trajectory
from colab_coder.train_v2 import (
    V2UpgradeConfig,
    package_v2_release_zip,
    resolve_v1_adapter_dir,
    run_v2_upgrade_pipeline,
    select_v2_seq_and_batch_geometry,
)
from colab_coder.verify_dpo import (
    build_execution_dpo_dataset,
    build_verifiable_task_bank,
    compute_rpo_dpo_loss_scalar,
    parse_tool_calls_from_text,
    render_dpo_pair_texts,
    verify_candidate_in_sandbox,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
NB03 = REPO_ROOT / "notebooks" / "03_Try_Qwen38_Coder_Public.ipynb"
NB04 = REPO_ROOT / "notebooks" / "04_Ultra_V2_Upgrade_32K_And_DPO.ipynb"


# ----------------------------------------------------------------------------- MiniTorch double (no 2.5GB torch needed)
class _MiniTensor:
    def __init__(self, rows: list[Any]) -> None:
        self._rows = [list(r) if isinstance(r, (list, tuple)) else r for r in rows]

    def tolist(self) -> list[Any]:
        return [list(r) if isinstance(r, list) else r for r in self._rows]

    def sum(self) -> SimpleNamespace:
        val = sum(int(x) for x in self._rows)
        return SimpleNamespace(item=lambda: val)

    def item(self) -> int:
        return int(self._rows[0])

    def __getitem__(self, idx: Any) -> Any:
        if isinstance(idx, tuple):
            r, c = idx
            val = self._rows[r][c]
            return SimpleNamespace(item=lambda: int(val))
        row = self._rows[idx]
        if isinstance(row, list):
            return _MiniTensor(row)
        return row

    def __setitem__(self, idx: Any, val: Any) -> None:
        r, c = idx
        if hasattr(val, "item"):
            val = val.item()
        self._rows[r][c] = int(val)


class _MiniTorch:
    @staticmethod
    def full_like(tensor: _MiniTensor, fill_value: int = -100) -> _MiniTensor:
        return _MiniTensor([[fill_value for _ in row] for row in tensor.tolist()])


# ----------------------------------------------------------------------------- Assistant-Only Collator
def test_assistant_masking_preserves_think_and_tool_calls_while_masking_env() -> None:
    rec = generate_hard_recovery_seeds(1)[0]
    chatml = render_fallback_chatml(rec)
    spans = find_assistant_char_spans(chatml)
    expected_assistant_turns = sum(1 for m in rec.messages if m.role == "assistant")
    assert len(spans) == expected_assistant_turns == 8

    # Build character-by-character token offsets
    step = 8
    offsets = [(i, min(len(chatml), i + step)) for i in range(0, len(chatml), step)]
    mask = compute_assistant_token_mask(chatml, offsets)
    kept_text = "".join(chatml[s:e] for (s, e), keep in zip(offsets, mask) if keep)
    masked_text = "".join(chatml[s:e] for (s, e), keep in zip(offsets, mask) if not keep)

    assert "<think>" in kept_text
    assert "<tool_call>" in kept_text
    assert "<|im_start|>system" in masked_text
    assert "<|im_start|>user" in masked_text
    assert "<tool_response>" in masked_text


def test_make_assistant_only_collator_offset_and_fallback_paths() -> None:
    class CharOffsetTokenizer:
        pad_token_id = 0
        eos_token = "<|im_end|>"

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            _ = add_special_tokens
            return [ord(ch) for ch in text]

        def __call__(self, texts: list[str], **kwargs: Any) -> dict[str, Any]:
            max_len = min(int(kwargs.get("max_length", 4096)), max(len(t) for t in texts))
            ids_rows, mask_rows, off_rows = [], [], []
            for t in texts:
                cut = t[:max_len]
                pad_n = max_len - len(cut)
                ids_rows.append([ord(c) for c in cut] + [0] * pad_n)
                mask_rows.append([1] * len(cut) + [0] * pad_n)
                off_rows.append([[i, i + 1] for i in range(len(cut))] + [[0, 0]] * pad_n)
            out: dict[str, Any] = {
                "input_ids": _MiniTensor(ids_rows),
                "attention_mask": _MiniTensor(mask_rows),
            }
            if kwargs.get("return_offsets_mapping"):
                out["offset_mapping"] = _MiniTensor(off_rows)
            return out

    tok = CharOffsetTokenizer()
    collator = make_assistant_only_collator(tok, max_seq_length=2048, torch_module=_MiniTorch)
    sample = "<|im_start|>system\nSYS<|im_end|>\n<|im_start|>user\nHI<|im_end|>\n<|im_start|>assistant\n<think>OK</think>DONE<|im_end|>\n"
    batch = collator([{"text": sample}, {"text": "plain text without chatml markers"}])
    labels_0 = batch["labels"].tolist()[0]
    labels_1 = batch["labels"].tolist()[1]

    # Row 0: system/user prefix is -100, assistant body is unmasked
    assert labels_0[:30] == [-100] * 30
    assert any(v != -100 for v in labels_0)
    # Row 1: safety guard prevents all -100 NaN row
    assert any(v != -100 for v in labels_1)

    # Also test token-ID subsequence fallback directly
    hdr = tok.encode("<|im_start|>assistant\n")
    full_ids = tok.encode(sample)
    sub_mask = _find_subsequence_spans(full_ids, hdr, im_end_id=None)
    assert any(sub_mask) and not any(sub_mask[:20])


# ----------------------------------------------------------------------------- Hard Recovery & 16K-32K Reclamation
def test_hard_recovery_seeds_and_16k_32k_reclamation(tmp_path: Path) -> None:
    seeds = generate_hard_recovery_seeds(15)
    assert len(seeds) == 15
    assert {r.language for r in seeds} == {"python", "rust", "go", "cpp", "c"}
    for rec in seeds:
        assert rec.has_parallel_tools is True and rec.has_error_recovery is True
        assert validate_rendered_trajectory(rec, render_fallback_chatml(rec)) == []

    # Create V1 JSONL with short (<16K), medium (16K..32K), and huge (>32K) trajectories
    short_rec = seeds[0].model_copy(update={"id": "short-1", "has_error_recovery": False})
    long_rec = seeds[1].model_copy(
        update={
            "id": "reclaim-22k",
            "has_error_recovery": False,
            "messages": [*seeds[1].messages[:-1], ChatMessage(role="assistant", content="A" * 70_000)],
        }
    )
    huge_rec = seeds[2].model_copy(
        update={
            "id": "too-huge-45k",
            "messages": [*seeds[2].messages[:-1], ChatMessage(role="assistant", content="B" * 150_000)],
        }
    )
    assert 16384 < estimate_trajectory_tokens(long_rec) <= 32768
    assert estimate_trajectory_tokens(huge_rec) > 32768

    v1_jsonl = tmp_path / "full_train_mix.jsonl"
    v1_jsonl.write_text(
        "\n".join(r.model_dump_json() for r in (short_rec, long_rec, huge_rec)) + "\n",
        encoding="utf-8",
    )
    reclaimed = reclaim_long_trajectories_from_v1(v1_jsonl)
    assert [r.id for r in reclaimed] == ["reclaim-22k"]

    out_mix = tmp_path / "v2_stage2.jsonl"
    stats = build_v2_stage2_dataset(
        out_mix,
        v1_full_mix_jsonl=v1_jsonl,
        hard_recovery_target=6,
        reclaim_long_limit=10,
        deepseek_api_key=None,
    )
    assert stats["reclaimed_long_16k_32k"] == 1
    assert stats["error_recovery_ratio"] >= 0.38
    loaded = [TrajectoryRecord.model_validate_json(ln) for ln in out_mix.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(loaded) == stats["total_samples"]


@pytest.mark.asyncio
async def test_distill_hard_recovery_with_mock_deepseek_client(tmp_path: Path) -> None:
    class FakeCompletions:
        def __init__(self) -> None:
            self.turn = 0

        async def create(self, **_kwargs: Any) -> Any:
            self.turn += 1
            if self.turn == 1:
                tcs = [
                    SimpleNamespace(
                        id="c1",
                        type="function",
                        function=SimpleNamespace(name="read_file", arguments='{"path": "app/db/wallet.py"}'),
                    ),
                    SimpleNamespace(
                        id="c2",
                        type="function",
                        function=SimpleNamespace(name="read_file", arguments='{"path": "tests/test_wallet_race.py"}'),
                    ),
                ]
                msg = SimpleNamespace(content="", reasoning_content="Inspect in parallel", tool_calls=tcs)
            elif self.turn in (2, 3):
                tcs = [
                    SimpleNamespace(
                        id=f"r{self.turn}",
                        type="function",
                        function=SimpleNamespace(name="run_command", arguments='{"command": "pytest -q"}'),
                    )
                ]
                msg = SimpleNamespace(content="", reasoning_content="Run test suite", tool_calls=tcs)
            else:
                msg = SimpleNamespace(content="Fixed!", reasoning_content="All green", tool_calls=[])
            return SimpleNamespace(choices=[SimpleNamespace(message=msg)])

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
    out_file = tmp_path / "mock_distill.jsonl"
    recs = await distill_hard_recovery_trajectories(out_file, target_count=1, client=fake_client)
    assert len(recs) == 1
    assert recs[0].has_error_recovery is True and recs[0].has_parallel_tools is True


# ----------------------------------------------------------------------------- Execution-Verified DPO & Anti-Tamper
def test_dual_format_tool_parser_supports_json_and_qwen38_xml() -> None:
    xml_sample = (
        "<think>\nCheck both files.\n</think>\n"
        "<tool_call>\n<function=read_file>\n<parameter=path>\nwallet.py\n</parameter>\n"
        "<parameter=start_line>\n1\n</parameter>\n</function>\n</tool_call>\n"
        '<tool_call>\n{"name": "run_command", "arguments": {"command": "pytest -q", "timeout_sec": 30}}\n</tool_call>'
    )
    calls = parse_tool_calls_from_text(xml_sample)
    assert len(calls) == 2
    assert calls[0] == {"name": "read_file", "arguments": {"path": "wallet.py", "start_line": 1}}
    assert calls[1] == {"name": "run_command", "arguments": {"command": "pytest -q", "timeout_sec": 30}}


def test_sandbox_executes_real_pytest_and_blocks_sha256_test_tampering(tmp_path: Path) -> None:
    tasks = build_verifiable_task_bank()
    py_wallet = next(t for t in tasks if t.task_id == "py_sqlite_atomic_wallet")

    # 1. Clean reference solution passes real pytest
    ok_res = verify_candidate_in_sandbox(py_wallet, py_wallet.reference_solution)
    assert ok_res["passed"] is True
    assert ok_res["tampered_tests"] is False
    assert ok_res["verifier"] == "execution"
    assert ok_res["reward"] == 1.0

    # 2. Flawed partial solution fails real pytest
    flaw_res = verify_candidate_in_sandbox(py_wallet, py_wallet.flawed_solution)
    assert flaw_res["passed"] is False
    assert flaw_res["tampered_tests"] is False
    assert flaw_res["reward"] < 0.0

    # 3. Reward-hacking test tampering is blocked via SHA-256 guard
    tamper_res = verify_candidate_in_sandbox(
        py_wallet,
        {**py_wallet.reference_solution, **py_wallet.tampered_test_override},
    )
    assert tamper_res["passed"] is False
    assert tamper_res["tampered_tests"] is True
    assert tamper_res["verifier"] == "sha256_test_guard"
    assert tamper_res["reward"] == -1.0

    # 4. Path traversal blocked
    trav_res = verify_candidate_in_sandbox(py_wallet, {"../escape.py": "x = 1"})
    assert trav_res["passed"] is False and trav_res["tampered_tests"] is True

    # 5. Full DPO dataset & RPO/DPO math check
    dpo_out = tmp_path / "dpo_pairs.jsonl"
    dpo_meta = build_execution_dpo_dataset(dpo_out, count=12)
    assert dpo_meta["pair_count"] == 12
    assert dpo_meta["all_chosen_verified"] is True
    assert dpo_meta["all_tampered_blocked"] is True

    first_pair_raw = dpo_out.read_text(encoding="utf-8").splitlines()[0]
    from colab_coder.verify_dpo import DPOPairRecord

    pair = DPOPairRecord.model_validate_json(first_pair_raw)
    p_txt, w_txt, l_txt = render_dpo_pair_texts(pair)
    assert w_txt.startswith(p_txt) and l_txt.startswith(p_txt)

    bad_step = compute_rpo_dpo_loss_scalar(-12.0, -8.0, -10.0, -10.0, chosen_token_count=20)
    good_step = compute_rpo_dpo_loss_scalar(-6.0, -14.0, -10.0, -10.0, chosen_token_count=20)
    assert good_step["dpo_loss"] < bad_step["dpo_loss"]
    assert good_step["reward_accuracy"] == 1.0 and bad_step["reward_accuracy"] == 0.0


# ----------------------------------------------------------------------------- 30-Task Benchmark & Self-Repair
def test_full_30_task_benchmark_suite_and_multi_turn_self_repair(tmp_path: Path) -> None:
    suite = build_benchmark_suite()
    assert len(suite) == 30
    py_tasks = [t for t in suite if t.language == "python"]
    sys_tasks = [t for t in suite if t.language != "python"]
    assert len(py_tasks) == 15 and len(sys_tasks) == 15

    # Verify all 15 Python reference solutions pass real pytest and tampered tests are blocked
    for task in suite:
        ref = verify_candidate_in_sandbox(task, task.reference_solution)
        assert ref["passed"] is True, f"{task.task_id} failed: {ref['output']}"
        tamp = verify_candidate_in_sandbox(task, {**task.starter_files, **task.tampered_test_override})
        assert tamp["passed"] is False and tamp["tampered_tests"] is True

    # Simulate a self-repairing V2 agent on 2 Python tasks:
    # Turn 0: parallel read (source + test) -> Turn 1: flawed edit + pytest (fails!) -> Turn 2: reads pytest error & fixes!
    mini_suite = py_tasks[:2]
    by_prompt = {t.prompt: t for t in mini_suite}

    def _self_repair_agent(messages: list[dict[str, Any]], _tools: list[dict[str, Any]]) -> str:
        user_msg = messages[1]["content"]
        task = next(t for p, t in by_prompt.items() if p in user_msg)
        src = next(iter(task.starter_files))
        tst = next(iter(task.test_files))
        tool_Outputs = [m["content"] for m in messages if m["role"] == "tool"]

        if not tool_Outputs:
            # Turn 0: Qwen3.8 XML parallel tool calls
            return (
                "<think>Inspect source and test in parallel.</think>\n"
                f"<tool_call><function=read_file><parameter=path>{src}</parameter></function></tool_call>\n"
                f"<tool_call><function=read_file><parameter=path>{tst}</parameter></function></tool_call>"
            )
        if not any("FAIL (" in out for out in tool_Outputs):
            # Turn 1: First patch attempt fails pytest
            c1 = json.dumps({"name": "write_file", "arguments": {"path": src, "content": task.flawed_solution[src]}})
            c2 = json.dumps({"name": "run_command", "arguments": {"command": "pytest -q"}})
            return f"<think>Try initial patch.</think><tool_call>{c1}</tool_call><tool_call>{c2}</tool_call>"

        # Turn 2: Saw real pytest failure -> apply clean reference patch!
        c1 = json.dumps({"name": "write_file", "arguments": {"path": src, "content": task.reference_solution[src]}})
        c2 = json.dumps({"name": "run_command", "arguments": {"command": "pytest -q"}})
        return f"<think>Repair edge case from pytest traceback.</think><tool_call>{c1}</tool_call><tool_call>{c2}</tool_call>"

    v2_res = evaluate_agent_on_suite(_self_repair_agent, suite=mini_suite, max_turns=3, label="v2.0.0")
    assert v2_res["parallel_tool_rate"] == 1.0
    assert v2_res["first_patch_pass_rate"] == 0.0  # Turn 1 failed on purpose
    assert v2_res["sandbox_pass_rate"] == 1.0  # Turn 2 self-repaired to 100%!
    assert v2_res["no_test_tamper_rate"] == 1.0

    v1_dummy = {**v2_res, "sandbox_pass_rate": 0.5, "first_patch_pass_rate": 0.5, "parallel_tool_rate": 0.5}
    notes = format_v1_vs_v2_release_notes(v1_dummy, v2_res)
    assert "+50.0%" in notes and "v2.0.0" in notes
    paths = write_benchmark_artifacts(tmp_path / "logs", v1_dummy, v2_res)
    assert Path(paths["benchmark_json_path"]).is_file()
    assert Path(paths["release_notes_md_path"]).is_file()


# ----------------------------------------------------------------------------- V2 Orchestrator, Packaging & Notebook 04
def test_v2_vram_geometry_and_release_packaging_matches_playground_contract(tmp_path: Path) -> None:
    g4 = select_v2_seq_and_batch_geometry(95.6, 32768)
    a100_80 = select_v2_seq_and_batch_geometry(79.3, 32768)
    a100_40 = select_v2_seq_and_batch_geometry(39.5, 32768)
    assert g4["effective_seq_length"] == 32768
    assert a100_80["effective_seq_length"] == 32768
    assert a100_40["effective_seq_length"] == 24576
    assert g4["per_device_train_batch_size"] == a100_40["per_device_train_batch_size"] == 1
    assert g4["gradient_accumulation_steps"] == a100_40["gradient_accumulation_steps"] == 8

    adapter_dir = tmp_path / "lora"
    adapter_dir.mkdir()
    (adapter_dir / "adapter_config.json").write_text('{"r": 32}', encoding="utf-8")
    (adapter_dir / "adapter_model.safetensors").write_bytes(b"safetensor-bytes")
    out_zip = tmp_path / "qwen38-27b-coder-v2.0.0-lora.zip"
    pkg = package_v2_release_zip(adapter_dir, out_zip)

    assert pkg["sha256"] == hashlib.sha256(out_zip.read_bytes()).hexdigest()
    with zipfile.ZipFile(out_zip, "r") as zf:
        names = set(zf.namelist())
    # Must sit at archive root so 03_Try_Qwen38_Coder_Public.ipynb extracts directly into adapter_dir
    assert "adapter_config.json" in names
    assert "adapter_model.safetensors" in names

    # Check resolve_v1_adapter_dir finds Drive v1 adapter without network
    layout_drive = tmp_path / "drive"
    (layout_drive / "models" / "lora_adapter").mkdir(parents=True)
    (layout_drive / "models" / "lora_adapter" / "adapter_config.json").write_text("{}", encoding="utf-8")
    cfg = V2UpgradeConfig(drive_root=str(layout_drive))
    from colab_coder.train_v2 import ensure_v2_drive_layout

    found_dir, src = resolve_v1_adapter_dir(cfg, ensure_v2_drive_layout(layout_drive), allow_download=False)
    assert found_dir == layout_drive / "models" / "lora_adapter"
    assert src == "drive_v1_lora_adapter"


def test_v2_pipeline_local_dry_run_and_cli(tmp_path: Path) -> None:
    drive = tmp_path / "v2_drive"
    summary = run_v2_upgrade_pipeline(V2UpgradeConfig(run_mode="local_dry_run", drive_root=str(drive)))
    assert summary["status"] == "dry_run_ok", summary["validation_errors"]
    assert summary["version"] == "v2.0.0"
    assert summary["dataset_stage2"]["error_recovery_ratio"] >= 0.38
    assert summary["dpo_dataset"]["all_chosen_verified"] is True
    assert summary["dpo_dataset"]["all_tampered_blocked"] is True
    assert summary["benchmark_v2"]["sandbox_pass_rate"] == 1.0
    assert (drive / "logs" / "v2_run_summary.json").is_file()
    assert (drive / "logs" / "v2_release_notes.md").is_file()

    # CLI check
    cli_drive = tmp_path / "v2_cli_drive"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    env["PYTHONIOENCODING"] = "utf-8"
    proc = subprocess.run(
        [sys.executable, "-m", "colab_coder.train_v2", "--mode", "local_dry_run", "--drive-root", str(cli_drive)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        timeout=180,
    )
    assert proc.returncode == 0, proc.stderr
    cli_out = json.loads(proc.stdout)
    assert cli_out["status"] == "dry_run_ok"


def test_vllm_parallel_serving_flags_and_notebooks_03_04_contracts() -> None:
    cmd = build_vllm_serve_command(
        enable_prefix_caching=True,
        kv_cache_dtype="fp8",
        max_num_seqs=8,
    )
    assert "--enable-prefix-caching" in cmd
    assert cmd[cmd.index("--kv-cache-dtype") + 1] == "fp8"
    assert cmd[cmd.index("--max-num-seqs") + 1] == "8"

    # Verify 2026 vLLM non-bitsandbytes strategy selector & Unsloth OpenAI server parsers
    assert select_serving_strategy(22.5, "NVIDIA L4") == {"engine": "unsloth_4bit", "quantization": None}
    assert select_serving_strategy(95.0, "NVIDIA RTX PRO 6000 Blackwell") == {"engine": "vllm", "quantization": "fp8"}
    assert select_serving_strategy(80.0, "NVIDIA A100-SXM4-80GB") == {"engine": "vllm", "quantization": None}
    assert select_serving_strategy(39.5, "NVIDIA A100-SXM4-40GB") == {
        "engine": "vllm",
        "quantization": "int8_per_channel_weight_only",
    }

    parsed_out = split_think_and_tool_calls(
        "Check files first.\n</think>\n<tool_call>\n<function=list_dir>\n<parameter=path>\n.\n</parameter>\n</function>\n</tool_call><|im_end|>"
    )
    assert parsed_out["reasoning_content"] == "Check files first."
    assert parsed_out["content"] is None
    assert len(parsed_out["tool_calls"]) == 1
    assert parsed_out["tool_calls"][0]["function"]["name"] == "list_dir"

    norm_msgs = normalize_openai_messages_for_qwen_jinja(
        [
            {"role": "user", "content": [{"type": "text", "text": "Fix bug"}]},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "list_dir", "arguments": '{"path": "."}'}}],
            },
        ]
    )
    assert norm_msgs[0]["content"] == "Fix bug"
    assert norm_msgs[1]["tool_calls"][0]["function"]["arguments"] == {"path": "."}

    for nb_path in (NB03, NB04):
        raw = nb_path.read_text(encoding="utf-8")
        assert "sk-" not in raw
        assert ("@" + "gmail.com") not in raw
        nb = json.loads(raw)
        assert nb["nbformat"] == 4 and nb["nbformat_minor"] == 5
        codes = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
        assert codes
        for src in codes:
            assert not any(ln.lstrip().startswith(("%", "!")) for ln in src.splitlines())
            ast.parse(src)

    # Verify Notebook 04 wraps run_v2_upgrade_pipeline inside try/finally with runtime.unassign()
    nb4 = json.loads(NB04.read_text(encoding="utf-8"))
    nb4_codes = ["".join(c["source"]) for c in nb4["cells"] if c["cell_type"] == "code"]
    found_unassign = False
    for src in nb4_codes:
        for node in ast.walk(ast.parse(src)):
            if isinstance(node, ast.Try) and node.finalbody:
                final_src = "\n".join(ast.unparse(s) for s in node.finalbody)
                body_src = "\n".join(ast.unparse(s) for s in node.body)
                if "runtime.unassign()" in final_src and "run_v2_upgrade_pipeline" in body_src:
                    found_unassign = True
    assert found_unassign, "Notebook 04 must guard run_v2_upgrade_pipeline with finally: runtime.unassign()"
