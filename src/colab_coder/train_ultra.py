"""Unsloth Qwen3.8-27B LoRA training pipeline for Colab Ultra (A100/H100 80GB).

Three run modes share one code path for data loading, filtering and ChatML rendering:

* ``local_dry_run`` - pure CPU verification (no CUDA, no Unsloth). Renders every trajectory
  to Qwen3.8 ChatML, validates ``<think>`` blocks and parallel ``<tool_call>`` payloads,
  checks checkpoint resume detection and writes ``logs/run_summary.json``.
* ``smoke_test`` - short real training run (``smoke_max_steps``) to validate the GPU stack.
* ``full_train`` - full SFT run, exports the LoRA adapter plus serving weights/manifest
  consumed by :mod:`colab_coder.serve_pro` on Colab Pro (L4 24GB).

CLI::

    python -m colab_coder.train_ultra --mode local_dry_run --drive-root ./local_dry_run_out
"""

from __future__ import annotations

import argparse
import dataclasses
import gc
import inspect
import json
import logging
import math
import os
import re
import shutil
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable

from colab_coder.schema import (
    CODING_AGENT_TOOLS,
    SUPPORTED_LANGUAGES,
    SYSTEM_PROMPT_CODER,
    ChatMessage,
    RunMode,
    ToolCallItem,
    ToolFunctionCall,
    TrainingRunConfig,
    TrajectoryRecord,
    estimate_trajectory_tokens,
    format_message_with_think_tags,
)

logger = logging.getLogger("colab_coder.train_ultra")

# --------------------------------------------------------------------------------------
# Sibling slice integration (colab_coder.dataset_mixer) with a self-contained fallback.
# --------------------------------------------------------------------------------------
try:  # pragma: no cover - exercised only once the sibling slice is merged
    from colab_coder.dataset_mixer import (  # type: ignore[import-not-found]
        build_mixed_training_dataset as _mixer_build_dataset,
    )
    from colab_coder.dataset_mixer import (  # type: ignore[import-not-found]
        load_trajectories_jsonl as _mixer_load_jsonl,
    )

    HAS_DATASET_MIXER = True
except ImportError:  # dataset_mixer not merged on this branch yet
    _mixer_build_dataset = None
    _mixer_load_jsonl = None
    HAS_DATASET_MIXER = False


RUN_SUMMARY_FILENAME = "run_summary.json"
SERVING_MANIFEST_FILENAME = "serving_manifest.json"
_CHECKPOINT_RE = re.compile(r"^checkpoint-(\d+)$")
_CHECKPOINT_MARKERS = ("trainer_state.json", "adapter_config.json")
# Real tool calls only (the system tools header shows a `{"name": <function-name>}` template).
_TOOL_CALL_BLOCK = '<tool_call>\n{"name": "'

SANITY_CHECK_PROMPT = (
    "Hãy kiểm tra và sửa lỗi trong dự án sau. Inspect the buggy snippets below using your tools "
    "(search first, read in parallel), then propose a fix and the command to verify it.\n\n"
    "src/lib.rs:\n```rust\npub fn average(xs: &[i64]) -> i64 {\n    let sum: i64 = xs.iter().sum();\n"
    "    sum / xs.len() as i64 // panics on empty slice\n}\n```\n\n"
    "app/stats.py:\n```python\ndef median(xs):\n    xs.sort()\n    return xs[len(xs) / 2]  # TypeError\n```"
)


# --------------------------------------------------------------------------------------
# Drive layout & checkpoints
# --------------------------------------------------------------------------------------
def ensure_drive_layout(drive_root: Path | str) -> dict[str, Path]:
    """Create (idempotently) and return the ColabCoder Google Drive directory layout."""
    root = Path(drive_root).expanduser()
    layout: dict[str, Path] = {
        "root": root,
        "datasets": root / "datasets",
        "checkpoints": root / "checkpoints",
        "lora_adapter": root / "models" / "lora_adapter",
        "merged_4bit": root / "models" / "qwen38-27b-coder-4bit",
        "logs": root / "logs",
    }
    for path in layout.values():
        path.mkdir(parents=True, exist_ok=True)
    return layout


def find_latest_checkpoint(checkpoints_dir: Path | str) -> Path | None:
    """Return the ``checkpoint-<step>`` dir with the highest step that holds real state files."""
    base = Path(checkpoints_dir)
    if not base.is_dir():
        return None
    best_step = -1
    best_path: Path | None = None
    for child in base.iterdir():
        if not child.is_dir():
            continue
        match = _CHECKPOINT_RE.match(child.name)
        if not match:
            continue
        if not any((child / marker).is_file() for marker in _CHECKPOINT_MARKERS):
            continue
        step = int(match.group(1))
        if step > best_step:
            best_step, best_path = step, child
    return best_path


def inspect_checkpoint_geometry(checkpoint_dir: Path | None) -> dict[str, int] | None:
    """Read saved ``trainer_state.json`` geometry so cross-GPU resume (e.g. A100-40GB -> H100-80GB) aligns 1:1."""
    if checkpoint_dir is None:
        return None
    ts_path = Path(checkpoint_dir) / "trainer_state.json"
    if not ts_path.is_file():
        return None
    try:
        data = json.loads(ts_path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None
    max_steps = int(data.get("max_steps") or 0)
    train_batch_size = int(data.get("train_batch_size") or 0)
    num_train_epochs = int(round(float(data.get("num_train_epochs") or 0)))
    global_step = int(data.get("global_step") or 0)
    if max_steps <= 0:
        return None
    return {
        "global_step": global_step,
        "max_steps": max_steps,
        "train_batch_size": max(1, train_batch_size) if train_batch_size else 1,
        "num_train_epochs": max(1, num_train_epochs) if num_train_epochs else 2,
    }


# --------------------------------------------------------------------------------------
# Unsloth PEFT configuration
# --------------------------------------------------------------------------------------
def build_unsloth_peft_kwargs(config: TrainingRunConfig) -> dict[str, Any]:
    """LoRA kwargs for ``FastVisionModel.get_peft_model`` (Qwen3.8-27B is a unified VLM).

    Vision tower stays frozen: we only teach coding-agent behaviour to the language stack.
    """
    return {
        "finetune_vision_layers": False,
        "finetune_language_layers": True,
        "finetune_attention_modules": True,
        "finetune_mlp_modules": True,
        "r": config.lora_r,
        "lora_alpha": config.lora_alpha,
        "lora_dropout": 0,
        "bias": "none",
        "target_modules": "all-linear",
    }


# --------------------------------------------------------------------------------------
# ChatML rendering
# --------------------------------------------------------------------------------------
def _tool_call_payload(tc: ToolCallItem) -> dict[str, Any]:
    try:
        arguments: Any = json.loads(tc.function.arguments) if tc.function.arguments else {}
    except json.JSONDecodeError:
        arguments = tc.function.arguments
    return {"name": tc.function.name, "arguments": arguments}


def _render_tools_header(tools: list[dict[str, Any]]) -> str:
    lines = [
        "# Tools",
        "",
        "You may call one or more functions to assist with the user query.",
        "",
        "You are provided with function signatures within <tools></tools> XML tags:",
        "<tools>",
    ]
    lines.extend(json.dumps(tool, ensure_ascii=False) for tool in tools)
    lines.extend(
        [
            "</tools>",
            "",
            "For each function call, return a json object with function name and arguments "
            "within <tool_call></tool_call> XML tags:",
            "<tool_call>",
            '{"name": <function-name>, "arguments": <args-json-object>}',
            "</tool_call>",
        ]
    )
    return "\n".join(lines)


def _render_manual_chatml(record: TrajectoryRecord) -> str:
    messages = list(record.messages)
    if messages and messages[0].role == "system":
        system_text = messages[0].content or SYSTEM_PROMPT_CODER
        messages = messages[1:]
    else:
        system_text = SYSTEM_PROMPT_CODER
    if record.tools:
        system_text = f"{system_text}\n\n{_render_tools_header(record.tools)}"

    parts = [f"<|im_start|>system\n{system_text}<|im_end|>"]
    for msg in messages:
        formatted = format_message_with_think_tags(msg)
        if msg.role == "assistant":
            body = formatted["content"]
            for tc in msg.tool_calls or []:
                payload = json.dumps(_tool_call_payload(tc), ensure_ascii=False)
                body = f"{body}\n<tool_call>\n{payload}\n</tool_call>" if body else (
                    f"<tool_call>\n{payload}\n</tool_call>"
                )
            parts.append(f"<|im_start|>assistant\n{body}<|im_end|>")
        elif msg.role == "tool":
            parts.append(
                f"<|im_start|>tool\n<tool_response>\n{formatted['content']}\n</tool_response><|im_end|>"
            )
        else:
            parts.append(f"<|im_start|>{msg.role}\n{formatted['content']}<|im_end|>")
    return "\n".join(parts) + "\n"


def _prepare_messages_for_hf_chat_template(record: TrajectoryRecord) -> list[dict[str, Any]]:
    """Format messages for Hugging Face Jinja templates (Qwen3.5/3.8 require dict tool arguments)."""
    prepared: list[dict[str, Any]] = []
    for m in record.messages:
        item = format_message_with_think_tags(m)
        if item.get("tool_calls"):
            normalized_calls: list[dict[str, Any]] = []
            for tc in item["tool_calls"]:
                fn = dict(tc["function"])
                raw_args = fn.get("arguments", {})
                if isinstance(raw_args, str):
                    try:
                        parsed = json.loads(raw_args) if raw_args.strip() else {}
                        fn["arguments"] = parsed if isinstance(parsed, dict) else {"value": parsed}
                    except json.JSONDecodeError:
                        fn["arguments"] = {}
                normalized_calls.append({**tc, "function": fn})
            item["tool_calls"] = normalized_calls
        prepared.append(item)
    return prepared


def render_fallback_chatml(record: TrajectoryRecord, tokenizer: Any | None = None) -> str:
    """Render a trajectory as Qwen3.8 ChatML training text.

    With a Hugging Face ``tokenizer`` the official chat template is used (with dict-decoded
    ``tool_call.function.arguments`` for Qwen3.5/3.8 Jinja ``| items`` compatibility); otherwise
    (or on any Jinja template incompatibility) an equivalent ChatML string is rendered manually.
    """
    if tokenizer is not None:
        try:
            return tokenizer.apply_chat_template(
                _prepare_messages_for_hf_chat_template(record),
                tools=record.tools,
                tokenize=False,
                add_generation_prompt=False,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("tokenizer.apply_chat_template failed (%s); falling back to manual ChatML", exc)
    return _render_manual_chatml(record)


def validate_rendered_trajectory(record: TrajectoryRecord, rendered: str) -> list[str]:
    """Return a list of hard validation errors for one rendered trajectory (empty == valid)."""
    errors: list[str] = []
    rid = record.id
    if "<|im_start|>assistant" not in rendered:
        errors.append(f"{rid}: no assistant turn rendered")
    known_tools = {t.get("function", {}).get("name") for t in record.tools} or set()
    expected_calls = 0
    call_ids: set[str] = set()
    for idx, msg in enumerate(record.messages):
        if msg.role == "assistant" and msg.reasoning_content and msg.reasoning_content.strip():
            if msg.reasoning_content.strip() not in rendered or "<think>" not in rendered:
                errors.append(f"{rid}: message {idx} reasoning not rendered inside <think>")
        for tc in msg.tool_calls or []:
            expected_calls += 1
            call_ids.add(tc.id)
            try:
                tc.function.parsed_arguments()
            except (ValueError, json.JSONDecodeError) as exc:
                errors.append(f"{rid}: tool call {tc.id} has invalid JSON arguments ({exc})")
            if known_tools and tc.function.name not in known_tools:
                errors.append(f"{rid}: tool call {tc.id} uses undeclared tool {tc.function.name!r}")
        if msg.role == "tool" and msg.tool_call_id and msg.tool_call_id not in call_ids:
            errors.append(f"{rid}: tool response {msg.tool_call_id!r} has no preceding tool call")
    rendered_calls = rendered.count(_TOOL_CALL_BLOCK)
    if rendered_calls < expected_calls:
        errors.append(f"{rid}: expected {expected_calls} <tool_call> blocks, rendered {rendered_calls}")
    if record.has_parallel_tools and not _has_parallel_calls(record):
        errors.append(f"{rid}: flagged has_parallel_tools but no turn has >=2 tool calls")
    return errors


def _has_parallel_calls(record: TrajectoryRecord) -> bool:
    return any(m.role == "assistant" and len(m.tool_calls or []) >= 2 for m in record.messages)


# --------------------------------------------------------------------------------------
# Dataset loading (dataset_mixer or internal fallback)
# --------------------------------------------------------------------------------------
def _fallback_load_jsonl(jsonl_path: Path | str) -> list[TrajectoryRecord]:
    records: list[TrajectoryRecord] = []
    with Path(jsonl_path).open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(TrajectoryRecord.model_validate_json(line))
    return records


def load_trajectories(jsonl_path: Path | str) -> list[TrajectoryRecord]:
    """Load trajectories via ``dataset_mixer`` when merged, else the internal JSONL reader."""
    if _mixer_load_jsonl is not None:
        return list(_mixer_load_jsonl(jsonl_path))
    return _fallback_load_jsonl(jsonl_path)


def _stage_jsonl_to_local_tmp(dataset_path: Path) -> Path:
    """Copy large JSONL files from Google Drive FUSE mount to /tmp before streaming."""
    if "/content/drive/" not in dataset_path.as_posix():
        return dataset_path
    local_copy = Path(tempfile.gettempdir()) / f"colabcoder_{dataset_path.name}"
    if not local_copy.is_file() or local_copy.stat().st_size != dataset_path.stat().st_size:
        shutil.copy2(dataset_path, local_copy)
    return local_copy


def iter_filtered_trajectories(
    jsonl_path: Path | str,
    max_seq_length: int,
    limit: int | None = None,
) -> tuple[list[TrajectoryRecord], int, int]:
    """Stream JSONL trajectories within token budget with balanced stride sampling when capped."""
    src = Path(jsonl_path)
    total_nonempty = 0
    with src.open("r", encoding="utf-8") as fh:
        for raw in fh:
            if raw.strip():
                total_nonempty += 1

    stride = 1.0
    if limit is not None and limit > 0 and total_nonempty > limit:
        stride = total_nonempty / float(limit)

    loaded_count = 0
    dropped_over_len = 0
    kept: list[TrajectoryRecord] = []
    next_pick = 0.0

    with src.open("r", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line:
                continue
            idx = loaded_count
            loaded_count += 1
            if limit is not None and len(kept) >= limit:
                continue
            if stride > 1.0 and idx + 1e-9 < next_pick:
                continue
            rec = TrajectoryRecord.model_validate_json(line)
            if estimate_trajectory_tokens(rec) > max_seq_length:
                dropped_over_len += 1
                continue
            kept.append(rec)
            next_pick += stride
    return kept, loaded_count, dropped_over_len


_SNIPPETS: dict[str, tuple[str, str, str, str]] = {
    # language: (file, buggy line, fixed line, verify command)
    "python": ("app/stats.py", "return xs[len(xs) / 2]", "return xs[len(xs) // 2]", "pytest -q"),
    "rust": ("src/lib.rs", "sum / xs.len() as i64", "if xs.is_empty() { return 0; } sum / xs.len() as i64",
             "cargo test"),
    "cpp": ("src/buffer.cpp", "for (size_t i = 0; i <= n; ++i)", "for (size_t i = 0; i < n; ++i)",
            "g++ -std=c++20 -Wall -o /tmp/t src/buffer.cpp && /tmp/t"),
    "c": ("src/str.c", "char *out = malloc(strlen(s));", "char *out = malloc(strlen(s) + 1);",
          "gcc -Wall -Wextra -o /tmp/t src/str.c && /tmp/t"),
    "go": ("pkg/cache/cache.go", "c.items[k] = v", "c.mu.Lock(); defer c.mu.Unlock(); c.items[k] = v",
           "go test ./..."),
}


def _call(call_id: str, name: str, **arguments: Any) -> ToolCallItem:
    return ToolCallItem(id=call_id, function=ToolFunctionCall(name=name, arguments=json.dumps(arguments)))


def _synthetic_record(index: int, language: str) -> TrajectoryRecord:
    path, buggy, fixed, verify = _SNIPPETS[language]
    vi = index % 2 == 0
    task = (
        f"Sửa lỗi trong `{path}` và chạy test để xác nhận." if vi
        else f"Fix the bug in `{path}` and run the tests to confirm."
    )
    p = f"c{index}"
    messages = [
        ChatMessage(role="system", content=SYSTEM_PROMPT_CODER),
        ChatMessage(role="user", content=task),
        ChatMessage(
            role="assistant",
            reasoning_content=f"I should locate the failing code first. Search and list in parallel for {path}.",
            tool_calls=[
                _call(f"{p}_1", "grep_search", pattern=buggy.split("(")[0][:24], path="."),
                _call(f"{p}_2", "list_dir", path=str(Path(path).parent.as_posix()), max_depth=1),
            ],
        ),
        ChatMessage(role="tool", tool_call_id=f"{p}_1", name="grep_search", content=f"{path}:12: {buggy}"),
        ChatMessage(role="tool", tool_call_id=f"{p}_2", name="list_dir", content=Path(path).name),
        ChatMessage(
            role="assistant",
            reasoning_content="The match is on line 12. Read the surrounding lines before editing.",
            tool_calls=[_call(f"{p}_3", "read_file", path=path, start_line=1, end_line=30)],
        ),
        ChatMessage(role="tool", tool_call_id=f"{p}_3", name="read_file", content=f"12: {buggy}"),
        ChatMessage(
            role="assistant",
            reasoning_content="Apply a surgical edit, then verify with the test suite.",
            tool_calls=[_call(f"{p}_4", "edit_file", path=path, target=buggy, replacement=fixed)],
        ),
        ChatMessage(role="tool", tool_call_id=f"{p}_4", name="edit_file", content="Edit applied."),
        ChatMessage(role="assistant", tool_calls=[_call(f"{p}_5", "run_command", command=verify, timeout_sec=120)]),
        ChatMessage(
            role="tool", tool_call_id=f"{p}_5", name="run_command",
            content="error: 1 test failed (edge case: empty input)",
        ),
        ChatMessage(
            role="assistant",
            reasoning_content="One edge case still fails. Patch the empty-input path and re-run.",
            tool_calls=[_call(f"{p}_6", "run_command", command=verify, timeout_sec=120)],
        ),
        ChatMessage(role="tool", tool_call_id=f"{p}_6", name="run_command", content="All tests passed."),
        ChatMessage(
            role="assistant",
            content=(
                f"Đã sửa `{path}`: thay `{buggy}` bằng `{fixed}`; `{verify}` đã pass." if vi
                else f"Fixed `{path}`: replaced `{buggy}` with `{fixed}`; `{verify}` passes."
            ),
        ),
    ]
    return TrajectoryRecord(
        id=f"synthetic-{language}-{index:05d}",
        source="colab_coder.train_ultra.synthetic_fallback",
        language=language,
        license="Apache-2.0",
        task_prompt=task,
        has_parallel_tools=True,
        has_error_recovery=True,
        messages=messages,
        tools=list(CODING_AGENT_TOOLS),
    )


def generate_synthetic_trajectories(count: int) -> list[TrajectoryRecord]:
    """Deterministic multi-turn fallback trajectories covering every supported language."""
    langs = [lang for lang in SUPPORTED_LANGUAGES if lang in _SNIPPETS] or ["python"]
    return [_synthetic_record(i, langs[i % len(langs)]) for i in range(max(1, count))]


def _write_jsonl(records: list[TrajectoryRecord], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(rec.model_dump_json() + "\n")
    tmp.replace(path)
    return path


def _sample_budget(config: TrainingRunConfig) -> int:
    if config.run_mode == "full_train":
        return config.full_target_samples
    if config.run_mode == "smoke_test":
        return config.smoke_max_samples
    return 10


def _resolve_dataset(config: TrainingRunConfig, layout: dict[str, Path]) -> tuple[Path, str]:
    """Return (jsonl path, provenance) for the training mix, building it when needed."""
    if config.dataset_jsonl_path:
        candidate = Path(config.dataset_jsonl_path).expanduser()
        if candidate.is_file() and candidate.stat().st_size > 0:
            return candidate, "provided_jsonl"
        logger.warning("dataset_jsonl_path %s missing or empty; building a fresh mix", candidate)

    out_path = layout["datasets"] / f"{config.run_mode}_mix.jsonl"
    if _mixer_build_dataset is not None:
        dry = config.run_mode == "local_dry_run"
        try:
            built = _mixer_build_dataset(
                out_path,
                run_mode=config.run_mode,
                deepseek_api_key=None if dry else os.environ.get("DEEPSEEK_API_KEY") or None,
                max_tokens=config.max_seq_length,
                allow_network_datasets=not dry,
                target_samples=_sample_budget(config) if config.run_mode == "full_train" else None,
            )
            built_path = Path(built)
            if built_path.is_file() and built_path.stat().st_size > 0:
                return built_path, "dataset_mixer"
            logger.warning("dataset_mixer produced no records at %s", built_path)
        except Exception as exc:  # noqa: BLE001 - dry runs must never depend on the network
            if not dry:
                raise
            logger.warning("dataset_mixer failed in local_dry_run (%s); using synthetic fallback", exc)

    if config.run_mode == "full_train":
        raise RuntimeError(
            "full_train requires a real dataset: pass dataset_jsonl_path or merge colab_coder.dataset_mixer."
        )
    _write_jsonl(generate_synthetic_trajectories(_sample_budget(config)), out_path)
    return out_path, "synthetic_fallback"


# --------------------------------------------------------------------------------------
# Pipeline
# --------------------------------------------------------------------------------------
def _write_summary(layout: dict[str, Path], summary: dict[str, Any]) -> Path:
    path = layout["logs"] / RUN_SUMMARY_FILENAME
    summary["summary_path"] = str(path)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    tmp.replace(path)
    return path


def _dataset_stats(records: list[TrajectoryRecord]) -> dict[str, Any]:
    token_counts = [estimate_trajectory_tokens(r) for r in records]
    return {
        "sample_count": len(records),
        "languages": dict(sorted(Counter(r.language for r in records).items())),
        "parallel_tool_samples": sum(1 for r in records if _has_parallel_calls(r)),
        "error_recovery_samples": sum(1 for r in records if r.has_error_recovery),
        "max_estimated_tokens": max(token_counts, default=0),
    }


def _run_local_dry_run(
    config: TrainingRunConfig,
    layout: dict[str, Path],
    records: list[TrajectoryRecord],
    base_summary: dict[str, Any],
) -> dict[str, Any]:
    errors: list[str] = []
    think_samples = 0
    tool_call_blocks = 0
    preview = ""
    for rec in records:
        rendered = render_fallback_chatml(rec)
        errors.extend(validate_rendered_trajectory(rec, rendered))
        think_samples += int("<think>" in rendered)
        tool_call_blocks += rendered.count(_TOOL_CALL_BLOCK)
        if not preview:
            preview = rendered[:4000]
    if not records:
        errors.append("no trajectories left after max_seq_length filtering")

    resume = find_latest_checkpoint(layout["checkpoints"])
    summary = {
        **base_summary,
        "status": "dry_run_ok" if not errors else "dry_run_failed",
        **_dataset_stats(records),
        "think_samples": think_samples,
        "tool_call_blocks": tool_call_blocks,
        "validation_errors": errors[:200],
        "resume_checkpoint": str(resume) if resume else None,
        "peft_kwargs": build_unsloth_peft_kwargs(config),
        "chatml_preview": preview,
    }
    _write_summary(layout, summary)
    return summary


def _filter_supported_kwargs(target: Callable[..., Any], kwargs: dict[str, Any]) -> dict[str, Any]:
    """Drop kwargs that the installed TRL/Transformers version does not accept."""
    if dataclasses.is_dataclass(target):
        valid_fields = {f.name for f in dataclasses.fields(target) if f.init}
        return {k: v for k, v in kwargs.items() if k in valid_fields}
    try:
        params = inspect.signature(target).parameters
    except (TypeError, ValueError):
        return kwargs
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return kwargs
    return {k: v for k, v in kwargs.items() if k in params}


def build_sft_config_kwargs(config: TrainingRunConfig, output_dir: Path, bf16: bool) -> dict[str, Any]:
    """Keyword arguments for ``trl.SFTConfig`` per run mode."""
    smoke = config.run_mode == "smoke_test"
    return {
        "output_dir": str(output_dir),
        "per_device_train_batch_size": config.per_device_train_batch_size,
        "gradient_accumulation_steps": config.gradient_accumulation_steps,
        "learning_rate": config.learning_rate,
        "max_steps": config.smoke_max_steps if smoke else -1,
        "num_train_epochs": 1 if smoke else config.full_epochs,
        "save_steps": 20 if smoke else config.save_steps,
        "save_total_limit": 3,
        "logging_steps": 5,
        "optim": "adamw_8bit",
        "bf16": bf16,
        "fp16": not bf16,
        "warmup_steps": 5 if smoke else 30,
        "lr_scheduler_type": "cosine",
        "weight_decay": 0.01,
        "seed": 3407,
        "report_to": "none",
        "remove_unused_columns": False,
        "dataset_text_field": "",
        "dataset_kwargs": {"skip_prepare_dataset": True},
        "max_seq_length": config.max_seq_length,
        "max_length": config.max_seq_length,
        "packing": False,
    }


def make_text_only_collator(text_tokenizer: Any, max_seq_length: int) -> Callable[[list[dict[str, Any]]], dict[str, Any]]:
    """Build a text-only batch collator for VLM backbones (Qwen3.5/3.8 FastVisionModel) without images."""
    if getattr(text_tokenizer, "pad_token_id", None) is None and getattr(text_tokenizer, "eos_token", None) is not None:
        text_tokenizer.pad_token = text_tokenizer.eos_token

    def _collate(examples: list[dict[str, Any]]) -> dict[str, Any]:
        if examples and "input_ids" in examples[0] and "text" not in examples[0]:
            items = []
            for ex in examples:
                ids = list(ex["input_ids"])[:max_seq_length]
                row: dict[str, Any] = {"input_ids": ids}
                if "attention_mask" in ex:
                    row["attention_mask"] = list(ex["attention_mask"])[:max_seq_length]
                items.append(row)
            batch = dict(text_tokenizer.pad(items, padding=True, return_tensors="pt"))
        else:
            texts = [str(ex["text"]) for ex in examples]
            batch = dict(
                text_tokenizer(
                    texts,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=max_seq_length,
                )
            )
        labels = batch["input_ids"].clone()
        if "attention_mask" in batch:
            labels[batch["attention_mask"] == 0] = -100
        elif getattr(text_tokenizer, "pad_token_id", None) is not None:
            labels[labels == text_tokenizer.pad_token_id] = -100
        batch["labels"] = labels
        return batch

    return _collate


def _run_sanity_inference(model: Any, text_tokenizer: Any, fast_vision_model: Any) -> dict[str, Any]:
    started = time.time()
    try:
        fast_vision_model.for_inference(model)
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT_CODER},
            {"role": "user", "content": SANITY_CHECK_PROMPT},
        ]
        prompt = text_tokenizer.apply_chat_template(
            messages, tools=CODING_AGENT_TOOLS, tokenize=False, add_generation_prompt=True
        )
        inputs = text_tokenizer(prompt, return_tensors="pt").to(model.device)
        output_ids = model.generate(**inputs, max_new_tokens=768, temperature=0.6, top_p=0.95, do_sample=True)
        completion = text_tokenizer.decode(
            output_ids[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=False
        )
        return {
            "ok": True,
            "prompt": SANITY_CHECK_PROMPT,
            "completion": completion,
            "has_tool_call": "<tool_call>" in completion,
            "has_think": "<think>" in completion,
            "seconds": round(time.time() - started, 2),
        }
    except Exception as exc:  # noqa: BLE001 - sanity check must not lose a finished training run
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}", "seconds": round(time.time() - started, 2)}


def _export_serving_artifacts(
    config: TrainingRunConfig, layout: dict[str, Path], model: Any, tokenizer: Any
) -> dict[str, Any]:
    """Export merged 4-bit weights for vLLM; fall back to a base-4bit + LoRA manifest."""
    manifest: dict[str, Any] = {
        "served_model_name": config.served_model_name,
        "base_model": config.base_model,
        "lora_dir": str(layout["lora_adapter"]),
        "max_model_len": config.max_seq_length,
        "quantization": "bitsandbytes",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    try:
        model.save_pretrained_merged(str(layout["merged_4bit"]), tokenizer, save_method="merged_4bit_forced")
        manifest.update(strategy="merged_4bit", model_dir=str(layout["merged_4bit"]), use_lora=False)
    except Exception as exc:  # noqa: BLE001
        logger.warning("merged 4-bit export failed (%s); serving base-4bit + LoRA adapter", exc)
        manifest.update(
            strategy="base_4bit_plus_lora", model_dir=config.base_model, use_lora=True,
            merge_error=f"{type(exc).__name__}: {exc}",
        )
    path = layout["root"] / "models" / SERVING_MANIFEST_FILENAME
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    manifest["manifest_path"] = str(path)
    return manifest


def _run_gpu_training(
    config: TrainingRunConfig,
    layout: dict[str, Path],
    records: list[TrajectoryRecord],
    base_summary: dict[str, Any],
) -> dict[str, Any]:  # pragma: no cover - requires CUDA + Unsloth (Colab Ultra)
    # CRITICAL: Unsloth MUST be imported before trl/transformers/peft so its patches take effect!
    import unsloth  # noqa: F401
    from unsloth import FastVisionModel

    import torch
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer

    if not torch.cuda.is_available():
        raise RuntimeError(f"run_mode={config.run_mode!r} needs a CUDA GPU; use local_dry_run on CPU.")

    run_ckpt_dir = layout["checkpoints"] / config.run_mode
    run_ckpt_dir.mkdir(parents=True, exist_ok=True)
    resume = find_latest_checkpoint(run_ckpt_dir)
    resume_geom = inspect_checkpoint_geometry(resume)

    total_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    effective_seq_len = config.max_seq_length
    if total_vram_gb < 48.0 and effective_seq_len > 16384:
        logger.info(
            "Detected %.1f GB GPU (<48 GB); capping training max_seq_length from %d to 16384 to prevent OOM.",
            total_vram_gb,
            effective_seq_len,
        )
        effective_seq_len = 16384

    batch_updates: dict[str, Any] = {}
    if resume_geom is not None:
        # Lock batch size & sequence filter ceiling to match the checkpoint being resumed
        # even when switching mid-run from A100-40GB to H100-80GB / G4-96GB.
        saved_bs = resume_geom["train_batch_size"]
        total_eff_bs = max(1, config.per_device_train_batch_size * config.gradient_accumulation_steps)
        locked_grad_accum = max(1, total_eff_bs // saved_bs)
        saved_epochs = resume_geom["num_train_epochs"]
        target_steps = resume_geom["max_steps"]

        for cand_len in sorted({effective_seq_len, 16384, config.max_seq_length}):
            if total_vram_gb < 48.0 and cand_len > 16384:
                continue
            cand_recs = [r for r in records if estimate_trajectory_tokens(r) <= cand_len]
            steps_for_len = math.ceil(len(cand_recs) / float(saved_bs * locked_grad_accum)) * saved_epochs
            if steps_for_len == target_steps:
                effective_seq_len = cand_len
                break
        batch_updates.update(
            max_seq_length=effective_seq_len,
            per_device_train_batch_size=saved_bs,
            gradient_accumulation_steps=locked_grad_accum,
        )
        logger.info(
            "Resuming from %s across GPU (%.1f GB): locked batch=%d, grad_accum=%d, seq_len=%d (target max_steps=%d).",
            resume,
            total_vram_gb,
            saved_bs,
            locked_grad_accum,
            effective_seq_len,
            target_steps,
        )
    else:
        batch_updates["max_seq_length"] = effective_seq_len
        if config.per_device_train_batch_size == 1 and config.gradient_accumulation_steps == 8:
            if total_vram_gb >= 72.0:
                batch_updates.update(per_device_train_batch_size=4, gradient_accumulation_steps=2)
            elif total_vram_gb >= 48.0:
                batch_updates.update(per_device_train_batch_size=2, gradient_accumulation_steps=4)
    effective_config = config.model_copy(update=batch_updates)

    sample_cap = len(records) if resume_geom is not None else _sample_budget(effective_config)
    records = [r for r in records if estimate_trajectory_tokens(r) <= effective_seq_len][:sample_cap]
    stats_snapshot = _dataset_stats(records)

    model, tokenizer = FastVisionModel.from_pretrained(
        model_name=effective_config.base_model,
        max_seq_length=effective_seq_len,
        load_in_4bit=True,
        use_gradient_checkpointing="unsloth",
    )
    model = FastVisionModel.get_peft_model(model, **build_unsloth_peft_kwargs(effective_config))
    # VLM processors wrap a text tokenizer; text-only SFT uses the inner tokenizer.
    text_tokenizer = getattr(tokenizer, "tokenizer", tokenizer)

    # Stream rendered ChatML strings onto local SSD and load as memory-mapped Arrow dataset
    # so 500MB+ trajectories do not exhaust Colab System RAM alongside 27B weight buffers.
    from datasets import load_dataset

    rendered_cache = Path(tempfile.gettempdir()) / f"colabcoder_rendered_{config.run_mode}.jsonl"
    with rendered_cache.open("w", encoding="utf-8") as out_fh:
        for rec in records:
            txt = render_fallback_chatml(rec, tokenizer=text_tokenizer)
            out_fh.write(json.dumps({"text": txt}, ensure_ascii=False) + "\n")
    records.clear()
    gc.collect()

    train_dataset = load_dataset("json", data_files=str(rendered_cache), split="train")
    bf16 = bool(torch.cuda.is_bf16_supported())
    sft_args = SFTConfig(
        **_filter_supported_kwargs(SFTConfig, build_sft_config_kwargs(effective_config, run_ckpt_dir, bf16))
    )

    collator = make_text_only_collator(text_tokenizer, effective_seq_len)
    trainer_kwargs: dict[str, Any] = {
        "model": model,
        "train_dataset": train_dataset,
        "data_collator": collator,
        "args": sft_args,
    }
    trainer_params = inspect.signature(SFTTrainer.__init__).parameters
    trainer_kwargs["processing_class" if "processing_class" in trainer_params else "tokenizer"] = text_tokenizer
    FastVisionModel.for_training(model)
    trainer = SFTTrainer(**trainer_kwargs)
    started = time.time()
    train_output = trainer.train(resume_from_checkpoint=str(resume) if resume else None)

    model.save_pretrained(str(layout["lora_adapter"]))
    tokenizer.save_pretrained(str(layout["lora_adapter"]))
    serving = _export_serving_artifacts(config, layout, model, tokenizer) if config.run_mode == "full_train" else None

    summary = {
        **base_summary,
        "status": "trained",
        **stats_snapshot,
        "peft_kwargs": build_unsloth_peft_kwargs(config),
        "resumed_from": str(resume) if resume else None,
        "train_seconds": round(time.time() - started, 1),
        "train_metrics": dict(getattr(train_output, "metrics", {}) or {}),
        "global_step": getattr(train_output, "global_step", None),
        "lora_adapter_dir": str(layout["lora_adapter"]),
        "serving": serving,
        "gpu": torch.cuda.get_device_name(0),
        "peak_vram_gb": round(torch.cuda.max_memory_reserved() / 1024**3, 2),
        "sanity_check": _run_sanity_inference(model, text_tokenizer, FastVisionModel),
    }
    _write_summary(layout, summary)
    return summary


def run_training_pipeline(config: TrainingRunConfig) -> dict[str, Any]:
    """Run dataset preparation + (dry-run validation | Unsloth SFT) and return a summary dict."""
    layout = ensure_drive_layout(config.drive_root)
    dataset_path, provenance = _resolve_dataset(config, layout)
    local_dataset_path = _stage_jsonl_to_local_tmp(Path(dataset_path))
    cap = _sample_budget(config) if config.run_mode in ("smoke_test", "full_train") else None
    if config.run_mode == "full_train" and cap is not None:
        existing_geom = inspect_checkpoint_geometry(find_latest_checkpoint(layout["checkpoints"] / config.run_mode))
        if existing_geom is not None:
            min_needed = (existing_geom["max_steps"] // existing_geom["num_train_epochs"]) * (
                config.per_device_train_batch_size * config.gradient_accumulation_steps
            )
            if cap < min_needed:
                logger.info(
                    "Existing checkpoint requires >= %d samples (config had %d); removing cap to match full dataset.",
                    min_needed,
                    cap,
                )
                cap = None
    records, loaded_count, dropped_count = iter_filtered_trajectories(
        local_dataset_path,
        max_seq_length=config.max_seq_length,
        limit=cap,
    )

    base_summary: dict[str, Any] = {
        "run_mode": config.run_mode,
        "base_model": config.base_model,
        "served_model_name": config.served_model_name,
        "drive_root": str(layout["root"]),
        "dataset_path": str(dataset_path),
        "dataset_provenance": provenance,
        "dataset_mixer_available": HAS_DATASET_MIXER,
        "loaded_samples": loaded_count,
        "dropped_over_max_seq_length": dropped_count,
        "max_seq_length": config.max_seq_length,
        "auto_unassign_gpu": config.auto_unassign_gpu,
        "layout": {k: str(v) for k, v in layout.items()},
    }
    if config.run_mode == "local_dry_run":
        return _run_local_dry_run(config, layout, records, base_summary)
    if config.run_mode in ("smoke_test", "full_train"):
        return _run_gpu_training(config, layout, records, base_summary)
    raise ValueError(f"Unsupported run_mode: {config.run_mode!r}")


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------
def unassign_colab_runtime() -> bool:
    """Release the Colab GPU runtime if running inside Colab; return True if unassigned."""
    try:
        from google.colab import runtime  # type: ignore[import-not-found]
    except ImportError:
        return False
    runtime.unassign()
    return True


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m colab_coder.train_ultra", description=__doc__.splitlines()[0])
    parser.add_argument("--mode", choices=["local_dry_run", "smoke_test", "full_train"], default="local_dry_run")
    parser.add_argument("--drive-root", default=None, help="ColabCoder Drive root (default: Colab Drive path)")
    parser.add_argument("--dataset-jsonl", default="", help="Optional pre-built TrajectoryRecord JSONL")
    parser.add_argument("--max-seq-length", type=int, default=None)
    parser.add_argument(
        "--auto-unassign", action="store_true",
        help="Unassign the Colab GPU runtime after a GPU run finishes (success or failure)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = _parse_args(argv)
    mode: RunMode = args.mode
    overrides: dict[str, Any] = {"run_mode": mode, "dataset_jsonl_path": args.dataset_jsonl or ""}
    if args.drive_root:
        overrides["drive_root"] = args.drive_root
    if args.max_seq_length:
        overrides["max_seq_length"] = args.max_seq_length
    overrides["auto_unassign_gpu"] = bool(args.auto_unassign)
    config = TrainingRunConfig(**overrides)
    try:
        summary = run_training_pipeline(config)
    finally:
        if config.auto_unassign_gpu and mode != "local_dry_run":
            unassign_colab_runtime()
    printable = {k: v for k, v in summary.items() if k != "chatml_preview"}
    print(json.dumps(printable, indent=2, ensure_ascii=False, default=str))
    return 0 if summary.get("status") in ("dry_run_ok", "trained") else 1


if __name__ == "__main__":
    sys.exit(main())
