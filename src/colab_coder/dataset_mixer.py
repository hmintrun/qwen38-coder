"""Normalize, validate and mix coding trajectories for Qwen3.8 SFT."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from itertools import zip_longest
from pathlib import Path
from typing import Any

from .distill_deepseek import (
    _read_records,
    _seed,
    distill_trajectories_from_deepseek,
    generate_offline_seed_trajectories,
)
from .schema import (
    MAX_SEQ_LENGTH_DEFAULT,
    OSS_AGENT_DATASETS,
    PERMISSIVE_LICENSES,
    SUPPORTED_LANGUAGES,
    SYSTEM_PROMPT_CODER,
    ChatMessage,
    RunMode,
    TrajectoryRecord,
    estimate_trajectory_tokens,
    format_message_with_think_tags,
)

_LOG = logging.getLogger(__name__)
_COUNTS = {"local_dry_run": 12, "smoke_test": 160, "full_train": 10_000}
_LICENSES = {name.casefold(): name for name in PERMISSIVE_LICENSES}
_ALIASES = {"c++": "cpp", "cxx": "cpp", "golang": "go", "py": "python", "rs": "rust"}
_EXTENSIONS = {
    "py": "python",
    "rs": "rust",
    "cpp": "cpp",
    "cc": "cpp",
    "cxx": "cpp",
    "hpp": "cpp",
    "c": "c",
    "go": "go",
}


def load_trajectories_jsonl(jsonl_path: Path | str) -> list[TrajectoryRecord]:
    """Load valid rows in file order, ignoring incomplete checkpoint lines."""
    return list(_read_records(Path(jsonl_path)))


def save_trajectories_jsonl(records: list[TrajectoryRecord], jsonl_path: Path | str) -> Path:
    path = Path(jsonl_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(record.model_dump_json() + "\n")
    return path


def _validate_calls(messages: list[ChatMessage]) -> None:
    pending: set[str] = set()
    for msg in messages:
        if msg.role == "tool":
            if msg.tool_call_id not in pending:
                raise ValueError(f"Unmatched tool response: {msg.tool_call_id}")
            pending.remove(msg.tool_call_id)
        elif pending:
            raise ValueError(f"Missing tool response for {sorted(pending)}")
        if msg.tool_calls and msg.role != "assistant":
            raise ValueError("Only assistant turns can issue tool calls")
        for call in msg.tool_calls or ():
            if not call.id.strip() or call.id in pending or not call.function.name.strip():
                raise ValueError("Missing or duplicate tool call identifier or name")
            call.function.parsed_arguments()
            pending.add(call.id)
    if pending:
        raise ValueError(f"Missing tool response for {sorted(pending)}")


def convert_record_to_qwen38_sft_row(record: TrajectoryRecord) -> dict[str, Any]:
    _validate_calls(record.messages)
    if estimate_trajectory_tokens(record) > MAX_SEQ_LENGTH_DEFAULT:
        raise ValueError(f"Trajectory {record.id} exceeds the {MAX_SEQ_LENGTH_DEFAULT} token limit")
    return {
        "id": record.id,
        "source": record.source,
        "language": record.language,
        "license": record.license,
        "messages": [format_message_with_think_tags(m) for m in record.messages],
        "tools": record.tools,
    }


def _license(row: dict[str, Any], metadata: dict[str, Any], dataset: str) -> str | None:
    # Check nested repository metadata even when a permissive top-level license exists.
    result = None
    for container in (row, metadata):
        for key in ("license", "repo_license"):
            value = container.get(key)
            if value is None or value == "":
                continue
            if not isinstance(value, str):
                return None
            value = value.strip().casefold()
            if any(banned in value for banned in ("nc", "non-commercial", "gpl", "proprietary")):
                return None
            if value not in _LICENSES:
                return None
            result = result or _LICENSES[value]
    return result or ("MIT" if dataset in OSS_AGENT_DATASETS else None)


def _language(
    row: dict[str, Any], metadata: dict[str, Any], messages: list[ChatMessage]
) -> str | None:
    for container in (row, metadata):
        for key in ("language", "lang", "programming_language"):
            value = container.get(key)
            if value:
                if not isinstance(value, str):
                    return None
                value = value.strip().lower()
                return _ALIASES.get(value, value)

    # Patch headers are stronger evidence than prose in a multilingual system prompt.
    for field in ("model_patch", "patch", "path", "file_path"):
        value = row.get(field)
        if isinstance(value, str):
            match = re.search(r"\.(py|rs|cpp|cc|cxx|hpp|c|go)\b", value.lower())
            if match:
                return _EXTENSIONS[match[1]]
    text = "\n".join(msg.content for msg in messages if msg.role in ("user", "assistant"))
    match = re.search(r"\.(py|rs|cpp|cc|cxx|hpp|c|go)\b", text.lower())
    if match:
        return _EXTENSIONS[match[1]]
    for language, pattern in (
        ("python", r"\b(python\d*|pytest|pytorch|fastapi)\b"),
        ("rust", r"\b(rust|cargo|rustc)\b"),
        ("cpp", r"\b(cpp|c\+\+|g\+\+|cmake)"),
        ("go", r"\b(golang|goroutines?|go (test|build|mod|code))\b"),
        ("c", r"\b(gcc|c99|c11|c17|c code|c language)\b"),
    ):
        if re.search(pattern, text, re.IGNORECASE):
            return language
    if re.search(r"\bGo\b", text):
        return "go"
    if re.search(r"\bC\b(?![+#])", text):
        return "c"
    return None


def _message(raw: dict[str, Any]) -> ChatMessage:
    if not isinstance(raw, dict):
        raise TypeError("Expected a chat message")
    role = raw.get("role") or raw.get("from")
    role = {
        "human": "user",
        "gpt": "assistant",
        "bot": "assistant",
        "observation": "tool",
        "function": "tool",
    }.get(role, role)
    content = raw.get("content", raw.get("value"))
    if isinstance(content, list):
        # SWE-smith stores a list of text blocks inside each JSON-encoded message.
        content = "\n".join(part if isinstance(part, str) else part["text"] for part in content)
    if content is None:
        content = ""
    if not isinstance(content, str):
        raise TypeError("Invalid message content")
    calls = raw.get("tool_calls") or []
    if isinstance(calls, str):
        calls = json.loads(calls)
    if not isinstance(calls, list):
        raise TypeError("Expected a list of tool calls")
    normalized = []
    for call in calls:
        function = call["function"]
        args = function["arguments"]
        if isinstance(args, dict):
            args = json.dumps(args, ensure_ascii=False)
        normalized.append({**call, "function": {**function, "arguments": args}})
    if not content.strip() and not normalized and role != "tool":
        raise ValueError("Empty message")
    return ChatMessage(
        role=role,
        content=content,
        reasoning_content=raw.get("reasoning_content") or raw.get("reasoning"),
        tool_calls=normalized or None,
        tool_call_id=raw.get("tool_call_id"),
        name=raw.get("name"),
    )


def normalize_oss_row_to_trajectory(
    raw_row: dict[str, Any],
    dataset_name: str,
    index: int,
    max_tokens: int = MAX_SEQ_LENGTH_DEFAULT,
) -> TrajectoryRecord | None:
    """Reject malformed, out-of-scope or over-budget rows without interrupting a stream."""
    if not isinstance(raw_row, dict):
        return None
    metadata = raw_row.get("metadata") or {}
    if not isinstance(metadata, dict):
        return None
    license_name = _license(raw_row, metadata, dataset_name)
    if not license_name:
        return None

    raw = raw_row.get("messages") or raw_row.get("conversations") or raw_row.get("trajectory")
    try:
        if isinstance(raw, str):
            raw = json.loads(raw)
        if not isinstance(raw, list) or not raw:
            return None
        messages = [_message(m) for m in raw]
        if messages[0].role != "system":
            messages.insert(0, ChatMessage(role="system", content=SYSTEM_PROMPT_CODER))
        if (
            len(messages) < 3
            or messages[1].role != "user"
            or any(m.role == "system" for m in messages[1:])
        ):
            return None
        if not any(m.role == "assistant" for m in messages):
            return None
        _validate_calls(messages)
        language = _language(raw_row, metadata, messages)
        if language not in SUPPORTED_LANGUAGES:
            return None
        identifier = (
            raw_row.get("trajectory_id") or raw_row.get("traj_id") or raw_row.get("id") or index
        )
        failed = recovered = False
        for msg in messages:
            if msg.role != "tool":
                continue
            if failed and re.search(
                r"\b(passed|ok|success|succeeded|finished)\b", msg.content, re.IGNORECASE
            ):
                recovered = True
                break
            if re.search(r"\b(error|failed|panic|traceback)\b", msg.content, re.IGNORECASE):
                failed = True
        record = TrajectoryRecord(
            id=f"{dataset_name}:{identifier}",
            source=dataset_name,
            language=language,
            license=license_name,
            task_prompt=messages[1].content,
            has_parallel_tools=any(len(m.tool_calls or ()) > 1 for m in messages),
            has_error_recovery=recovered,
            messages=messages,
        )
        return record if estimate_trajectory_tokens(record) <= max_tokens else None
    except (ValueError, KeyError, TypeError, IndexError, RecursionError):
        return None


def _stream_oss(dataset: str, limit: int, max_tokens: int) -> Iterator[TrajectoryRecord]:
    try:
        from datasets import load_dataset

        split = "tool" if dataset == "SWE-bench/SWE-smith-trajectories" else "train"
        rows = iter(load_dataset(dataset, split=split, streaming=True))
    except Exception as exc:  # noqa: BLE001 - optional backends have different network errors
        _LOG.warning("Cannot open %s (%s)", dataset, type(exc).__name__)
        return
    # Bound the work even for a stream of only duplicates or oversized traces.
    for index in range(limit):
        try:
            row = next(rows)
        except StopIteration:
            return
        except Exception as exc:  # noqa: BLE001 - downloads can also fail mid-stream
            _LOG.warning("Stopped reading %s (%s)", dataset, type(exc).__name__)
            return
        record = normalize_oss_row_to_trajectory(row, dataset, index, max_tokens)
        if record is not None:
            yield record


def _teacher_records(path: Path, count: int, key: str | None) -> list[TrajectoryRecord]:
    workers = 24 if count >= 200 else 8

    def run() -> list[TrajectoryRecord]:
        return asyncio.run(
            distill_trajectories_from_deepseek(
                path, target_count=count, api_key=key, concurrency=workers
            )
        )

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return run()
    # Notebook kernels already run a loop. Keep client creation and cleanup on one new loop.
    with ThreadPoolExecutor(max_workers=1) as executor:
        return executor.submit(run).result()


def build_mixed_training_dataset(
    output_jsonl: Path | str,
    run_mode: RunMode = "smoke_test",
    deepseek_api_key: str | None = None,
    deepseek_ratio: float = 0.4,
    max_tokens: int = MAX_SEQ_LENGTH_DEFAULT,
    allow_network_datasets: bool = True,
    target_samples: int | None = None,
) -> Path:
    """Build aligned raw and SFT files, keeping a separate resumable teacher checkpoint."""
    if run_mode not in _COUNTS:
        raise ValueError(f"Unknown run mode: {run_mode}")
    if not 0 <= deepseek_ratio <= 1 or max_tokens <= 0:
        raise ValueError("Expected a ratio in [0, 1] and a positive token budget")
    total = int(target_samples) if (target_samples is not None and target_samples > 0) else _COUNTS[run_mode]
    teacher_count = round(total * deepseek_ratio)
    path = Path(output_jsonl)
    budget = min(max_tokens, MAX_SEQ_LENGTH_DEFAULT)
    records: list[TrajectoryRecord] = []
    ids: set[str] = set()
    prompts: set[tuple[str, str]] = set()

    def include(record: TrajectoryRecord) -> None:
        key = (record.language, " ".join(record.task_prompt.casefold().split()))
        if record.id in ids or key in prompts or estimate_trajectory_tokens(record) > budget:
            return
        try:
            _validate_calls(record.messages)
        except ValueError:
            _LOG.warning("Skipping invalid tool history in %s", record.id)
            return
        ids.add(record.id)
        prompts.add(key)
        records.append(record)

    if teacher_count:
        # Supplying a key later must not turn an offline dry run into a teacher cache hit.
        keyed = deepseek_api_key or os.environ.get("DEEPSEEK_API_KEY", "").strip()
        suffix = "deepseek" if keyed else "offline-seed"
        checkpoint = path.with_name(f"{path.stem}.{suffix}.jsonl")
        for record in _teacher_records(checkpoint, teacher_count, deepseek_api_key):
            include(record)

    if run_mode != "local_dry_run" and allow_network_datasets and len(records) < total:
        streams = [
            _stream_oss(name, 10 * (total - len(records)), budget) for name in OSS_AGENT_DATASETS
        ]
        for group in zip_longest(*streams):
            for record in group:
                if record is not None and len(records) < total:
                    include(record)
            if len(records) == total:
                break

    if len(records) < total:
        # Start at zero so the same seed prefix is reused across modes. Deduplication
        # skips any examples already present in an offline teacher checkpoint.
        for record in generate_offline_seed_trajectories(total):
            include(record)
            if len(records) == total:
                break
        # Custom budgets may exclude only part of the cycle (for example Go at
        # 2,048 tokens). Try further distinct prompts, bounded by one complete
        # language/locale cycle per requested row, before declaring a shortfall.
        if len(records) < total and budget < MAX_SEQ_LENGTH_DEFAULT:
            for index in range(total, total * 2 * len(SUPPORTED_LANGUAGES)):
                include(_seed(index))
                if len(records) == total:
                    break
    if len(records) < total:
        raise ValueError(
            f"Only {len(records)} of {total} trajectories fit the {budget} token budget"
        )

    save_trajectories_jsonl(records, path)
    with path.with_name(f"{path.stem}.qwen38_sft.jsonl").open("w", encoding="utf-8") as stream:
        for record in records:
            row = convert_record_to_qwen38_sft_row(record)
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path
