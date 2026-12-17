"""Offline contract tests for the teacher loop, data hygiene and aligned exports."""

from __future__ import annotations

import asyncio
import json
import sys
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from colab_coder import dataset_mixer, distill_deepseek
from colab_coder.dataset_mixer import (
    build_mixed_training_dataset,
    convert_record_to_qwen38_sft_row,
    load_trajectories_jsonl,
    normalize_oss_row_to_trajectory,
    save_trajectories_jsonl,
)
from colab_coder.distill_deepseek import (
    distill_trajectories_from_deepseek,
    generate_offline_seed_trajectories,
    is_deepseek_off_peak_utc,
)
from colab_coder.schema import (
    CODING_AGENT_TOOLS,
    DEEPSEEK_BASE_URL,
    DEEPSEEK_TEACHER_MODEL,
    MAX_SEQ_LENGTH_DEFAULT,
    OSS_AGENT_DATASETS,
    SUPPORTED_LANGUAGES,
    SYSTEM_PROMPT_CODER,
    TOOL_NAMES,
    estimate_trajectory_tokens,
)


@pytest.fixture(autouse=True)
def _offline(monkeypatch):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)


@pytest.mark.parametrize(
    ("timestamp", "expected"),
    [
        ("2026-12-14T00:59:59+00:00", False),
        ("2026-12-14T01:00:00+00:00", True),
        ("2026-12-14T02:30:00+00:00", True),
        ("2026-12-14T04:00:00+00:00", False),
        ("2026-12-14T06:00:00+00:00", True),
        ("2026-12-14T08:00:00+00:00", True),
        ("2026-12-14T10:00:00+00:00", False),
        ("2026-12-18T16:00:00+00:00", False),
        ("2026-12-19T14:00:00+00:00", True),
        ("2026-12-20T11:00:00+00:00", True),
        ("2026-12-19T01:00:00+07:00", False),  # Friday UTC
        ("2026-12-21T00:00:00+07:00", True),  # Sunday UTC
        ("2026-12-14T02:00:00", True),
    ],
)
def test_utc_windows(timestamp, expected):
    assert is_deepseek_off_peak_utc(datetime.fromisoformat(timestamp)) is expected


def test_offline_seed_workflows():
    records = generate_offline_seed_trajectories()
    assert (
        len(records) == len({r.id for r in records}) == len({r.task_prompt for r in records}) == 32
    )
    assert records == generate_offline_seed_trajectories(32)
    assert [r.language for r in records[:5]] == list(SUPPORTED_LANGUAGES)
    assert {r.task_prompt.isascii() for r in records} == {True, False}
    contracts = {t["function"]["name"]: t["function"]["parameters"] for t in CODING_AGENT_TOOLS}
    for record in records:
        assert record.source == "offline-seed" and record.license == "MIT"
        assert record.has_parallel_tools and record.has_error_recovery
        assert record.messages[0].role == "system"
        assert record.messages[0].content == SYSTEM_PROMPT_CODER
        assert record.messages[1].role == "user"
        assert record.messages[1].content == record.task_prompt
        turns = [m for m in record.messages if m.role == "assistant"]
        assert len(turns[0].tool_calls) >= 2
        assert turns[1].tool_calls[0].function.name == "edit_file"
        assert turns[2].tool_calls[0].function.name == "run_command"
        assert turns[-1].content and not turns[-1].tool_calls
        calls = [tc for m in turns for tc in m.tool_calls or ()]
        assert len({tc.id for tc in calls}) == len(calls)
        assert [tc.id for tc in calls] == [
            m.tool_call_id for m in record.messages if m.role == "tool"
        ]
        for tc in calls:
            fn = tc.function
            assert fn.name in TOOL_NAMES
            args = json.loads(fn.arguments)
            assert isinstance(args, dict)
            assert (
                set(contracts[fn.name]["required"])
                <= args.keys()
                <= contracts[fn.name]["properties"].keys()
            )
        runs = [m.content.lower() for m in record.messages if m.name == "run_command"]
        assert len(runs) == 2
        assert any(word in runs[0] for word in ("fail", "error", "panic"))
        assert any(word in runs[1] for word in ("pass", "succeed", "finished", "ok"))
        row = convert_record_to_qwen38_sft_row(record)
        assert set(row) == {"id", "source", "language", "license", "messages", "tools"}
        assert row["tools"] == CODING_AGENT_TOOLS
        for msg, formatted in zip(record.messages, row["messages"], strict=True):
            assert "reasoning_content" not in formatted
            if msg.tool_calls:
                assert msg.reasoning_content
                assert formatted["content"] == f"<think>\n{msg.reasoning_content}\n</think>"
        assert row["messages"][-1]["content"] == turns[-1].content


def test_sft_rejects_orphaned_missing_and_oversize_messages():
    record = generate_offline_seed_trajectories(1)[0]
    tool = record.messages.pop(3)
    with pytest.raises(ValueError, match="Missing tool"):
        convert_record_to_qwen38_sft_row(record)
    record.messages.insert(3, tool)
    record.messages.append(tool)
    with pytest.raises(ValueError, match="Unmatched tool"):
        convert_record_to_qwen38_sft_row(record)
    record.messages.pop()
    record.messages[1].content = "X" * (4 * MAX_SEQ_LENGTH_DEFAULT)
    with pytest.raises(ValueError, match="token"):
        convert_record_to_qwen38_sft_row(record)


def _client(create):
    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


def _response(**fields):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(**fields))])


@pytest.mark.asyncio
async def test_teacher_preserves_reasoning_pairs_tools_and_resumes(tmp_path):
    path = tmp_path / "nested" / "records.jsonl"
    seed = generate_offline_seed_trajectories(1)[0]
    turns = [m for m in seed.messages if m.role == "assistant"]
    responses = []
    for i, msg in enumerate(turns):
        calls = [
            SimpleNamespace(id=c.id, function=SimpleNamespace(**c.function.model_dump()))
            for c in msg.tool_calls or ()
        ]
        responses.append(
            _response(
                content=msg.content or None,
                tool_calls=calls,
                reasoning_content=None if i == 1 else msg.reasoning_content,
            )
        )
    create = AsyncMock(side_effect=responses)
    client = _client(create)
    records = await distill_trajectories_from_deepseek(
        path, 1, client=client, allow_offline_fallback=False
    )
    assert records == load_trajectories_jsonl(path)
    assert records[0].has_parallel_tools and records[0].has_error_recovery
    assert records[0].source == DEEPSEEK_TEACHER_MODEL
    assert create.await_count == 5
    for i, invocation in enumerate(create.await_args_list):
        kwargs = invocation.kwargs
        assert kwargs["model"] == DEEPSEEK_TEACHER_MODEL
        assert kwargs["tools"] == CODING_AGENT_TOOLS
        assert kwargs["extra_body"] == {"thinking": {"type": "enabled"}}
        history = kwargs["messages"]
        previous = [m for m in history if m["role"] == "assistant"]
        assert len(previous) == i
        for j, msg in enumerate(previous):
            assert msg["reasoning_content"] == ("" if j == 1 else turns[j].reasoning_content)
            assert msg["tool_calls"] == [c.model_dump() for c in turns[j].tool_calls]
            for call in msg["tool_calls"]:
                assert sum(m.get("tool_call_id") == call["id"] for m in history) == 1
    runs = [m["content"] for m in history if m.get("name") == "run_command"]
    assert "FAILED" in runs[0] and "4 passed" in runs[1]

    assert await distill_trajectories_from_deepseek(path, 1, client=client) == records
    assert create.await_count == 5
    create.side_effect = [_response(content="Updated Rust ownership.")]
    more = await distill_trajectories_from_deepseek(path, 2, client=client)
    assert more == load_trajectories_jsonl(path)
    assert more[:1] == records and more[1].language == "rust"
    assert create.await_count == 6
    assert (
        await distill_trajectories_from_deepseek(path, 1, allow_offline_fallback=False) == records
    )


@pytest.mark.asyncio
async def test_checkpoint_survives_failure_and_resumes_out_of_order(tmp_path):
    path = tmp_path / "resume.jsonl"
    first, _, third = generate_offline_seed_trajectories(3)
    ready = asyncio.Event()

    async def create(**kwargs):
        prompt = kwargs["messages"][1]["content"]
        if prompt == first.task_prompt:
            await asyncio.wait_for(ready.wait(), timeout=3)
            assert load_trajectories_jsonl(path)[0].language == "rust"
            raise RuntimeError("teacher unavailable")
        if prompt == third.task_prompt:
            # The second worker can only pick up its next task after persisting Rust.
            ready.set()
            await asyncio.Future()
        return _response(content="Done")

    with pytest.raises(RuntimeError, match="teacher unavailable"):
        await distill_trajectories_from_deepseek(path, 3, concurrency=2, client=_client(create))
    remaining = AsyncMock(return_value=_response(content="Retried"))
    records = await distill_trajectories_from_deepseek(path, 2, client=_client(remaining))
    remaining.assert_awaited_once()
    assert [r.language for r in records] == ["rust", "python"]
    assert records == load_trajectories_jsonl(path)


@pytest.mark.asyncio
async def test_resume_after_switching_generation_sources(tmp_path):
    path = tmp_path / "mixed.jsonl"
    await distill_trajectories_from_deepseek(path, 1)
    create = AsyncMock(return_value=_response(content="Done"))
    await distill_trajectories_from_deepseek(path, 2, client=_client(create))
    records = await distill_trajectories_from_deepseek(path, 3)
    assert [r.language for r in records] == ["python", "rust", "cpp"]
    assert [r.source for r in records] == ["offline-seed", DEEPSEEK_TEACHER_MODEL, "offline-seed"]
    assert load_trajectories_jsonl(path) == records


@pytest.mark.asyncio
async def test_key_lookup_and_owned_client_cleanup(tmp_path, monkeypatch):
    path = tmp_path / "teacher.jsonl"
    monkeypatch.setenv("DEEPSEEK_API_KEY", "  test-key  ")
    client = _client(AsyncMock(return_value=_response(content="Done")))
    client.close = AsyncMock()
    factory = Mock(return_value=client)
    monkeypatch.setattr(distill_deepseek, "AsyncOpenAI", factory)
    await distill_trajectories_from_deepseek(path, 1)
    factory.assert_called_once_with(api_key="test-key", base_url=DEEPSEEK_BASE_URL)
    client.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_offline_resume_skips_corrupt_lines_and_separates_truncated_tail(tmp_path):
    path = tmp_path / "checkpoints" / "records.jsonl"
    with pytest.raises(
        ValueError, match="DEEPSEEK_API_KEY is required when allow_offline_fallback=False"
    ):
        await distill_trajectories_from_deepseek(path, 1, allow_offline_fallback=False)
    expected = generate_offline_seed_trajectories(8)
    assert save_trajectories_jsonl(expected[:2], str(path)) == path
    with path.open("ab") as stream:
        stream.write(b'\n{}\n{"partial":"\xc3')
    assert await distill_trajectories_from_deepseek(path, 8) == expected
    assert load_trajectories_jsonl(str(path)) == expected
    before = path.read_bytes()
    assert await distill_trajectories_from_deepseek(path, 2) == expected[:2]
    assert path.read_bytes() == before


def _row(prompt="Fix an import in main.py"):
    return {
        "messages": [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": "Fixed."},
        ]
    }


@pytest.mark.parametrize(
    ("language", "expected"),
    [
        ("python", "python"),
        ("Rust", "rust"),
        ("Go", "go"),
        ("C++", "cpp"),
        ("cpp", "cpp"),
        ("C", "c"),
    ],
)
@pytest.mark.parametrize("field", ["messages", "conversations", "trajectory"])
def test_normalize_supported_languages_and_formats(language, expected, field):
    raw = {
        field: [{"from": "human", "value": "Repair the build."}, {"from": "gpt", "value": "Done."}],
        "language": language,
        "license": "apache-2.0",
    }
    record = normalize_oss_row_to_trajectory(raw, OSS_AGENT_DATASETS[0], 42)
    assert record.language == expected and record.license == "Apache-2.0"
    assert record.source == OSS_AGENT_DATASETS[0]
    assert record.task_prompt == "Repair the build."
    assert record.messages[0].content == SYSTEM_PROMPT_CODER
    assert [m.role for m in record.messages] == ["system", "user", "assistant"]
    limit = estimate_trajectory_tokens(record)
    assert normalize_oss_row_to_trajectory(raw, record.source, 42, limit) == record
    assert normalize_oss_row_to_trajectory(raw, record.source, 42, limit - 1) is None


@pytest.mark.parametrize(
    "extra",
    [
        {"license": "CC-BY-NC-4.0"},
        {"license": "non-commercial"},
        {"license": "LGPL-3.0"},
        {"license": "PROPRIETARY"},
        {"license": "MIT", "metadata": {"license": "GPL-2.0"}},
        {"license": "unknown"},
        {"language": "ruby"},
        {"language": "JavaScript"},
        {"messages": []},
        {"messages": "not JSON"},
        {"messages": [None]},
        {"messages": [{"role": "user", "content": "Python"}]},
        {"messages": [{"role": "system", "content": "Hello"}]},
        {"messages": [{"role": "assistant", "content": "Hello"}]},
        {
            "messages": [
                {"role": "user", "content": "Python"},
                {"role": "assistant", "tool_calls": [{}]},
            ]
        },
    ],
)
def test_normalize_rejects_bad_rows(extra):
    assert normalize_oss_row_to_trajectory(_row() | extra, OSS_AGENT_DATASETS[0], 0) is None


def test_normalize_structured_swe_smith_and_patch_language():
    messages = [
        {"role": "system", "content": "Project rules"},
        {"role": "user", "content": [{"type": "text", "text": "Fix this bug."}]},
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "test",
                    "function": {"name": "run_command", "arguments": {"command": "go test ./..."}},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "test", "content": "ok"},
        {"role": "assistant", "content": "Done"},
    ]
    row = {"messages": json.dumps(messages), "patch": "diff --git a/main.go b/main.go\n"}
    record = normalize_oss_row_to_trajectory(row, OSS_AGENT_DATASETS[1], 1)
    assert record.language == "go" and record.license == "MIT"
    assert record.messages[0].content == "Project rules"
    assert record.task_prompt == "Fix this bug."
    assert record.messages[2].tool_calls[0].function.parsed_arguments() == {
        "command": "go test ./..."
    }
    assert normalize_oss_row_to_trajectory(row, "unverified/source", 1) is None
    messages.pop(3)
    row["messages"] = messages
    assert normalize_oss_row_to_trajectory(row, OSS_AGENT_DATASETS[1], 1) is None


def _check_exports(path, count):
    records = load_trajectories_jsonl(path)
    assert (
        len(records)
        == len({r.id for r in records})
        == len({r.task_prompt for r in records})
        == count
    )
    sft = path.with_name(f"{path.stem}.qwen38_sft.jsonl")
    rows = [json.loads(line) for line in sft.read_text(encoding="utf-8").splitlines()]
    assert rows == [convert_record_to_qwen38_sft_row(r) for r in records]
    assert all(r["messages"][0]["role"] == "system" for r in rows)
    return records


@pytest.mark.parametrize(("mode", "count"), [("local_dry_run", 12), ("smoke_test", 160)])
def test_mix_offline_exports_and_repeatability(tmp_path, monkeypatch, mode, count):
    load = Mock(side_effect=AssertionError("Unexpected network access"))
    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=load))
    path = tmp_path / "new" / "coding.v1.jsonl"
    assert build_mixed_training_dataset(str(path), mode, allow_network_datasets=False) == path
    records = _check_exports(path, count)
    assert all(record.source == "offline-seed" for record in records)
    build_mixed_training_dataset(path, mode, allow_network_datasets=mode == "local_dry_run")
    assert _check_exports(path, count) == records
    load.assert_not_called()


@pytest.mark.asyncio
async def test_mix_in_running_loop_uses_requested_teacher_ratio(tmp_path, monkeypatch):
    teacher = AsyncMock(return_value=generate_offline_seed_trajectories(3))
    monkeypatch.setattr(dataset_mixer, "distill_trajectories_from_deepseek", teacher)
    path = build_mixed_training_dataset(
        tmp_path / "notebook.jsonl", "local_dry_run", deepseek_ratio=0.25
    )
    assert teacher.await_args.kwargs["target_count"] == 3
    _check_exports(path, 12)


def test_streams_mix_deduplicate_and_recover_from_partial_download(tmp_path, monkeypatch):
    def rows(dataset, *, split, streaming):
        assert streaming
        assert split == ("train" if dataset == OSS_AGENT_DATASETS[0] else "tool")
        yield _row("Repair package.rs")
        yield _row("Fix foo.py") | {"license": "CC-BY-NC-4.0"}
        yield _row("Repair ring.c" if split == "train" else "Repair cache.cpp")
        raise ConnectionError("network interrupted")

    load = Mock(side_effect=rows)
    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=load))
    path = build_mixed_training_dataset(tmp_path / "streamed.jsonl")
    records = _check_exports(path, 160)
    assert load.call_count == 2
    oss = [r for r in records if r.source in OSS_AGENT_DATASETS]
    assert len(oss) == 3
    assert {r.language for r in oss} == {"rust", "cpp", "c"}
    assert {r.source for r in oss} == set(OSS_AGENT_DATASETS)


def test_unavailable_datasets_and_restrictive_budget(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "datasets", None)
    path = build_mixed_training_dataset(tmp_path / "no-datasets.jsonl", deepseek_ratio=0)
    _check_exports(path, 160)
    path = build_mixed_training_dataset(tmp_path / "short.jsonl", "local_dry_run", max_tokens=2048)
    assert all(estimate_trajectory_tokens(r) <= 2048 for r in _check_exports(path, 12))
    with pytest.raises(ValueError, match="token budget"):
        build_mixed_training_dataset(tmp_path / "tiny.jsonl", "local_dry_run", max_tokens=1)
