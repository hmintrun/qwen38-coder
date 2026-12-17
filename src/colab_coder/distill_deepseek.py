"""Generate coding trajectories against a small, entirely simulated workspace."""

from __future__ import annotations

import asyncio
import json
import os
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from itertools import islice
from pathlib import Path
from typing import Any

from openai import AsyncOpenAI

from .schema import (
    CODING_AGENT_TOOLS,
    DEEPSEEK_BASE_URL,
    DEEPSEEK_TEACHER_MODEL,
    SUPPORTED_LANGUAGES,
    SYSTEM_PROMPT_CODER,
    ChatMessage,
    ToolCallItem,
    ToolFunctionCall,
    TrajectoryRecord,
)


def is_deepseek_off_peak_utc(dt: datetime | None = None) -> bool:
    """Treat a naive timestamp as UTC, independent of the host time zone."""
    dt = dt or datetime.now(UTC)
    utc = dt.astimezone(UTC) if dt.tzinfo else dt.replace(tzinfo=UTC)
    return utc.weekday() in (5, 6) or 1 <= utc.hour < 4 or 6 <= utc.hour < 10


@dataclass(frozen=True)
class _Task:
    language: str
    prompt: str
    path: str
    symbol: str
    code: str
    first_edit: tuple[str, str]
    correction: tuple[str, str]
    command: str
    failure: str
    success: str
    approach: str
    diagnosis: str
    summary: str


def _task(index: int) -> _Task:
    """Vary code, regression case and prompt together across seed batches."""
    batch, slot = divmod(index, len(SUPPORTED_LANGUAGES))
    language = SUPPORTED_LANGUAGES[slot]
    vi = index % 2 == 0
    domains = ("events", "metrics", "samples", "orders", "frames", "scores", "signals")
    size, domain = divmod(batch, len(domains))
    name = domains[domain]

    if language == "python":
        width = 16 + 8 * size
        path, symbol = f"models/{name}.py", f"mask_{name}"
        return _Task(
            language,
            (
                f"Sửa lỗi broadcast PyTorch trong {path}. Với x.shape=(2,7,{width}), "
                "padding.shape=(2,7), cần đặt các vị trí padding thành 0 và giữ nguyên gradient."
                if vi
                else f"Fix PyTorch broadcasting in {path} for x shaped (2,7,{width}) and a boolean "
                "padding mask shaped (2,7). Zero padded steps and preserve gradients elsewhere."
            ),
            path,
            symbol,
            f"def {symbol}(x, padding):\n"
            '    """True marks padding. The last dimension holds features."""\n'
            "    return x * padding\n",
            ("return x * padding", "return x * padding.unsqueeze(-1)"),
            ("return x * padding.unsqueeze(-1)", "return x.masked_fill(padding.unsqueeze(-1), 0)"),
            "pytest -q",
            f"FAILED tests/test_{name}.py::test_valid_step\n"
            "> assert out[0, 0, 0].item() == 1.0\nE assert 0.0 == 1.0\n1 failed, 3 passed",
            ".... [100%]\n4 passed in 0.42s",
            "The mask needs a singleton feature axis for broadcasting.",
            "The shape matches, but multiplication zeros valid steps. Fill only True positions.",
            "Đã sửa chiều và giá trị của mặt nạ. Cả 4 kiểm thử đều đạt."
            if vi
            else "The mask broadcasts across features and zeros only padding. All four tests pass.",
        )
    if language == "rust":
        path, symbol = f"src/{name}.rs", f"duplicate_{name}"
        return _Task(
            language,
            (
                f"Khắc phục E0502 ở {symbol} trong {path}. Sao chép chuỗi tại chỉ số {size} "
                "vào cuối Vec và trả về số byte, chỉ clone một lần."
                if vi
                else f"Fix E0502 in {path}. Append a copy of the string at index {size} and return "
                "its byte length. Keep the single clone and the None case."
            ),
            path,
            symbol,
            f"pub fn {symbol}(items: &mut Vec<String>) -> Option<usize> {{\n"
            f"    let item = items.get({size})?;\n"
            "    items.push(item.clone());\n    Some(item.len())\n}\n",
            (
                f"let item = items.get({size})?;\n    items.push(item.clone());",
                f"let item = items.get({size})?.clone();\n    items.push(item);",
            ),
            (
                "items.push(item);\n    Some(item.len())",
                "let bytes = item.len();\n    items.push(item);\n    Some(bytes)",
            ),
            "cargo check",
            f"error[E0382]: borrow of moved value: 'item'\n --> {path}:4:10\n"
            "3 |     items.push(item);\n  |                ---- value moved here\n"
            "4 |     Some(item.len())\n  |          ^^^^ value borrowed here after move",
            "Finished dev profile [unoptimized + debuginfo] target(s) in 0.12s",
            "An owned String ends the immutable borrow before the Vec can reallocate.",
            "push consumes the String. Save its length before the move to avoid another clone.",
            "Đã tính độ dài trước khi chuyển quyền sở hữu. cargo check thành công."
            if vi
            else "The copy moves into the vector after its length is saved. cargo check passes.",
        )
    if language == "cpp":
        path, symbol = f"src/{name}.cpp", f"{name.title()}Buffer"
        capacity = (size + 1) * 256
        return _Task(
            language,
            (
                f"{symbol} trong {path} làm rò rỉ mảng {capacity} phần tử. Dùng RAII C++20, "
                "giữ nguyên API data() và hỗ trợ move."
                if vi
                else f"Convert {symbol} in {path} to C++20 RAII. Its {capacity}-element array leaks. "
                "Keep the raw data() accessor and allow moves."
            ),
            path,
            symbol,
            f"#include <memory>\nclass {symbol} {{\n"
            f"    int* storage = new int[{capacity}]{{}};\n"
            "public:\n    int* data() noexcept { return storage; }\n};\n",
            (
                f"int* storage = new int[{capacity}]{{}};",
                f"std::unique_ptr<int[]> storage = std::make_unique<int[]>({capacity});",
            ),
            ("return storage;", "return storage.get();"),
            f"g++ -std=c++20 -Wall -fsyntax-only {path}",
            f"{path}:5:35: error: cannot convert 'std::unique_ptr<int []>' to 'int*' in return\n"
            "    5 |     int* data() noexcept { return storage; }\n      |                                   ^~~~~~~",
            "Compilation succeeded (exit code 0, no warnings).",
            "An array unique_ptr manages deletion and supports move construction.",
            "The accessor needs a borrowed pointer. get() leaves ownership in the buffer.",
            "Đã chuyển sang unique_ptr và giữ nguyên data(). Biên dịch không có cảnh báo."
            if vi
            else "The buffer owns its array and data() returns a borrowed pointer. Compilation passes.",
        )
    if language == "c":
        capacity = 2 * size + 7
        path, symbol = f"src/{name}.c", f"push_{name}"
        return _Task(
            language,
            (
                f"Sửa lỗi ghi quá cuối bộ đệm vòng C trong {path} sau khi pop rồi push. "
                f"Phải dùng được đủ {capacity} ô và giữ thứ tự FIFO."
                if vi
                else f"Fix the C ring buffer in {path}. A pop followed by a push can write past "
                f"the array. Preserve FIFO order and all {capacity} slots."
            ),
            path,
            symbol,
            f"#define CAP {capacity}\nstruct ring {{ int values[CAP], tail, count; }};\n"
            f"int {symbol}(struct ring *q, int value) {{\n"
            "    if (q->count == CAP) return 0;\n    q->values[q->tail++] = value;\n"
            "    ++q->count;\n    return 1;\n}\n",
            (
                "q->values[q->tail++] = value;",
                "q->values[q->tail] = value;\n    q->tail = (q->tail + 1) & (CAP - 1);",
            ),
            ("(q->tail + 1) & (CAP - 1)", "(q->tail + 1) % CAP"),
            f"gcc -Wall {path} tests/test_{name}.c -o test_ring && ./test_ring",
            f"test_ring: tests/test_{name}.c:19: test_wrap: Assertion 'q.tail == 1' failed.\n"
            "Aborted (exit code 134)",
            "PASS test_wrap\nPASS test_full\nPASS test_fifo\n3 tests passed",
            "Advance the tail separately from the write and wrap the result.",
            f"Bit masking only wraps powers of two. CAP is {capacity}, so use modulo.",
            "Đã sửa chỉ số đuôi bằng phép chia lấy dư. Cả 3 kiểm thử đều đạt."
            if vi
            else "The tail wraps modulo capacity. Wrap, full and FIFO checks pass.",
        )

    path, symbol = f"{name}/scale.go", f"Scale{name.title()}"
    factor = size + 2
    code = (
        f"package {name}\n\nfunc {symbol}(in []int) <-chan int {{\n"
        "\tout := make(chan int)\n\tfor _, v := range in {\n"
        f"\t\tgo func(n int) {{ out <- n * {factor} }}(v)\n\t}}\n\tclose(out)\n\treturn out\n}}\n"
    )
    waited = (
        code.replace("\n\nfunc", '\n\nimport "sync"\n\nfunc')
        .replace("for _,", "var wg sync.WaitGroup\n\twg.Add(len(in))\n\tfor _,")
        .replace("out <-", "defer wg.Done(); out <-")
        .replace("close(out)", "wg.Wait()\n\tclose(out)")
    )
    return _Task(
        language,
        (
            f"Sửa lỗi send on closed channel trong {path}. Hàm {symbol} nhân từng giá trị với "
            f"{factor}. Giữ kênh không có bộ đệm và đảm bảo mọi goroutine kết thúc."
            if vi
            else f"Fix the send/close race in {path}. {symbol} must emit each input times {factor} "
            "on an unbuffered channel and terminate cleanly."
        ),
        path,
        symbol,
        code,
        (code, waited),
        ("wg.Wait()\n\tclose(out)", "go func() { wg.Wait(); close(out) }()"),
        "go test -race ./...",
        f"panic: test timed out after 10m0s\n\ngoroutine 8 [sync.WaitGroup.Wait]:\n"
        f"{name}.{symbol}(...)\n\t{path}:12\ngoroutine 9 [chan send]:\n"
        f"{name}.{symbol}.func1(...)\n\t{path}:10\nFAIL\t{name}",
        f"ok  \t{name}\t1.015s",
        "A WaitGroup can coordinate closure after the final send.",
        "Waiting before returning blocks the receiver. Move the wait and close into a goroutine.",
        "Đã trả kênh ngay và chỉ đóng sau khi gửi xong. Kiểm thử race đã đạt."
        if vi
        else "The channel returns immediately and closes after all sends. Race tests pass.",
    )


class _Workspace:
    """Scripted tool responses. Never access host files or execute model commands."""

    def __init__(self, task: _Task):
        self.task = task
        self.files = {task.path: task.code}
        self.failed = False
        self.corrected = False
        self.recovered = False
        self.messages = [
            ChatMessage(role="system", content=SYSTEM_PROMPT_CODER),
            ChatMessage(role="user", content=task.prompt),
        ]

    def _respond(self, call: ToolCallItem) -> str:
        name = call.function.name
        try:
            args = call.function.parsed_arguments()
        except ValueError:
            return "Error: tool arguments must be a JSON object."
        path = str(args.get("path", self.task.path)).removeprefix("./")
        if name == "list_dir":
            return "\n".join(self.files)
        if name == "grep_search":
            pattern = str(args.get("pattern", ""))
            return (
                "\n".join(
                    f"{filename}:{n}:{line}"
                    for filename, code in self.files.items()
                    for n, line in enumerate(code.splitlines(), 1)
                    if pattern in line
                )
                or "No matches."
            )
        if name == "read_file":
            if path not in self.files:
                return f"File not found: {path}. Available: {', '.join(self.files)}"
            lines = self.files[path].splitlines(keepends=True)
            start, end = args.get("start_line", 1), args.get("end_line", len(lines))
            if not isinstance(start, int) or not isinstance(end, int) or not 1 <= start <= end:
                return "Error: invalid line range."
            return "".join(lines[start - 1 : end])
        if name in ("edit_file", "write_file"):
            if name == "edit_file":
                old, new = args.get("target"), args.get("replacement")
                if not isinstance(old, str) or not old or old not in self.files.get(path, ""):
                    return f"Error: target not found in {path}."
                if not isinstance(new, str):
                    return "Error: missing replacement."
                self.files[path] = self.files[path].replace(old, new, 1)
            else:
                content = args.get("content")
                if not isinstance(content, str):
                    return "Error: missing content."
                self.files[path] = content
            self.corrected = self.failed
            return f"Updated {path} successfully."
        if name == "run_command":
            if self.corrected:
                self.recovered = True
                return self.task.success
            self.failed = True
            return self.task.failure
        return f"Error: unsupported tool {name}."

    def respond(self, message: ChatMessage) -> None:
        self.messages.append(message)
        for call in message.tool_calls or ():
            self.messages.append(
                ChatMessage(
                    role="tool",
                    tool_call_id=call.id,
                    name=call.function.name,
                    content=self._respond(call),
                )
            )

    def record(self, index: int, source: str) -> TrajectoryRecord:
        return TrajectoryRecord(
            id=f"{source}-{index:06d}",
            source=source,
            language=self.task.language,
            license="MIT",
            task_prompt=self.task.prompt,
            has_parallel_tools=any(len(m.tool_calls or ()) >= 2 for m in self.messages),
            has_error_recovery=self.recovered,
            messages=self.messages,
        )


def _seed(index: int) -> TrajectoryRecord:
    task = _task(index)
    workspace = _Workspace(task)

    def call(name: str, **args: str) -> ToolCallItem:
        return ToolCallItem(
            id=f"call_{index}_{len(workspace.messages)}_{name}",
            function=ToolFunctionCall(name=name, arguments=json.dumps(args, ensure_ascii=False)),
        )

    def edit(change: tuple[str, str]) -> ToolCallItem:
        return call("edit_file", path=task.path, target=change[0], replacement=change[1])

    def turn(note: str, *calls: ToolCallItem) -> None:
        workspace.respond(
            ChatMessage(role="assistant", reasoning_content=note, tool_calls=list(calls))
        )

    turn(
        f"Locate {task.symbol} and check the implementation in {task.path}.",
        call("grep_search", pattern=task.symbol),
        call("read_file", path=task.path),
    )
    turn(task.approach, edit(task.first_edit))
    turn(f"Verify {task.symbol} with {task.command}.", call("run_command", command=task.command))
    turn(task.diagnosis, edit(task.correction), call("run_command", command=task.command))
    workspace.respond(ChatMessage(role="assistant", content=task.summary))
    return workspace.record(index, "offline-seed")


def generate_offline_seed_trajectories(count: int = 32) -> list[TrajectoryRecord]:
    return [_seed(i) for i in range(count)]


def _read_records(path: Path) -> Iterator[TrajectoryRecord]:
    """Skip invalid lines, including a partial UTF-8 sequence after an interrupted write."""
    with path.open("rb") as stream:
        for line in stream:
            try:
                yield TrajectoryRecord.model_validate_json(line)
            except ValueError:
                continue


def _append_records(path: Path, records: list[TrajectoryRecord]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as stream:
        # Never concatenate a valid record onto an unterminated line.
        if stream.tell():
            stream.seek(-1, os.SEEK_END)
            if stream.read(1) != b"\n":
                stream.write(b"\n")
        for record in records:
            stream.write(record.model_dump_json().encode("utf-8") + b"\n")


async def _distill_one(client: Any, index: int) -> TrajectoryRecord:
    workspace = _Workspace(_task(index))
    for _ in range(5):
        # Fresh snapshots keep the original reasoning (including "") on every
        # tool-calling assistant turn. Think tags belong only in the SFT export.
        history = [m.model_dump(exclude_none=True) for m in workspace.messages]
        response = await client.chat.completions.create(
            model=DEEPSEEK_TEACHER_MODEL,
            messages=history,
            tools=CODING_AGENT_TOOLS,
            extra_body={"thinking": {"type": "enabled"}},
        )
        msg = response.choices[0].message
        calls = [
            ToolCallItem.model_validate(item, from_attributes=True)
            for item in getattr(msg, "tool_calls", None) or ()
        ]
        workspace.respond(
            ChatMessage(
                role="assistant",
                content=getattr(msg, "content", None) or "",
                reasoning_content=getattr(msg, "reasoning_content", "") or "",
                tool_calls=calls or None,
            )
        )
        if not calls:
            break
    return workspace.record(index, DEEPSEEK_TEACHER_MODEL)


async def distill_trajectories_from_deepseek(
    output_jsonl: Path | str,
    target_count: int = 160,
    api_key: str | None = None,
    concurrency: int = 4,
    allow_offline_fallback: bool = True,
    client: Any | None = None,
) -> list[TrajectoryRecord]:
    """Append completed tasks in completion order, resuming even out-of-order checkpoints."""
    if target_count < 0 or concurrency < 1:
        raise ValueError("target_count must be nonnegative and concurrency must be positive")
    path = Path(output_jsonl)
    records = await asyncio.to_thread(list, _read_records(path)) if path.exists() else []
    if len(records) >= target_count:
        return records[:target_count]

    effective_key = api_key or os.environ.get("DEEPSEEK_API_KEY", "").strip()
    offline = client is None and not effective_key
    if offline and not allow_offline_fallback:
        raise ValueError("DEEPSEEK_API_KEY is required when allow_offline_fallback=False")

    remaining = target_count - len(records)
    # Task prompts stay stable if the caller switches between the teacher and
    # offline generation. Completion order can differ from the task index.
    completed = {r.task_prompt for r in records}

    if offline:
        seeds = await asyncio.to_thread(generate_offline_seed_trajectories, target_count)
        additions = [r for r in seeds if r.task_prompt not in completed][:remaining]
        await asyncio.to_thread(_append_records, path, additions)
        return records + additions

    pending = islice(
        (i for i in range(target_count) if _task(i).prompt not in completed), remaining
    )
    lock = asyncio.Lock()

    async def worker() -> None:
        for index in pending:
            record = await _distill_one(client, index)
            async with lock:
                await asyncio.to_thread(_append_records, path, [record])
                records.append(record)
                done_n = len(records)
                if done_n == target_count or done_n % 25 == 0:
                    print(f"[DeepSeek Distill] {done_n}/{target_count} trajectories saved -> {path.name}", flush=True)

    owns_client = client is None
    if owns_client:
        client = AsyncOpenAI(api_key=effective_key, base_url=DEEPSEEK_BASE_URL)
    workers = [asyncio.create_task(worker()) for _ in range(min(remaining, concurrency))]
    try:
        await asyncio.gather(*workers)
    finally:
        for worker_task in workers:
            worker_task.cancel()
        await asyncio.gather(*workers, return_exceptions=True)
        if owns_client:
            await client.close()
    return records
