"""Frozen shared schemas, tool contracts, and ChatML formatting helpers for ColabCoder."""

from __future__ import annotations

import json
import re
from typing import Any, Literal

from pydantic import BaseModel, Field

BASE_STUDENT_MODEL = "unsloth/Qwen3.8-27B"
SERVED_MODEL_NAME = "qwen38-coder"
DEEPSEEK_BASE_URL = "https://api.deepseek.com"
DEEPSEEK_TEACHER_MODEL = "deepseek-flash"
DRIVE_ROOT_DEFAULT = "/content/drive/MyDrive/ColabCoder"
MAX_SEQ_LENGTH_DEFAULT = 32768

SUPPORTED_LANGUAGES: tuple[str, ...] = ("python", "rust", "cpp", "c", "go")
PERMISSIVE_LICENSES: tuple[str, ...] = ("MIT", "Apache-2.0", "BSD-3-Clause", "BSD-2-Clause", "CC-BY-4.0")
OSS_AGENT_DATASETS: tuple[str, ...] = (
    "nvidia/SWE-Hero-openhands-trajectories",
    "SWE-bench/SWE-smith-trajectories",
)

TOOL_NAMES: tuple[str, ...] = (
    "grep_search",
    "list_dir",
    "read_file",
    "edit_file",
    "write_file",
    "run_command",
)

SYSTEM_PROMPT_CODER = (
    "You are Qwen3.8-Coder, an autonomous senior software engineering agent specializing in "
    "Python (AI, PyTorch, FastAPI, SQL, CLI) and high-performance systems programming "
    "(Rust, C, C++, Go). You understand both Vietnamese and English instructions natively.\n"
    "Operating rules:\n"
    "1. Search before reading: use `grep_search` and `list_dir` to locate exact symbols and files "
    "instead of dumping entire repositories into context.\n"
    "2. Parallel tool calling: bundle independent read/search calls (`grep_search`, `read_file`, `list_dir`) "
    "into a single turn whenever inspecting multiple files.\n"
    "3. Surgical edits: use `edit_file` with exact `target` and `replacement` blocks.\n"
    "4. Verify & self-correct: always run compilers, linters, or test suites via `run_command` "
    "(e.g., `pytest`, `ruff`, `cargo check`, `cargo test`, `g++ -std=c++20 -Wall`, `go test ./...`). "
    "If any error or traceback occurs, analyze the failure and patch until tests pass."
)

CODING_AGENT_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "grep_search",
            "description": "Search for a regex pattern or symbol across files in the workspace before reading full files.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {
                        "type": "string",
                        "description": "Regular expression or exact symbol to search for.",
                    },
                    "path": {
                        "type": "string",
                        "description": "Relative directory or file path to restrict the search (default '.').",
                    },
                    "include": {
                        "type": "string",
                        "description": "Optional glob filter such as '*.py', '*.rs', '*.cpp', '*.go'.",
                    },
                },
                "required": ["pattern"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_dir",
            "description": "List files and directories inside a relative workspace directory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Relative directory path to inspect (default '.').",
                    },
                    "max_depth": {
                        "type": "integer",
                        "description": "Maximum directory traversal depth (1 to 4).",
                    },
                },
                "required": ["path"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a bounded line range of a source file to preserve context window budget.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Relative path to the file.",
                    },
                    "start_line": {
                        "type": "integer",
                        "description": "1-indexed start line (inclusive).",
                    },
                    "end_line": {
                        "type": "integer",
                        "description": "1-indexed end line (inclusive).",
                    },
                },
                "required": ["path"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Replace an exact target code snippet in an existing file with a drop-in replacement.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Relative path to the file to modify.",
                    },
                    "target": {
                        "type": "string",
                        "description": "Exact existing text block including indentation.",
                    },
                    "replacement": {
                        "type": "string",
                        "description": "Complete replacement text block.",
                    },
                },
                "required": ["path", "target", "replacement"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create or overwrite a file with complete contents.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Relative path of the file to write.",
                    },
                    "content": {
                        "type": "string",
                        "description": "Full text content to write to the file.",
                    },
                },
                "required": ["path", "content"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_command",
            "description": "Execute a build, linter, or test command in the project workspace and capture stdout/stderr.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "Shell command to execute (e.g. 'pytest -q', 'cargo check', 'go test ./...').",
                    },
                    "timeout_sec": {
                        "type": "integer",
                        "description": "Timeout in seconds (default 60).",
                    },
                },
                "required": ["command"],
                "additionalProperties": False,
            },
        },
    },
]

RunMode = Literal["smoke_test", "full_train", "local_dry_run"]


class ToolFunctionCall(BaseModel):
    """OpenAI-compatible function call payload."""

    name: str
    arguments: str

    def parsed_arguments(self) -> dict[str, Any]:
        data = json.loads(self.arguments)
        if not isinstance(data, dict):
            raise ValueError(f"Tool arguments for {self.name} must decode to a JSON object.")
        return data


class ToolCallItem(BaseModel):
    """Single tool call item inside an assistant turn."""

    id: str
    type: Literal["function"] = "function"
    function: ToolFunctionCall


class ChatMessage(BaseModel):
    """Unified multi-turn message supporting reasoning_content and parallel tool_calls."""

    role: Literal["system", "user", "assistant", "tool"]
    content: str = ""
    reasoning_content: str | None = None
    tool_calls: list[ToolCallItem] | None = None
    tool_call_id: str | None = None
    name: str | None = None


class TrajectoryRecord(BaseModel):
    """Normalized multi-turn coding agent trajectory for Qwen3.8-27B SFT."""

    id: str
    source: str
    language: str
    license: str = "MIT"
    task_prompt: str
    has_parallel_tools: bool = False
    has_error_recovery: bool = False
    messages: list[ChatMessage]
    tools: list[dict[str, Any]] = Field(default_factory=lambda: list(CODING_AGENT_TOOLS))


class TrainingRunConfig(BaseModel):
    """Configuration contract for Colab Ultra training and local dry-run verification."""

    run_mode: RunMode = "smoke_test"
    base_model: str = BASE_STUDENT_MODEL
    served_model_name: str = SERVED_MODEL_NAME
    drive_root: str = DRIVE_ROOT_DEFAULT
    dataset_jsonl_path: str = ""
    max_seq_length: int = MAX_SEQ_LENGTH_DEFAULT
    lora_r: int = 32
    lora_alpha: int = 64
    learning_rate: float = 1.5e-4
    smoke_max_samples: int = 160
    smoke_max_steps: int = 60
    full_target_samples: int = 10000
    full_epochs: int = 2
    save_steps: int = 50
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 8
    auto_unassign_gpu: bool = True


_THINK_TAG_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


def format_message_with_think_tags(msg: ChatMessage) -> dict[str, Any]:
    """Convert a ChatMessage into a Qwen3.8 ChatML-ready dict preserving <think> and tool_calls."""
    content = msg.content or ""
    if msg.role == "assistant" and msg.reasoning_content:
        reasoning = msg.reasoning_content.strip()
        if reasoning and not _THINK_TAG_RE.search(content):
            if content:
                content = f"<think>\n{reasoning}\n</think>\n{content}"
            else:
                content = f"<think>\n{reasoning}\n</think>"

    out: dict[str, Any] = {
        "role": msg.role,
        "content": content,
    }
    if msg.tool_calls:
        out["tool_calls"] = [
            {
                "id": tc.id,
                "type": tc.type,
                "function": {
                    "name": tc.function.name,
                    "arguments": tc.function.arguments,
                },
            }
            for tc in msg.tool_calls
        ]
    if msg.role == "tool":
        if msg.tool_call_id:
            out["tool_call_id"] = msg.tool_call_id
        if msg.name:
            out["name"] = msg.name
    return out


def estimate_trajectory_tokens(record: TrajectoryRecord) -> int:
    """Fast deterministic token count heuristic (~3.5 chars/token + tool schema header)."""
    total_chars = len(json.dumps(record.tools, ensure_ascii=False))
    for m in record.messages:
        total_chars += len(m.content or "")
        total_chars += len(m.reasoning_content or "")
        if m.tool_calls:
            for tc in m.tool_calls:
                total_chars += len(tc.function.name) + len(tc.function.arguments) + 24
    return max(1, int(total_chars / 3.5) + 32 * len(record.messages))
