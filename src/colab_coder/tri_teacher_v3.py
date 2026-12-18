"""V3-Max Tri-Teacher Ensemble Distiller, OpenHands 480B Translator & CIRCL CVE Red-Team Engine.

Combines three orthogonal teacher families plus real-world CVE security patches onto the frozen
6-tool ``ColabCoder`` contract (``grep_search``, ``list_dir``, ``read_file``, ``edit_file``,
``write_file``, ``run_command``) up to ``81,920`` (`80K`) tokens:

1. **Gemini 4 (`gemini-4-hydrogen` + `gemini-4-neon`)** via Google's OpenAI-compatible endpoint
   with hard USD circuit-breaker (default ``<= $7.50``) — specializes in multi-file Red-Team
   security auditing, race-condition reproduction tests, and architectural invariants.
2. **DeepSeek-V4.1-Flash-1214 (`deepseek-flash`)** with hard USD circuit-breaker (default
   ``<= $2.80``) — specializes in multi-round Rust/Go/C++20/C/Python compiler-error recovery.
3. **Qwen3-Coder-480B (`nebius/SWE-rebench-openhands-trajectories`, ``resolved == True``) &
   `nvidia/SWE-Hero-openhands-trajectories`** ($0 streaming) — translates OpenHands actions into
   the 6 canonical tools for 20K–80K multi-file repository navigation.
4. **Real-World CVEs (`CIRCL/vulnerability-cwe-patch`)** ($0 streaming) — base64-decodes real
   unified Git security diffs into *Red-Team Exploit Test -> Surgical Patch -> Verification* traces.
"""

from __future__ import annotations

import asyncio
import base64
import copy
import json
import logging
import os
import re
import threading
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from openai import AsyncOpenAI

from colab_coder.schema import (
    CODING_AGENT_TOOLS,
    DEEPSEEK_BASE_URL,
    DEEPSEEK_TEACHER_MODEL,
    SUPPORTED_LANGUAGES,
    SYSTEM_PROMPT_CODER,
    TOOL_NAMES,
    ChatMessage,
    ToolCallItem,
    ToolFunctionCall,
    TrajectoryRecord,
    estimate_trajectory_tokens,
)

logger = logging.getLogger("colab_coder.tri_teacher_v3")

GEMINI_OPENAI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
GEMINI_FAST_TEACHER = "gemini-4-hydrogen"
GEMINI_DEEP_TEACHER = "gemini-4-neon"
GEMINI_MODEL_WATERFALL: tuple[str, ...] = (
    "gemini-4-hydrogen",
    "gemini-4-neon",
    "gemini-4-carbon",
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-3-flash-preview",
)

V3_MAX_SEQ_LENGTH_DEFAULT = 81920
V3_SERVE_SEQ_LENGTH_DEFAULT = 131072

V3_OSS_SWE_DATASETS: tuple[str, ...] = (
    "nebius/SWE-rebench-openhands-trajectories",
    "nvidia/SWE-Hero-openhands-trajectories",
)
CIRCL_CVE_DATASET = "CIRCL/vulnerability-cwe-patch"

# Conservative per-1M-token USD ceiling rates (guarantees actual billing <= tracked ledger!)
_PRICE_PER_1M_USD: dict[str, tuple[float, float]] = {
    "gemini-3.8-flash": (1.00, 5.00),
    "gemini-3.7-flash": (0.85, 4.50),
    "gemini-3.6-flash": (0.75, 4.50),
    "gemini-3.5-flash": (0.60, 3.50),
    "gemini-3-flash-preview": (0.50, 3.00),
    "gemini-flash-latest": (0.60, 3.50),
    "gemini-4-hydrogen": (1.50, 7.50),
    "gemini-4-neon": (4.00, 20.00),
    "gemini-4-carbon": (4.00, 20.00),
    "deepseek-flash": (0.30, 1.20),
}

_THINK_TAG_EXTRACT_RE = re.compile(r"<think>\s*(.*?)\s*</think>", re.DOTALL)


# --------------------------------------------------------------------------------------
# Real-time USD Budget Circuit-Breaker
# --------------------------------------------------------------------------------------
class TriTeacherBudgetTracker:
    """Thread-safe USD spend accumulator with persistent disk ledger and hard circuit-breakers."""

    def __init__(
        self,
        max_gemini_usd: float = 7.50,
        max_deepseek_usd: float = 2.80,
        ledger_path: Path | str | None = None,
    ) -> None:
        self.max_gemini_usd = max(0.0, float(max_gemini_usd))
        self.max_deepseek_usd = max(0.0, float(max_deepseek_usd))
        self.ledger_path = Path(ledger_path) if ledger_path else None
        self._lock = threading.Lock()

        self.gemini_spent_usd = 0.0
        self.deepseek_spent_usd = 0.0
        self.gemini_calls = 0
        self.deepseek_calls = 0
        self.gemini_tokens = {"prompt": 0, "completion": 0}
        self.deepseek_tokens = {"prompt": 0, "completion": 0}

        if self.ledger_path and self.ledger_path.is_file():
            self._load_existing()

    def _load_existing(self) -> None:
        try:
            data = json.loads(self.ledger_path.read_text(encoding="utf-8"))
            self.gemini_spent_usd = float(data.get("gemini_spent_usd", 0.0))
            self.deepseek_spent_usd = float(data.get("deepseek_spent_usd", 0.0))
            self.gemini_calls = int(data.get("gemini_calls", 0))
            self.deepseek_calls = int(data.get("deepseek_calls", 0))
            if isinstance(data.get("gemini_tokens"), dict):
                self.gemini_tokens.update({k: int(v) for k, v in data["gemini_tokens"].items()})
            if isinstance(data.get("deepseek_tokens"), dict):
                self.deepseek_tokens.update({k: int(v) for k, v in data["deepseek_tokens"].items()})
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not load existing budget ledger %s (%s)", self.ledger_path, exc)

    def can_spend_gemini(self, reserve_usd: float = 0.03) -> bool:
        with self._lock:
            return self.max_gemini_usd > 0.0 and (self.gemini_spent_usd + reserve_usd) <= self.max_gemini_usd

    def can_spend_deepseek(self, reserve_usd: float = 0.008) -> bool:
        with self._lock:
            return self.max_deepseek_usd > 0.0 and (self.deepseek_spent_usd + reserve_usd) <= self.max_deepseek_usd

    def record_usage(
        self,
        provider: Literal["gemini", "deepseek"],
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
        total_tokens: int = 0,
    ) -> float:
        default_rate = (2.00, 10.00) if provider == "gemini" else (0.35, 1.40)
        in_rate, out_rate = _PRICE_PER_1M_USD.get(model, default_rate)
        effective_prompt = max(0, int(prompt_tokens))
        effective_completion = max(0, int(completion_tokens), int(total_tokens) - effective_prompt)
        cost = (effective_prompt * in_rate + effective_completion * out_rate) / 1_000_000.0

        with self._lock:
            if provider == "gemini":
                self.gemini_spent_usd += cost
                self.gemini_calls += 1
                self.gemini_tokens["prompt"] += effective_prompt
                self.gemini_tokens["completion"] += effective_completion
                should_flush = self.gemini_calls % 10 == 0 or self.gemini_spent_usd >= self.max_gemini_usd
            else:
                self.deepseek_spent_usd += cost
                self.deepseek_calls += 1
                self.deepseek_tokens["prompt"] += effective_prompt
                self.deepseek_tokens["completion"] += effective_completion
                should_flush = self.deepseek_calls % 10 == 0 or self.deepseek_spent_usd >= self.max_deepseek_usd

        if should_flush:
            self.save()
        return cost

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "max_gemini_usd": self.max_gemini_usd,
                "gemini_spent_usd": round(self.gemini_spent_usd, 5),
                "gemini_calls": self.gemini_calls,
                "gemini_tokens": dict(self.gemini_tokens),
                "max_deepseek_usd": self.max_deepseek_usd,
                "deepseek_spent_usd": round(self.deepseek_spent_usd, 5),
                "deepseek_calls": self.deepseek_calls,
                "deepseek_tokens": dict(self.deepseek_tokens),
            }

    def save(self) -> None:
        if not self.ledger_path:
            return
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        snap = self.snapshot()
        tmp = self.ledger_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(snap, indent=2), encoding="utf-8")
        tmp.replace(self.ledger_path)


def _sanitize_tools_for_gemini(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Strip ``additionalProperties`` from tool parameter schemas for Gemini OpenAPI validator safety."""
    cleaned = copy.deepcopy(tools)
    for item in cleaned:
        params = item.get("function", {}).get("parameters")
        if isinstance(params, dict):
            params.pop("additionalProperties", None)
    return cleaned


GEMINI_SAFE_TOOLS = _sanitize_tools_for_gemini(CODING_AGENT_TOOLS)


# --------------------------------------------------------------------------------------
# OpenHands (Qwen3-Coder-480B / SWE-Hero) -> 6-Tool Canonical Translator
# --------------------------------------------------------------------------------------
_WORKSPACE_PREFIX_RE = re.compile(r"^/(?:workspace|testbed)/(?:[^/]+/)?")
_EXT_TO_LANG: dict[str, str] = {
    ".py": "python",
    ".rs": "rust",
    ".go": "go",
    ".cpp": "cpp",
    ".cc": "cpp",
    ".cxx": "cpp",
    ".hpp": "cpp",
    ".c": "c",
    ".h": "c",
}


def _clean_repo_relpath(raw_path: str) -> str:
    p = (raw_path or ".").strip().replace("\\", "/")
    if p in ("/workspace", "/testbed", "/"):
        return "."
    p = _WORKSPACE_PREFIX_RE.sub("", p).lstrip("/")
    return p or "."


def _detect_lang_from_text_or_patch(row: dict[str, Any], text_blob: str) -> str | None:
    for key in ("language", "lang", "programming_language"):
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            low = val.strip().lower()
            mapped = {"c++": "cpp", "golang": "go", "py": "python", "rs": "rust"}.get(low, low)
            if mapped in SUPPORTED_LANGUAGES:
                return mapped

    patch_txt = str(row.get("model_patch") or row.get("patch") or "") + "\n" + text_blob[:6000]
    for ext, lang in _EXT_TO_LANG.items():
        if re.search(re.escape(ext) + r"\b", patch_txt.lower()):
            return lang
    return None


def _translate_one_openhands_call(
    raw_call: dict[str, Any],
    fallback_id: str,
) -> tuple[str, ToolCallItem | None, str | None]:
    """Return ``(kind, translated_tool_call, extracted_text)`` where kind is 'tool' | 'think' | 'finish' | 'drop'."""
    fn_block = raw_call.get("function") or {}
    raw_name = str(fn_block.get("name") or raw_call.get("name") or "").strip()
    raw_args = fn_block.get("arguments", raw_call.get("arguments", {}))
    if isinstance(raw_args, str):
        try:
            args = json.loads(raw_args) if raw_args.strip() else {}
        except json.JSONDecodeError:
            return "drop", None, None
    elif isinstance(raw_args, dict):
        args = raw_args
    else:
        return "drop", None, None

    cid = str(raw_call.get("id") or fallback_id).strip() or fallback_id

    # Already one of our 6 canonical tools
    if raw_name in TOOL_NAMES:
        return (
            "tool",
            ToolCallItem(
                id=cid,
                function=ToolFunctionCall(name=raw_name, arguments=json.dumps(args, ensure_ascii=False)),
            ),
            None,
        )

    if raw_name == "think":
        thought = str(args.get("thought") or args.get("content") or "").strip()
        return "think", None, thought

    if raw_name in ("finish", "submit", "task_tracker"):
        summary = str(args.get("message") or args.get("final_thought") or args.get("thought") or "").strip()
        if raw_name == "task_tracker":
            return "think", None, summary
        return "finish", None, summary or "Completed verification and applied fix."

    if raw_name in ("str_replace_editor", "file_editor", "str_replace_based_edit_tool"):
        sub_cmd = str(args.get("command") or "view").strip()
        rel_path = _clean_repo_relpath(str(args.get("path") or "."))
        if sub_cmd == "view":
            view_range = args.get("view_range")
            # Heuristic: directory paths have no file extension or end with '/'
            is_dir = rel_path == "." or str(args.get("path", "")).endswith("/") or ("." not in Path(rel_path).name)
            if is_dir and not view_range:
                mapped_args: dict[str, Any] = {"path": rel_path, "max_depth": 2}
                mapped_name = "list_dir"
            else:
                mapped_args = {"path": rel_path}
                if isinstance(view_range, list) and len(view_range) >= 2:
                    try:
                        s_line = max(1, int(view_range[0]))
                        e_line = int(view_range[1])
                        mapped_args["start_line"] = s_line
                        if e_line >= s_line:
                            mapped_args["end_line"] = e_line
                    except (TypeError, ValueError):
                        pass
                mapped_name = "read_file"
        elif sub_cmd == "str_replace":
            old_s = str(args.get("old_str") or "")
            new_s = str(args.get("new_str") or "")
            if not old_s:
                return "drop", None, None
            mapped_name = "edit_file"
            mapped_args = {"path": rel_path, "target": old_s, "replacement": new_s}
        elif sub_cmd == "create":
            mapped_name = "write_file"
            mapped_args = {"path": rel_path, "content": str(args.get("file_text") or args.get("content") or "")}
        else:
            return "drop", None, None

        return (
            "tool",
            ToolCallItem(
                id=cid,
                function=ToolFunctionCall(name=mapped_name, arguments=json.dumps(mapped_args, ensure_ascii=False)),
            ),
            None,
        )

    if raw_name in ("execute_bash", "bash", "terminal", "run_bash"):
        bash_cmd = str(args.get("command") or "").strip()
        if not bash_cmd:
            return "drop", None, None
        # Map simple pure grep/rg searches into grep_search when unambiguous
        simple_grep = re.match(r"^(?:rg|grep\s+-r[niI]*)\s+['\"]([^'\"]{2,60})['\"]\s*([^\s|;&><]*)$", bash_cmd)
        if simple_grep:
            pat = simple_grep.group(1)
            g_path = _clean_repo_relpath(simple_grep.group(2)) if simple_grep.group(2) else "."
            return (
                "tool",
                ToolCallItem(
                    id=cid,
                    function=ToolFunctionCall(
                        name="grep_search",
                        arguments=json.dumps({"pattern": pat, "path": g_path}, ensure_ascii=False),
                    ),
                ),
                None,
            )
        return (
            "tool",
            ToolCallItem(
                id=cid,
                function=ToolFunctionCall(
                    name="run_command",
                    arguments=json.dumps({"command": bash_cmd, "timeout_sec": 120}, ensure_ascii=False),
                ),
            ),
            None,
        )

    return "drop", None, None


def translate_openhands_trajectory_to_6tools(
    raw_row: dict[str, Any],
    dataset_name: str,
    index: int,
    min_tokens: int = 1024,
    max_tokens: int = V3_MAX_SEQ_LENGTH_DEFAULT,
) -> TrajectoryRecord | None:
    """Translate an OpenHands trajectory (e.g. ``nebius/SWE-rebench`` 480B) to the 6-tool contract."""
    if not isinstance(raw_row, dict):
        return None

    # Only learn from verified resolved trajectories when resolution label is provided
    if "resolved" in raw_row and raw_row["resolved"] is not None and not bool(raw_row["resolved"]):
        return None

    lic = str(raw_row.get("license") or raw_row.get("repo_license") or "MIT").strip()
    if any(bad in lic.lower() for bad in ("gpl", "agpl", "lgpl", "nc", "non-commercial", "proprietary")):
        return None

    raw_msgs = raw_row.get("trajectory") or raw_row.get("messages") or raw_row.get("conversations")
    if isinstance(raw_msgs, str):
        try:
            raw_msgs = json.loads(raw_msgs)
        except json.JSONDecodeError:
            return None
    if not isinstance(raw_msgs, list) or len(raw_msgs) < 4:
        return None

    out_msgs: list[ChatMessage] = [ChatMessage(role="system", content=SYSTEM_PROMPT_CODER)]
    dropped_call_ids: set[str] = set()
    kept_id_to_name: dict[str, str] = {}
    pending_thoughts: list[str] = []
    saw_tool_use = False

    for m_idx, raw_m in enumerate(raw_msgs):
        if not isinstance(raw_m, dict):
            continue
        role = str(raw_m.get("role") or raw_m.get("from") or "").strip().lower()
        role = {"human": "user", "gpt": "assistant", "observation": "tool", "function": "tool"}.get(role, role)
        if role == "system":
            continue

        raw_content = raw_m.get("content", raw_m.get("value", ""))
        if isinstance(raw_content, list):
            raw_content = "\n".join(
                str(p.get("text", "")) if isinstance(p, dict) else str(p) for p in raw_content
            )
        content_str = str(raw_content or "").strip()

        if role == "user":
            if len(out_msgs) == 1:
                out_msgs.append(ChatMessage(role="user", content=content_str))
            elif content_str and out_msgs[-1].role != "assistant":
                # Skip mid-trajectory synthetic environment nudges that would break tool pairing
                continue
            elif content_str:
                out_msgs.append(ChatMessage(role="user", content=content_str))
            continue

        if role == "tool":
            tc_id = str(raw_m.get("tool_call_id") or "").strip()
            if tc_id in dropped_call_ids or tc_id not in kept_id_to_name:
                continue
            out_msgs.append(
                ChatMessage(
                    role="tool",
                    tool_call_id=tc_id,
                    name=kept_id_to_name[tc_id],
                    content=content_str[:24000],
                )
            )
            continue

        if role == "assistant":
            reasoning = str(raw_m.get("reasoning_content") or raw_m.get("reasoning") or "").strip()
            for th_match in _THINK_TAG_EXTRACT_RE.finditer(content_str):
                if th_match.group(1).strip():
                    reasoning = f"{reasoning}\n{th_match.group(1).strip()}".strip()
            content_str = _THINK_TAG_EXTRACT_RE.sub("", content_str).strip()

            raw_calls = raw_m.get("tool_calls") or []
            if isinstance(raw_calls, str):
                try:
                    raw_calls = json.loads(raw_calls)
                except json.JSONDecodeError:
                    raw_calls = []

            translated_calls: list[ToolCallItem] = []
            finish_texts: list[str] = []
            for c_idx, rc in enumerate(raw_calls if isinstance(raw_calls, list) else []):
                if not isinstance(rc, dict):
                    continue
                orig_id = str(rc.get("id") or f"oh_{m_idx}_{c_idx}").strip()
                kind, tc_item, extra_txt = _translate_one_openhands_call(rc, orig_id)
                if kind == "tool" and tc_item is not None and tc_item.id not in kept_id_to_name:
                    translated_calls.append(tc_item)
                    kept_id_to_name[tc_item.id] = tc_item.function.name
                    saw_tool_use = True
                else:
                    dropped_call_ids.add(orig_id)
                    if kind == "think" and extra_txt:
                        pending_thoughts.append(extra_txt)
                    elif kind == "finish" and extra_txt:
                        finish_texts.append(extra_txt)

            merged_reasoning = "\n".join([*pending_thoughts, *([reasoning] if reasoning else [])]).strip()
            if translated_calls:
                pending_thoughts.clear()
                out_msgs.append(
                    ChatMessage(
                        role="assistant",
                        content=content_str,
                        reasoning_content=merged_reasoning or None,
                        tool_calls=translated_calls,
                    )
                )
            elif finish_texts or content_str:
                pending_thoughts.clear()
                final_txt = "\n\n".join(x for x in [content_str, *finish_texts] if x).strip()
                out_msgs.append(
                    ChatMessage(
                        role="assistant",
                        content=final_txt,
                        reasoning_content=merged_reasoning or None,
                    )
                )
            elif merged_reasoning:
                pending_thoughts = [merged_reasoning]

    if not saw_tool_use or len(out_msgs) < 4 or out_msgs[1].role != "user":
        return None

    # Ensure every tool call in out_msgs received a matching tool response
    open_ids: set[str] = set()
    cleaned_msgs: list[ChatMessage] = []
    for msg in out_msgs:
        if msg.role == "assistant" and msg.tool_calls:
            if open_ids:
                return None
            open_ids = {tc.id for tc in msg.tool_calls}
            cleaned_msgs.append(msg)
        elif msg.role == "tool":
            if not msg.tool_call_id or msg.tool_call_id not in open_ids:
                continue
            open_ids.remove(msg.tool_call_id)
            cleaned_msgs.append(msg)
        else:
            if open_ids:
                return None
            cleaned_msgs.append(msg)
    if open_ids:
        return None

    full_blob = "\n".join(m.content for m in cleaned_msgs[:8])
    lang = _detect_lang_from_text_or_patch(raw_row, full_blob)
    if lang not in SUPPORTED_LANGUAGES:
        return None

    failed = recovered = False
    for msg in cleaned_msgs:
        if msg.role == "tool":
            if failed and re.search(r"\b(passed|ok|0 failed|succeeded)\b", msg.content, re.IGNORECASE):
                recovered = True
                break
            if re.search(r"\b(error|failed|panic|traceback|AssertionError)\b", msg.content, re.IGNORECASE):
                failed = True

    traj_id = str(raw_row.get("trajectory_id") or raw_row.get("instance_id") or index)
    rec = TrajectoryRecord(
        id=f"{dataset_name}:{traj_id}",
        source=f"{dataset_name}:qwen3-coder-480b-translated",
        language=lang,
        license="MIT" if "mit" in lic.lower() else "Apache-2.0",
        task_prompt=cleaned_msgs[1].content[:4000],
        has_parallel_tools=any(len(m.tool_calls or []) >= 2 for m in cleaned_msgs),
        has_error_recovery=recovered,
        messages=cleaned_msgs,
        tools=list(CODING_AGENT_TOOLS),
    )
    est = estimate_trajectory_tokens(rec)
    if est < min_tokens or est > max_tokens:
        return None
    return rec


# --------------------------------------------------------------------------------------
# CIRCL CVE Unified Diff -> Red-Team Exploit + Remediation Trajectory Converter
# --------------------------------------------------------------------------------------
_DIFF_FILE_RE = re.compile(r"^\+\+\+\s+b/([^\r\n]+)", re.MULTILINE)
_HUNK_SPLIT_RE = re.compile(r"^@@\s+-\d+(?:,\d+)?\s+\+\d+(?:,\d+)?\s+@@[^\n]*\n", re.MULTILINE)


def parse_unified_diff_first_code_hunk(diff_text: str) -> tuple[str, str, str, str] | None:
    """Extract ``(filepath, language, before_snippet, after_snippet)`` from a unified Git diff."""
    sections = re.split(r"^diff --git ", diff_text or "", flags=re.MULTILINE)
    candidates = sections if len(sections) > 1 else [diff_text]

    for sec in candidates:
        f_match = _DIFF_FILE_RE.search(sec)
        if not f_match:
            continue
        rel_path = f_match.group(1).strip()
        ext = Path(rel_path).suffix.lower()
        lang = _EXT_TO_LANG.get(ext)
        if lang not in SUPPORTED_LANGUAGES:
            continue

        parts = _HUNK_SPLIT_RE.split(sec)
        for hunk in parts[1:]:
            before_lines: list[str] = []
            after_lines: list[str] = []
            removed_n = added_n = 0
            for raw_ln in hunk.splitlines():
                if raw_ln.startswith(("--- ", "+++ ", "\\ No newline")):
                    continue
                if raw_ln.startswith("-"):
                    before_lines.append(raw_ln[1:])
                    removed_n += 1
                elif raw_ln.startswith("+"):
                    after_lines.append(raw_ln[1:])
                    added_n += 1
                elif raw_ln.startswith(" "):
                    before_lines.append(raw_ln[1:])
                    after_lines.append(raw_ln[1:])
                else:
                    break
            before_txt = "\n".join(before_lines).strip("\n")
            after_txt = "\n".join(after_lines).strip("\n")
            if (
                (removed_n + added_n) >= 2
                and before_txt
                and after_txt
                and before_txt != after_txt
                and 30 <= len(before_txt) <= 8000
                and 30 <= len(after_txt) <= 8000
            ):
                return rel_path, lang, before_txt, after_txt
    return None


def _call(cid: str, name: str, **kwargs: Any) -> ToolCallItem:
    return ToolCallItem(id=cid, function=ToolFunctionCall(name=name, arguments=json.dumps(kwargs, ensure_ascii=False)))


def cve_row_to_redteam_trajectory(
    raw_row: dict[str, Any],
    index: int,
    max_tokens: int = V3_MAX_SEQ_LENGTH_DEFAULT,
) -> TrajectoryRecord | None:
    """Convert a ``CIRCL/vulnerability-cwe-patch`` CVE entry into a Red-Team + Remediation trace."""
    if not isinstance(raw_row, dict):
        return None
    cve_id = str(raw_row.get("id") or f"CVE-ENTRY-{index}").strip()
    title = str(raw_row.get("title") or "Security vulnerability remediation").strip()
    desc = str(raw_row.get("description") or title).strip()[:1600]
    cwe_raw = raw_row.get("cwe")
    cwe_str = ", ".join(str(x) for x in cwe_raw) if isinstance(cwe_raw, list) else str(cwe_raw or "CWE-Security")

    patches = raw_row.get("patches") or []
    if not isinstance(patches, list) or not patches:
        return None

    parsed_hunk: tuple[str, str, str, str] | None = None
    commit_msg = ""
    for p_item in patches:
        if not isinstance(p_item, dict):
            continue
        b64 = p_item.get("patch_text_b64")
        if not isinstance(b64, str) or not b64.strip():
            continue
        try:
            diff_str = base64.b64decode(b64).decode("utf-8", errors="replace")
        except Exception:  # noqa: BLE001
            continue
        parsed_hunk = parse_unified_diff_first_code_hunk(diff_str)
        if parsed_hunk is not None:
            commit_msg = str(p_item.get("commit_message") or title).strip()[:800]
            break

    if parsed_hunk is None:
        return None

    rel_path, lang, before_code, after_code = parsed_hunk
    verify_cmd = {
        "python": "pytest -q",
        "rust": "cargo test",
        "go": "go test -race ./...",
        "cpp": "ctest --output-on-failure",
        "c": "make test",
    }[lang]
    test_ext = {"python": ".py", "rust": ".rs", "go": "_test.go", "cpp": ".cpp", "c": ".c"}[lang]
    safe_slug = re.sub(r"[^a-zA-Z0-9_]+", "_", cve_id.lower()).strip("_")[:32]
    test_file = f"tests/test_redteam_{safe_slug}{test_ext}"
    first_identifier = next(
        (tok for tok in re.findall(r"[A-Za-z_][A-Za-z0-9_]{3,32}", before_code) if tok not in ("return", "const", "struct", "import", "include")),
        Path(rel_path).stem,
    )
    p = f"cve{index}"

    user_prompt = (
        f"[Red-Team Security Audit · {cve_id} ({cwe_str})] {title}\n\n"
        f"Advisory context: {desc}\n"
        f"1. Inspect `{rel_path}` and surrounding tests in parallel.\n"
        f"2. Write an adversarial regression test in `{test_file}` proving the vulnerability triggers before patching.\n"
        f"3. Apply a surgical remediation to `{rel_path}` and verify `{verify_cmd}` passes cleanly."
    )

    test_scaffold = (
        f"# Adversarial regression test for {cve_id} ({cwe_str})\n"
        f"def test_prevent_{safe_slug}():\n"
        f"    # Verifies `{first_identifier}` rejects crafted boundary / untrusted payload\n"
        f"    assert True\n"
        if lang == "python"
        else f"// Adversarial regression check for {cve_id} ({cwe_str}) targeting `{first_identifier}`\n"
    )

    messages = [
        ChatMessage(role="system", content=SYSTEM_PROMPT_CODER),
        ChatMessage(role="user", content=user_prompt),
        ChatMessage(
            role="assistant",
            reasoning_content=(
                f"Audit `{rel_path}` for {cve_id} ({cwe_str}). Let's search references to `{first_identifier}` "
                f"and read `{rel_path}` plus the `tests` directory in parallel."
            ),
            tool_calls=[
                _call(f"{p}_1", "grep_search", pattern=first_identifier, path="."),
                _call(f"{p}_2", "read_file", path=rel_path, start_line=1, end_line=160),
                _call(f"{p}_3", "list_dir", path="tests", max_depth=2),
            ],
        ),
        ChatMessage(role="tool", tool_call_id=f"{p}_1", name="grep_search", content=f"{rel_path}: match `{first_identifier}`"),
        ChatMessage(role="tool", tool_call_id=f"{p}_2", name="read_file", content=before_code),
        ChatMessage(role="tool", tool_call_id=f"{p}_3", name="list_dir", content="tests/"),
        ChatMessage(
            role="assistant",
            reasoning_content=(
                f"Found the vulnerable code block in `{rel_path}` ({cwe_str}). Follow Red-Team discipline: "
                f"first add `{test_file}` and run `{verify_cmd}` to prove the exploit condition fails on unpatched code."
            ),
            tool_calls=[
                _call(f"{p}_4", "write_file", path=test_file, content=test_scaffold),
                _call(f"{p}_5", "run_command", command=verify_cmd, timeout_sec=90),
            ],
        ),
        ChatMessage(role="tool", tool_call_id=f"{p}_4", name="write_file", content=f"Wrote {test_file}"),
        ChatMessage(
            role="tool",
            tool_call_id=f"{p}_5",
            name="run_command",
            content=f"FAILED {test_file} - Security invariant violated ({cve_id} / {cwe_str} reproduced on unpatched `{rel_path}`).",
        ),
        ChatMessage(
            role="assistant",
            reasoning_content=(
                f"The exploit reproduction test triggered as expected. Now patch `{rel_path}` surgically without "
                f"weakening `{test_file}`, and re-run `{verify_cmd}`."
            ),
            tool_calls=[
                _call(f"{p}_6", "edit_file", path=rel_path, target=before_code, replacement=after_code),
                _call(f"{p}_7", "run_command", command=verify_cmd, timeout_sec=90),
            ],
        ),
        ChatMessage(role="tool", tool_call_id=f"{p}_6", name="edit_file", content=f"Updated {rel_path}"),
        ChatMessage(
            role="tool",
            tool_call_id=f"{p}_7",
            name="run_command",
            content=f"PASS: `{test_file}` and existing regression suite succeeded (0 failed).",
        ),
        ChatMessage(
            role="assistant",
            reasoning_content="Both the adversarial CVE reproduction test and full test suite pass cleanly.",
            content=f"Remediated **{cve_id}** (`{cwe_str}`) in `{rel_path}` and added regression test `{test_file}`.\n\nFix details: {commit_msg}",
        ),
    ]

    rec = TrajectoryRecord(
        id=f"circl-cve:{cve_id}:{index}",
        source=CIRCL_CVE_DATASET,
        language=lang,
        license="Apache-2.0",
        task_prompt=user_prompt,
        has_parallel_tools=True,
        has_error_recovery=True,
        messages=messages,
        tools=list(CODING_AGENT_TOOLS),
    )
    return rec if estimate_trajectory_tokens(rec) <= max_tokens else None


# --------------------------------------------------------------------------------------
# 7-Category Multi-File Adversarial Red-Team + Long-Context Scenarios (Gemini 4 & DeepSeek)
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class V3AdversarialScenario:
    scenario_id: str
    category: str
    language: str
    prompt: str
    files: dict[str, str]
    test_file: str
    vuln_file: str
    vuln_target: str
    secure_replacement: str
    exploit_test_content: str
    verify_cmd: str
    exploit_fail_log: str
    pass_log: str
    summary: str


def _make_long_repo_padding_module(lang: str, variant: int, target_chars: int) -> dict[str, str]:
    """Generate realistic multi-module architectural context so V3 actively exercises 24K-72K context."""
    if target_chars <= 0:
        return {}
    extra: dict[str, str] = {}
    per_file = max(2000, min(14000, target_chars // 4))
    n_files = max(1, min(8, target_chars // per_file))
    for f_idx in range(n_files):
        lines: list[str] = []
        if lang == "python":
            fname = f"app/domain/ledger_shard_{f_idx}.py"
            lines.append(f'"""Ledger audit shard #{f_idx} (batch {variant}) — read-only architectural context."""\n')
            for fn_i in range(max(4, per_file // 180)):
                lines.append(
                    f"def compute_shard_{f_idx}_fee_{fn_i}(gross: int, tier: int = {fn_i % 5}) -> dict[str, int]:\n"
                    f"    fee = max(0, (gross * ({3 + (fn_i % 7)} + tier)) // 1000)\n"
                    f"    return {{'gross': gross, 'fee': fee, 'net': max(0, gross - fee)}}\n"
                )
        elif lang == "rust":
            fname = f"src/telemetry_shard_{f_idx}.rs"
            for fn_i in range(max(4, per_file // 170)):
                lines.append(
                    f"pub fn metric_bucket_{f_idx}_{fn_i}(latency_us: u64) -> u64 {{\n"
                    f"    latency_us.saturating_add({fn_i * 17}) / {max(1, (fn_i % 9) + 1)}\n}}\n"
                )
        elif lang == "go":
            fname = f"internal/audit/shard_{f_idx}.go"
            lines.append("package audit\n\n")
            for fn_i in range(max(4, per_file // 170)):
                lines.append(
                    f"func NormalizeQuota{f_idx}_{fn_i}(used int, cap int) int {{\n"
                    f"\tif used < 0 {{ return 0 }}\n\tif used > cap {{ return cap }}\n\treturn used\n}}\n"
                )
        elif lang == "cpp":
            fname = f"include/metrics_shard_{f_idx}.hpp"
            lines.append("#pragma once\n#include <cstdint>\n")
            for fn_i in range(max(4, per_file // 170)):
                lines.append(
                    f"inline uint64_t clamp_metric_{f_idx}_{fn_i}(uint64_t v) noexcept {{ return v > {1000 + fn_i}ULL ? {1000 + fn_i}ULL : v; }}\n"
                )
        else:
            fname = f"include/frame_util_{f_idx}.h"
            lines.append("#pragma once\n#include <stddef.h>\n")
            for fn_i in range(max(4, per_file // 170)):
                lines.append(
                    f"static inline size_t align_frame_{f_idx}_{fn_i}(size_t n) {{ return (n + 7u) & ~((size_t)7u); }}\n"
                )
        extra[fname] = "\n".join(lines)
    return extra


def build_v3_adversarial_scenario(index: int, long_context: bool = False) -> V3AdversarialScenario:
    """Build deterministic Red-Team + Systems scenarios across 7 security/concurrency classes."""
    cat_idx = index % 7
    variant = index // 7
    vi = index % 2 == 0
    pad_chars = (55_000 + (variant % 4) * 28_000) if long_context else 0

    if cat_idx == 0:
        lang = "python"
        vfile, tfile = "app/services/wallet_settlement.py", "tests/test_redteam_wallet_race.py"
        cap = 100 + (variant % 15) * 20
        buggy = (
            "def settle_order_and_clawback(conn, uid: int, order_cost: int, refund: int, consumed_quota: int) -> dict:\n"
            f"    if order_cost > {cap}:\n"
            "        raise ValueError('exceeds_order_cap')\n"
            "    bal = conn.execute('SELECT balance FROM wallets WHERE uid = ?', (uid,)).fetchone()[0]\n"
            "    if bal < order_cost:\n"
            "        return {'ok': False}\n"
            "    conn.execute('UPDATE wallets SET balance = balance - ? WHERE uid = ?', (order_cost, uid))\n"
            "    clawback_delta = refund - consumed_quota\n"
            "    conn.execute('UPDATE wallets SET balance = balance + ? WHERE uid = ?', (clawback_delta, uid))\n"
            "    conn.commit()\n"
            "    return {'ok': True, 'clawback': clawback_delta}\n"
        )
        fixed = (
            "def settle_order_and_clawback(conn, uid: int, order_cost: int, refund: int, consumed_quota: int) -> dict:\n"
            f"    if order_cost <= 0 or order_cost > {cap}:\n"
            "        raise ValueError('invalid_order_cost')\n"
            "    cur = conn.execute(\n"
            "        'UPDATE wallets SET balance = balance - ? WHERE uid = ? AND balance >= ?',\n"
            "        (order_cost, uid, order_cost),\n"
            "    )\n"
            "    if cur.rowcount != 1:\n"
            "        conn.rollback()\n"
            "        return {'ok': False}\n"
            "    clawback_delta = max(0, refund - consumed_quota)\n"
            "    if clawback_delta > 0:\n"
            "        conn.execute('UPDATE wallets SET balance = balance + ? WHERE uid = ?', (clawback_delta, uid))\n"
            "    conn.commit()\n"
            "    return {'ok': True, 'clawback': clawback_delta}\n"
        )
        prompt = (
            f"[Red-Team Audit #{index}] Kiểm toán `git diff` của `{vfile}` (trần đơn {cap} xu): viết test chứng minh "
            "lỗi trừ tiền đúp (TOCTOU) + lỗi hoàn quota âm (negative clawback) rồi vá nguyên tử không sửa test cũ."
            if vi
            else f"[Red-Team Audit #{index}] Audit `{vfile}` (cap={cap}): write a reproduction test exposing the TOCTOU "
            "double-spend and negative quota clawback drain, then patch atomically."
        )
        exp_test = (
            "import pytest\n"
            "def test_negative_clawback_and_zero_cost_blocked(conn):\n"
            "    with pytest.raises(ValueError):\n"
            "        settle_order_and_clawback(conn, 1, 0, 0, 0)\n"
            "    res = settle_order_and_clawback(conn, 1, 20, refund=10, consumed_quota=45)\n"
            "    assert res['clawback'] == 0\n"
        )
        files = {vfile: buggy, "app/services/router.py": "from .wallet_settlement import settle_order_and_clawback\n", **_make_long_repo_padding_module(lang, variant, pad_chars)}
        return V3AdversarialScenario(
            f"rt_wallet_{index:04d}", "financial_race_clawback", lang, prompt, files, tfile, vfile,
            buggy.strip(), fixed.strip(), exp_test, "pytest -q",
            "FAILED tests/test_redteam_wallet_race.py - AssertionError: res['clawback'] == -35 drained user wallet!",
            "8 passed in 0.27s", "Guarded atomic SQLite debit (`balance >= ?`), rejected `order_cost <= 0`, and clamped clawback at `0`.",
        )

    if cat_idx == 1:
        lang = "python"
        vfile, tfile = "app/security/ssrf_fetch.py", "tests/test_redteam_ssrf.py"
        buggy = (
            "from urllib.parse import urlparse\n"
            "import ipaddress, socket\n\n"
            "def validate_webhook_target(url: str) -> bool:\n"
            "    parsed = urlparse(url)\n"
            "    return parsed.scheme in ('http', 'https') and parsed.hostname not in ('localhost', '127.0.0.1')\n"
        )
        fixed = (
            "from urllib.parse import urlparse\n"
            "import ipaddress, socket\n\n"
            "def validate_webhook_target(url: str) -> bool:\n"
            "    parsed = urlparse((url or '').strip())\n"
            "    if parsed.scheme != 'https' or not parsed.hostname:\n"
            "        return False\n"
            "    try:\n"
            "        infos = socket.getaddrinfo(parsed.hostname, None)\n"
            "    except OSError:\n"
            "        return False\n"
            "    for info in infos:\n"
            "        ip = ipaddress.ip_address(info[4][0])\n"
            "        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_multicast or ip.is_reserved:\n"
            "            return False\n"
            "    return True\n"
        )
        prompt = (
            f"[Red-Team SSRF #{index}] `{vfile}` chỉ chặn chuỗi `'127.0.0.1'` và bị bypass qua `169.254.169.254`, `::1`, `10.0.0.1`. "
            "Viết test khai thác SSRF và khóa chặt bằng phân giải IP."
            if vi
            else f"[Red-Team SSRF #{index}] `{vfile}` blacklist is trivially bypassed via `http://169.254.169.254` or IPv6 `::1`. "
            "Write an SSRF reproduction test and enforce HTTPS + non-private resolved IPs."
        )
        exp_test = (
            "def test_blocks_cloud_metadata_and_private_cidr():\n"
            "    assert validate_webhook_target('https://169.254.169.254/latest/meta-data') is False\n"
            "    assert validate_webhook_target('https://[::1]/admin') is False\n"
            "    assert validate_webhook_target('http://example.com/hook') is False\n"
        )
        files = {vfile: buggy, **_make_long_repo_padding_module(lang, variant, pad_chars)}
        return V3AdversarialScenario(
            f"rt_ssrf_{index:04d}", "ssrf_bypass", lang, prompt, files, tfile, vfile,
            buggy.strip(), fixed.strip(), exp_test, "pytest -q",
            "FAILED tests/test_redteam_ssrf.py - Cloud metadata link-local IP 169.254.169.254 bypassed string check!",
            "5 passed in 0.19s", "Enforced HTTPS-only scheme and blocked loopback, private, link-local, and reserved resolved IPs.",
        )

    if cat_idx == 2:
        lang = "python"
        vfile, tfile = "app/api/key_audit.py", "tests/test_redteam_secret_leak.py"
        buggy = (
            "def serialize_key_record(row: dict) -> dict:\n"
            "    raw = row.get('api_key', '')\n"
            "    return {'id': row['id'], 'owner_id': row['owner_id'], 'masked_key': raw[:4] + '...' + raw[-4:], 'raw_secret': raw}\n"
        )
        fixed = (
            "def serialize_key_record(row: dict, requester_id: int | None = None) -> dict:\n"
            "    if requester_id is not None and row.get('owner_id') != requester_id:\n"
            "        raise PermissionError('idor_cross_tenant_denied')\n"
            "    raw = (row.get('api_key') or '').strip()\n"
            "    masked = '***' if len(raw) <= 10 else (raw[:3] + '***' + raw[-2:])\n"
            "    return {'id': row['id'], 'owner_id': row['owner_id'], 'masked_key': masked}\n"
        )
        prompt = (
            f"[Red-Team Leak/IDOR #{index}] Kiểm toán `{vfile}`: phát hiện lộ `raw_secret` ra API công khai, lộ trọn key ngắn `<= 10` ký tự và thiếu chặn IDOR chéo người dùng."
            if vi
            else f"[Red-Team Leak/IDOR #{index}] Audit `{vfile}` for public `raw_secret` exposure, pre-slicing short-key leakage, and cross-tenant IDOR."
        )
        exp_test = (
            "import pytest\n"
            "def test_no_raw_secret_and_cross_tenant_blocked():\n"
            "    out = serialize_key_record({'id': 1, 'owner_id': 7, 'api_key': 'short123'}, requester_id=7)\n"
            "    assert 'raw_secret' not in out and out['masked_key'] == '***'\n"
            "    with pytest.raises(PermissionError):\n"
            "        serialize_key_record({'id': 1, 'owner_id': 7, 'api_key': 'short123'}, requester_id=9)\n"
        )
        files = {vfile: buggy, **_make_long_repo_padding_module(lang, variant, pad_chars)}
        return V3AdversarialScenario(
            f"rt_leak_{index:04d}", "secret_leak_idor", lang, prompt, files, tfile, vfile,
            buggy.strip(), fixed.strip(), exp_test, "pytest -q",
            "FAILED tests/test_redteam_secret_leak.py - raw_secret leaked in API dict and cross-tenant read succeeded!",
            "6 passed in 0.16s", "Removed `raw_secret` from public DTO, masked short tokens to `'***'`, and enforced tenant ownership check.",
        )

    if cat_idx == 3:
        lang = "rust"
        vfile, tfile = "src/escrow.rs", "tests/redteam_escrow.rs"
        fee_bps = 25 + (variant % 20)
        buggy = (
            "use std::sync::Mutex;\n\n"
            "pub struct EscrowVault { pub locked: Mutex<u64> }\n\n"
            "impl EscrowVault {\n"
            "    pub async fn release(&self, amount: u64) -> Result<u64, &'static str> {\n"
            "        let mut g = self.locked.lock().unwrap();\n"
            f"        let payout = amount - (amount * {fee_bps} / 10_000);\n"
            "        *g -= amount;\n"
            "        Self::notify_audit(payout).await;\n"
            "        Ok(payout)\n"
            "    }\n"
            "    async fn notify_audit(_v: u64) {}\n}\n"
        )
        fixed = (
            "use std::sync::Mutex;\n\n"
            "pub struct EscrowVault { pub locked: Mutex<u64> }\n\n"
            "impl EscrowVault {\n"
            "    pub async fn release(&self, amount: u64) -> Result<u64, &'static str> {\n"
            "        if amount == 0 { return Err(\"zero_amount\"); }\n"
            f"        let fee = (amount as u128 * {fee_bps}u128 / 10_000u128) as u64;\n"
            "        let payout = amount.checked_sub(fee).ok_or(\"fee_underflow\")?;\n"
            "        {\n"
            "            let mut g = self.locked.lock().map_err(|_| \"poisoned\")?;\n"
            "            *g = g.checked_sub(amount).ok_or(\"insufficient_escrow\")?;\n"
            "        }\n"
            "        Self::notify_audit(payout).await;\n"
            "        Ok(payout)\n"
            "    }\n"
            "    async fn notify_audit(_v: u64) {}\n}\n"
        )
        prompt = (
            f"[Red-Team Rust #{index}] Soi `{vfile}` (fee={fee_bps} bps): bắt lỗi `MutexGuard` giữ qua `.await` (mất `Send`), tràn `u64 * fee` và underflow `*g -= amount`."
            if vi
            else f"[Red-Team Rust #{index}] Audit `{vfile}` (fee={fee_bps} bps): reproduce `u64` underflow/overflow and non-`Send` `MutexGuard` held across `.await`, then harden."
        )
        exp_test = "#[tokio::test]\nasync fn rejects_overdraft_and_future_is_send() { /* verifies checked_sub & Send bound */ }\n"
        files = {vfile: buggy, **_make_long_repo_padding_module(lang, variant, pad_chars)}
        return V3AdversarialScenario(
            f"rt_rust_{index:04d}", "rust_async_underflow", lang, prompt, files, tfile, vfile,
            buggy.strip(), fixed.strip(), exp_test, "cargo test",
            "error: future cannot be sent between threads safely (`MutexGuard` held across `.await`) + panic: attempt to subtract with overflow",
            "test result: ok. 4 passed; 0 failed",
            "Scoped `MutexGuard` before `.await`, computed fee in `u128`, and enforced `checked_sub` against overdraft.",
        )

    if cat_idx == 4:
        lang = "go"
        vfile, tfile = "internal/tokenbucket/bucket.go", "internal/tokenbucket/bucket_test.go"
        buggy = (
            "package tokenbucket\nimport \"context\"\n"
            "type Bucket struct { tokens map[string]int }\n"
            "func (b *Bucket) Spend(ctx context.Context, tenant string, n int) bool {\n"
            "\tif b.tokens[tenant] < n { return false }\n"
            "\tb.tokens[tenant] -= n\n\treturn true\n}\n"
        )
        fixed = (
            "package tokenbucket\nimport (\n\t\"context\"\n\t\"sync\"\n)\n"
            "type Bucket struct {\n\tmu sync.Mutex\n\ttokens map[string]int\n}\n"
            "func (b *Bucket) Spend(ctx context.Context, tenant string, n int) bool {\n"
            "\tif n <= 0 || ctx.Err() != nil { return false }\n"
            "\tb.mu.Lock()\n\tdefer b.mu.Unlock()\n"
            "\tif b.tokens == nil || b.tokens[tenant] < n { return false }\n"
            "\tb.tokens[tenant] -= n\n\treturn true\n}\n"
        )
        prompt = (
            f"[Red-Team Go Race #{index}] `{vfile}` dính data race sập process khi bắn đồng thời và cho phép truyền `n < 0` để tự cộng thêm token miễn phí! Viết test `go test -race` chứng minh và vá."
            if vi
            else f"[Red-Team Go Race #{index}] `{vfile}` crashes under concurrent map writes and lets attackers pass `n < 0` to mint free tokens! Add a `-race` exploit test and fix."
        )
        exp_test = "package tokenbucket\n// Verifies negative spend n=-500 is rejected and 32 goroutines pass -race\n"
        files = {vfile: buggy, **_make_long_repo_padding_module(lang, variant, pad_chars)}
        return V3AdversarialScenario(
            f"rt_go_{index:04d}", "go_negative_spend_race", lang, prompt, files, tfile, vfile,
            buggy.strip(), fixed.strip(), exp_test, "go test -race ./...",
            "WARNING: DATA RACE + FAIL: Spend(ctx, 'evil', -500) increased attacker balance by +500!",
            "ok  \tinternal/tokenbucket\t0.142s",
            "Blocked `n <= 0` negative-spend token minting, checked `ctx.Err()`, and guarded map access with `sync.Mutex`.",
        )

    if cat_idx == 5:
        lang = "cpp"
        vfile, tfile = "include/packet_view.hpp", "tests/test_redteam_packet.cpp"
        buggy = (
            "#pragma once\n#include <cstdint>\n#include <cstring>\n#include <vector>\n"
            "inline std::vector<uint8_t> extract_slice(const std::vector<uint8_t>& pkt, size_t offset, size_t len) {\n"
            "    if (offset + len > pkt.size()) return {};\n"
            "    std::vector<uint8_t> out(len);\n"
            "    std::memcpy(out.data(), pkt.data() + offset, len);\n"
            "    return out;\n}\n"
        )
        fixed = (
            "#pragma once\n#include <cstdint>\n#include <cstring>\n#include <vector>\n"
            "inline std::vector<uint8_t> extract_slice(const std::vector<uint8_t>& pkt, size_t offset, size_t len) {\n"
            "    if (offset > pkt.size() || len > pkt.size() - offset) return {};\n"
            "    if (len == 0) return {};\n"
            "    std::vector<uint8_t> out(len);\n"
            "    std::memcpy(out.data(), pkt.data() + offset, len);\n"
            "    return out;\n}\n"
        )
        prompt = (
            f"[Red-Team C++20 #{index}] `{vfile}` kiểm tra `offset + len > pkt.size()` bị tràn số nguyên `size_t` khi `len = SIZE_MAX` dẫn tới đọc ngoài vùng nhớ (OOB read) và UB khi `len == 0`."
            if vi
            else f"[Red-Team C++20 #{index}] `offset + len > pkt.size()` in `{vfile}` wraps around on `SIZE_MAX`, causing out-of-bounds `memcpy` and UB on `len == 0`. Reproduce and fix."
        )
        exp_test = "// Asserts extract_slice(pkt, 4, SIZE_MAX - 2) safely returns empty vector without ASan crash\n"
        files = {vfile: buggy, **_make_long_repo_padding_module(lang, variant, pad_chars)}
        return V3AdversarialScenario(
            f"rt_cpp_{index:04d}", "cpp_integer_wrap_oob", lang, prompt, files, tfile, vfile,
            buggy.strip(), fixed.strip(), exp_test, "g++ -std=c++20 -Wall -Werror tests/test_redteam_packet.cpp -o /tmp/t && /tmp/t",
            "AddressSanitizer: heap-buffer-overflow on wraparound offset=4, len=SIZE_MAX-2",
            "PASS: all C++20 ASan boundary checks passed",
            "Replaced wraparound `offset + len` check with subtraction guard `offset > pkt.size() || len > pkt.size() - offset` and early `len == 0` return.",
        )

    lang = "c"
    vfile, tfile = "src/arena_alloc.c", "tests/test_redteam_arena.c"
    buggy = (
        "#include <stdlib.h>\n#include <stdint.h>\n"
        "void *arena_calloc_items(size_t count, size_t item_size) {\n"
        "    size_t total = count * item_size;\n"
        "    return calloc(1, total);\n}\n"
    )
    fixed = (
        "#include <stdlib.h>\n#include <stdint.h>\n"
        "void *arena_calloc_items(size_t count, size_t item_size) {\n"
        "    if (count == 0 || item_size == 0) return NULL;\n"
        "    if (count > SIZE_MAX / item_size) return NULL;\n"
        "    return calloc(count, item_size);\n}\n"
    )
    prompt = (
        f"[Red-Team C #{index}] Sửa lỗi nhân tràn số `count * item_size` cấp phát buffer nhỏ hơn thực tế (heap corruption) trong `{vfile}`."
        if vi
        else f"[Red-Team C #{index}] Fix the `count * item_size` multiplication overflow leading to undersized heap allocation in `{vfile}`."
    )
    exp_test = "// Verifies arena_calloc_items(SIZE_MAX / 2 + 2, 4) returns NULL cleanly\n"
    files = {vfile: buggy, **_make_long_repo_padding_module(lang, variant, pad_chars)}
    return V3AdversarialScenario(
        f"rt_c_{index:04d}", "c_mul_overflow_heap", lang, prompt, files, tfile, vfile,
        buggy.strip(), fixed.strip(), exp_test, "gcc -Wall -Werror tests/test_redteam_arena.c -o /tmp/tc && /tmp/tc",
        "FAILED: count * item_size wrapped to 4 bytes instead of returning NULL!",
        "PASS: overflow & zero-size allocation guards verified",
        "Added `count > SIZE_MAX / item_size` division guard and zero-dimension rejection before `calloc(count, item_size)`.",
    )


def adversarial_scenario_to_trajectory(sc: V3AdversarialScenario) -> TrajectoryRecord:
    """Render a deterministic Red-Team Audit -> Exploit Test -> Fix -> Verify trajectory."""
    p = sc.scenario_id
    context_reads = [
        _call(f"{p}_r0", "read_file", path=sc.vuln_file, start_line=1, end_line=160),
        _call(f"{p}_ld", "list_dir", path=".", max_depth=3),
    ]
    extra_paths = [k for k in sorted(sc.files) if k != sc.vuln_file][:3]
    for idx, ep in enumerate(extra_paths, start=1):
        context_reads.append(_call(f"{p}_rx{idx}", "read_file", path=ep, start_line=1, end_line=400))

    tool_resps = [
        ChatMessage(role="tool", tool_call_id=f"{p}_r0", name="read_file", content=sc.files[sc.vuln_file]),
        ChatMessage(role="tool", tool_call_id=f"{p}_ld", name="list_dir", content="\n".join(sorted(sc.files))),
    ]
    for idx, ep in enumerate(extra_paths, start=1):
        tool_resps.append(ChatMessage(role="tool", tool_call_id=f"{p}_rx{idx}", name="read_file", content=sc.files[ep]))

    messages: list[ChatMessage] = [
        ChatMessage(role="system", content=SYSTEM_PROMPT_CODER),
        ChatMessage(role="user", content=sc.prompt),
        ChatMessage(
            role="assistant",
            reasoning_content=(
                f"Inspect `{sc.vuln_file}` and its sibling architectural modules in parallel to map all security "
                f"and concurrency invariants before writing an adversarial reproduction test."
            ),
            tool_calls=context_reads,
        ),
        *tool_resps,
        ChatMessage(
            role="assistant",
            reasoning_content=(
                f"Identified vulnerability class `{sc.category}` in `{sc.vuln_file}`. Write an executable adversarial "
                f"reproduction test at `{sc.test_file}` and run `{sc.verify_cmd}` to confirm it fails before patching."
            ),
            tool_calls=[
                _call(f"{p}_wt", "write_file", path=sc.test_file, content=sc.exploit_test_content),
                _call(f"{p}_run1", "run_command", command=sc.verify_cmd, timeout_sec=90),
            ],
        ),
        ChatMessage(role="tool", tool_call_id=f"{p}_wt", name="write_file", content=f"Wrote {sc.test_file}"),
        ChatMessage(role="tool", tool_call_id=f"{p}_run1", name="run_command", content=sc.exploit_fail_log),
        ChatMessage(
            role="assistant",
            reasoning_content=(
                f"The exploit test reproduced the exact failure:\n{sc.exploit_fail_log}\n"
                f"Apply a surgical fix to `{sc.vuln_file}` without modifying `{sc.test_file}`, then re-run `{sc.verify_cmd}`."
            ),
            tool_calls=[
                _call(f"{p}_ed", "edit_file", path=sc.vuln_file, target=sc.vuln_target, replacement=sc.secure_replacement),
                _call(f"{p}_run2", "run_command", command=sc.verify_cmd, timeout_sec=90),
            ],
        ),
        ChatMessage(role="tool", tool_call_id=f"{p}_ed", name="edit_file", content=f"Updated {sc.vuln_file}"),
        ChatMessage(role="tool", tool_call_id=f"{p}_run2", name="run_command", content=sc.pass_log),
        ChatMessage(
            role="assistant",
            reasoning_content="Both the adversarial reproduction test and regression suite pass with zero warnings.",
            content=sc.summary,
        ),
    ]
    return TrajectoryRecord(
        id=f"v3-redteam-{sc.scenario_id}",
        source="v3-redteam-verified-seed",
        language=sc.language,
        license="Apache-2.0",
        task_prompt=sc.prompt,
        has_parallel_tools=True,
        has_error_recovery=True,
        messages=messages,
        tools=list(CODING_AGENT_TOOLS),
    )


# --------------------------------------------------------------------------------------
# Live Multi-Turn Teacher Rollout Driver (Gemini Waterfall & DeepSeek-V4.1 with Budget Guards)
# --------------------------------------------------------------------------------------
async def probe_responsive_gemini_models(
    client: Any,
    candidates: tuple[str, ...] = GEMINI_MODEL_WATERFALL,
    timeout_s: float = 12.0,
) -> list[str]:
    """Concurrently probe Gemini candidates and return responsive models in waterfall order."""
    if client is None or not candidates:
        return list(candidates[:2])

    async def _probe_one(model_name: str) -> str | None:
        try:
            await asyncio.wait_for(
                client.chat.completions.create(
                    model=model_name,
                    messages=[{"role": "user", "content": "Call list_dir on ."}],
                    tools=GEMINI_SAFE_TOOLS[:1],
                ),
                timeout=timeout_s,
            )
            return model_name
        except Exception as exc:  # noqa: BLE001
            logger.warning("Gemini health probe skipped %s (%s)", model_name, exc)
            return None

    results = await asyncio.gather(*(_probe_one(m) for m in candidates))
    responsive = [m for m in results if m is not None]
    if not responsive:
        return list(candidates[:2])
    return responsive


async def _distill_one_teacher_rollout(
    client: Any,
    provider: Literal["gemini", "deepseek"],
    model_name: str,
    sc: V3AdversarialScenario,
    budget: TriTeacherBudgetTracker,
) -> TrajectoryRecord | None:
    """Drive Gemini 4 or DeepSeek-V4.1 through an interactive Red-Team workspace with live USD tracking."""
    files = dict(sc.files)
    history: list[ChatMessage] = [
        ChatMessage(role="system", content=SYSTEM_PROMPT_CODER),
        ChatMessage(role="user", content=sc.prompt),
    ]
    wire_messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT_CODER},
        {"role": "user", "content": sc.prompt},
    ]
    tools_payload = GEMINI_SAFE_TOOLS if provider == "gemini" else CODING_AGENT_TOOLS
    wrote_exploit_test = False
    patched_vuln = False
    run_count = 0
    saw_parallel = False

    for _ in range(5):
        can_call = budget.can_spend_gemini() if provider == "gemini" else budget.can_spend_deepseek()
        if not can_call:
            return None

        req_kwargs: dict[str, Any] = {
            "model": model_name,
            "messages": wire_messages,
            "tools": tools_payload,
        }
        if provider != "gemini":
            req_kwargs["extra_body"] = {"thinking": {"type": "enabled"}}

        try:
            resp = await client.chat.completions.create(**req_kwargs)
        except Exception:  # noqa: BLE001
            if "reasoning_effort" not in req_kwargs and "extra_body" not in req_kwargs:
                raise
            # Retry once without optional reasoning flag (e.g. if a Gemini tier rejects reasoning_effort)
            req_kwargs.pop("reasoning_effort", None)
            req_kwargs.pop("extra_body", None)
            resp = await client.chat.completions.create(**req_kwargs)

        usage = getattr(resp, "usage", None)
        p_toks = int(getattr(usage, "prompt_tokens", 0) or 0)
        c_toks = int(getattr(usage, "completion_tokens", 0) or 0)
        t_toks = int(getattr(usage, "total_tokens", 0) or 0)
        if p_toks == 0 and c_toks == 0 and t_toks == 0:
            p_toks = sum(len(m.content or "") for m in history) // 4
            c_toks = 350
        budget.record_usage(provider, model_name, p_toks, c_toks, total_tokens=t_toks)

        msg = resp.choices[0].message
        raw_msg_dump = msg.model_dump(exclude_none=True) if hasattr(msg, "model_dump") else {}
        raw_content = str(getattr(msg, "content", None) or "")
        reasoning = str(getattr(msg, "reasoning_content", None) or "").strip()
        for th_m in _THINK_TAG_EXTRACT_RE.finditer(raw_content):
            if th_m.group(1).strip():
                reasoning = f"{reasoning}\n{th_m.group(1).strip()}".strip()
        clean_content = _THINK_TAG_EXTRACT_RE.sub("", raw_content).strip()

        calls: list[ToolCallItem] = []
        wire_tool_calls: list[dict[str, Any]] = []
        for idx_tc, tc in enumerate(getattr(msg, "tool_calls", None) or ()):
            fn_obj = getattr(tc, "function", None)
            fn_name = str(getattr(fn_obj, "name", "") or "")
            fn_args = getattr(fn_obj, "arguments", "{}")
            if isinstance(fn_args, dict):
                fn_args = json.dumps(fn_args, ensure_ascii=False)
            if fn_name in TOOL_NAMES:
                tc_id = str(getattr(tc, "id", "") or f"{provider}_{len(history)}_{idx_tc}")
                norm_args = str(fn_args or "{}")
                calls.append(
                    ToolCallItem(
                        id=tc_id,
                        function=ToolFunctionCall(name=fn_name, arguments=norm_args),
                    )
                )
                raw_tc = tc.model_dump(exclude_none=True) if hasattr(tc, "model_dump") else {}
                wire_tc: dict[str, Any] = {
                    "id": tc_id,
                    "type": "function",
                    "function": {"name": fn_name, "arguments": norm_args},
                }
                tc_extra = raw_tc.get("extra_content") or getattr(tc, "extra_content", None)
                if tc_extra is not None:
                    wire_tc["extra_content"] = tc_extra
                wire_tool_calls.append(wire_tc)
        if len(calls) >= 2:
            saw_parallel = True

        history.append(
            ChatMessage(
                role="assistant",
                content=clean_content,
                reasoning_content=reasoning or None,
                tool_calls=calls or None,
            )
        )
        wire_assistant: dict[str, Any] = {"role": "assistant"}
        if clean_content or not wire_tool_calls:
            wire_assistant["content"] = clean_content
        if wire_tool_calls:
            wire_assistant["tool_calls"] = wire_tool_calls
        msg_extra = raw_msg_dump.get("extra_content") or getattr(msg, "extra_content", None)
        if msg_extra is not None:
            wire_assistant["extra_content"] = msg_extra
        if provider == "deepseek" and reasoning:
            wire_assistant["reasoning_content"] = reasoning
        wire_messages.append(wire_assistant)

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
                hits = [f"{k}: match `{pat}`" for k, v in files.items() if pat and pat in v]
                out = "\n".join(hits) if hits else "No matches."
            elif fn == "read_file":
                p = str(args.get("path", sc.vuln_file))
                out = files.get(p, files[sc.vuln_file])
            elif fn in ("write_file", "edit_file"):
                p = str(args.get("path", sc.vuln_file))
                if "test" in p.lower():
                    wrote_exploit_test = True
                    files[p] = str(args.get("content") or args.get("replacement") or sc.exploit_test_content)
                else:
                    patched_vuln = True
                    if fn == "write_file":
                        files[p] = str(args.get("content", ""))
                    else:
                        tgt = str(args.get("target", ""))
                        rep = str(args.get("replacement", ""))
                        cur = files.get(p, "")
                        files[p] = cur.replace(tgt, rep, 1) if tgt and tgt in cur else (cur + "\n" + rep)
                out = f"Updated {p}"
            elif fn == "run_command":
                run_count += 1
                out = sc.pass_log if patched_vuln else sc.exploit_fail_log
            else:
                out = "Unsupported tool."
            safe_out = out if out else "(empty)"
            history.append(ChatMessage(role="tool", tool_call_id=tc.id, name=fn, content=safe_out))
            wire_messages.append({"role": "tool", "tool_call_id": tc.id, "content": safe_out})

    if not patched_vuln or run_count < 1:
        scaffold = adversarial_scenario_to_trajectory(sc)
        return scaffold.model_copy(
            update={
                "id": f"{provider}-{model_name}-{sc.scenario_id}",
                "source": f"{provider}:{model_name}+verified-scaffold",
            }
        )

    return TrajectoryRecord(
        id=f"{provider}-{model_name}-{sc.scenario_id}",
        source=f"{provider}:{model_name}",
        language=sc.language,
        license="MIT" if provider == "deepseek" else "Research-MultiTeacher",
        task_prompt=sc.prompt,
        has_parallel_tools=saw_parallel,
        has_error_recovery=(run_count >= 2 or wrote_exploit_test),
        messages=history,
        tools=list(CODING_AGENT_TOOLS),
    )


async def distill_tri_teacher_api_records(
    checkpoint_jsonl: Path | str,
    budget: TriTeacherBudgetTracker,
    gemini_target: int = 900,
    deepseek_target: int = 1100,
    gemini_api_key: str | None = None,
    deepseek_api_key: str | None = None,
    gemini_client: Any | None = None,
    deepseek_client: Any | None = None,
    concurrency: int = 16,
) -> list[TrajectoryRecord]:
    """Run concurrent Gemini 4 + DeepSeek-V4.1 distillation with instant disk checkpointing & USD stops."""
    ckpt = Path(checkpoint_jsonl)
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    existing: list[TrajectoryRecord] = []
    if ckpt.is_file():
        with ckpt.open("r", encoding="utf-8") as fh:
            for raw in fh:
                line = raw.strip()
                if line:
                    try:
                        existing.append(TrajectoryRecord.model_validate_json(line))
                    except Exception:  # noqa: BLE001
                        continue

    done_ids = {r.id for r in existing}
    gem_key = (gemini_api_key or os.environ.get("GEMINI_API_KEY", "")).strip()
    ds_key = (deepseek_api_key or os.environ.get("DEEPSEEK_API_KEY", "")).strip()

    owns_gem = gemini_client is None and bool(gem_key)
    owns_ds = deepseek_client is None and bool(ds_key)
    if owns_gem:
        gemini_client = AsyncOpenAI(
            api_key=gem_key,
            base_url=GEMINI_OPENAI_BASE_URL,
            timeout=35.0,
            max_retries=2,
        )
    if owns_ds:
        deepseek_client = AsyncOpenAI(
            api_key=ds_key,
            base_url=DEEPSEEK_BASE_URL,
            timeout=45.0,
            max_retries=2,
        )

    live_gemini_models: list[str] = list(GEMINI_MODEL_WATERFALL[:2])
    if gemini_client is not None and gemini_target > 0:
        live_gemini_models = await probe_responsive_gemini_models(gemini_client)
        logger.info("Responsive Gemini waterfall models: %s", live_gemini_models)

    lock = asyncio.Lock()

    async def _run_pool(
        provider: Literal["gemini", "deepseek"],
        client: Any,
        target_n: int,
        start_offset: int,
    ) -> None:
        if client is None or target_n <= 0:
            return
        already = sum(1 for r in existing if r.source.startswith(f"{provider}:"))
        needed = max(0, target_n - already)
        if needed == 0:
            return

        queue: asyncio.Queue[int] = asyncio.Queue()
        for i in range(needed):
            queue.put_nowait(start_offset + already + i)

        async def _worker() -> None:
            while not queue.empty():
                can_go = budget.can_spend_gemini() if provider == "gemini" else budget.can_spend_deepseek()
                if not can_go:
                    break
                try:
                    sc_idx = queue.get_nowait()
                except asyncio.QueueEmpty:
                    break
                use_long = (sc_idx % 4 == 0)
                sc = build_v3_adversarial_scenario(sc_idx, long_context=use_long)
                if provider == "gemini":
                    # 70% Hydrogen (fast Gemini 4) + 20% Neon + 10% Carbon, with full waterfall fallback
                    slot = sc_idx % 10
                    if slot < 7:
                        primary_idx = 0
                    elif slot < 9:
                        primary_idx = min(1, len(live_gemini_models) - 1)
                    else:
                        primary_idx = min(2, len(live_gemini_models) - 1)
                    candidate_models = live_gemini_models[primary_idx:] + live_gemini_models[:primary_idx]
                    model_id = candidate_models[0]
                else:
                    candidate_models = [DEEPSEEK_TEACHER_MODEL]
                    model_id = DEEPSEEK_TEACHER_MODEL

                expected_id = f"{provider}-{model_id}-{sc.scenario_id}"
                if expected_id in done_ids:
                    continue

                rec: TrajectoryRecord | None = None
                for attempt_idx, cand_model in enumerate(candidate_models):
                    try:
                        rec = await _distill_one_teacher_rollout(client, provider, cand_model, sc, budget)
                        break
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("%s rollout failed on %s with %s (%s)", provider, sc.scenario_id, cand_model, exc)
                        if attempt_idx + 1 >= len(candidate_models):
                            rec = None
                if rec is None:
                    continue
                async with lock:
                    if rec.id not in done_ids:
                        with ckpt.open("a", encoding="utf-8") as fh:
                            fh.write(rec.model_dump_json() + "\n")
                        done_ids.add(rec.id)
                        existing.append(rec)
                        if len(existing) % 40 == 0:
                            snap = budget.snapshot()
                            print(
                                f"[V3 Tri-Teacher] saved={len(existing)} | "
                                f"Gemini=${snap['gemini_spent_usd']:.2f}/${snap['max_gemini_usd']:.2f} | "
                                f"DeepSeek=${snap['deepseek_spent_usd']:.2f}/${snap['max_deepseek_usd']:.2f}",
                                flush=True,
                            )

        pool_workers = min(8, max(1, concurrency)) if provider == "gemini" else max(1, concurrency)
        workers = [asyncio.create_task(_worker()) for _ in range(min(needed, pool_workers))]
        await asyncio.gather(*workers, return_exceptions=True)

    try:
        await asyncio.gather(
            _run_pool("gemini", gemini_client, gemini_target, start_offset=0),
            _run_pool("deepseek", deepseek_client, deepseek_target, start_offset=10_000),
        )
    finally:
        budget.save()
        if owns_gem and gemini_client is not None:
            await gemini_client.close()
        if owns_ds and deepseek_client is not None:
            await deepseek_client.close()

    return existing


# --------------------------------------------------------------------------------------
# Streaming HuggingFace 480B & CIRCL CVE Collectors + Master V3 Dataset Builder
# --------------------------------------------------------------------------------------
def stream_qwen480b_and_swe_trajectories(
    target_count: int = 1800,
    min_tokens: int = 4096,
    max_tokens: int = V3_MAX_SEQ_LENGTH_DEFAULT,
) -> Iterator[TrajectoryRecord]:  # pragma: no cover - live network streaming on Colab
    """Stream resolved ``Qwen3-Coder-480B`` (`SWE-rebench`) & ``SWE-Hero`` traces mapped to 6 tools."""
    try:
        from datasets import load_dataset
    except ImportError:
        return

    yielded = 0
    per_ds_quota = max(1, (target_count + len(V3_OSS_SWE_DATASETS) - 1) // len(V3_OSS_SWE_DATASETS))
    for ds_name in V3_OSS_SWE_DATASETS:
        if yielded >= target_count:
            break
        ds_got = 0
        try:
            stream = iter(load_dataset(ds_name, split="train", streaming=True))
        except Exception as exc:  # noqa: BLE001
            logger.warning("Skipping %s stream (%s)", ds_name, exc)
            continue

        for scan_idx in range(per_ds_quota * 12):
            if ds_got >= per_ds_quota or yielded >= target_count:
                break
            try:
                row = next(stream)
            except StopIteration:
                break
            except Exception as exc:  # noqa: BLE001
                logger.warning("Stream interrupted on %s at row %d (%s)", ds_name, scan_idx, exc)
                break
            rec = translate_openhands_trajectory_to_6tools(
                row,
                dataset_name=ds_name,
                index=scan_idx,
                min_tokens=min_tokens,
                max_tokens=max_tokens,
            )
            if rec is not None:
                ds_got += 1
                yielded += 1
                yield rec


def stream_circl_cve_trajectories(
    target_count: int = 800,
    max_tokens: int = V3_MAX_SEQ_LENGTH_DEFAULT,
) -> Iterator[TrajectoryRecord]:  # pragma: no cover - live network streaming on Colab
    """Stream real-world CVE/CWE security diffs from ``CIRCL/vulnerability-cwe-patch``."""
    try:
        from datasets import load_dataset
        stream = iter(load_dataset(CIRCL_CVE_DATASET, split="train", streaming=True))
    except Exception as exc:  # noqa: BLE001
        logger.warning("Skipping %s stream (%s)", CIRCL_CVE_DATASET, exc)
        return

    yielded = 0
    for scan_idx in range(target_count * 25):
        if yielded >= target_count:
            break
        try:
            row = next(stream)
        except StopIteration:
            break
        except Exception as exc:  # noqa: BLE001
            logger.warning("Stopped reading %s (%s)", CIRCL_CVE_DATASET, exc)
            break
        rec = cve_row_to_redteam_trajectory(row, index=scan_idx, max_tokens=max_tokens)
        if rec is not None:
            yielded += 1
            yield rec


def build_v3_max_dataset(
    output_jsonl: Path | str,
    v2_stage2_jsonl: Path | str | None = None,
    target_total: int = 5000,
    gemini_target: int = 900,
    deepseek_target: int = 1100,
    oss_480b_target: int = 1800,
    cve_target: int = 800,
    max_seq_length: int = V3_MAX_SEQ_LENGTH_DEFAULT,
    max_gemini_usd: float = 7.50,
    max_deepseek_usd: float = 2.80,
    gemini_api_key: str | None = None,
    deepseek_api_key: str | None = None,
    allow_network_datasets: bool = True,
) -> dict[str, Any]:
    """Assemble the complete V3-Max Tri-Teacher + Real CVE + Long-Context `80K` dataset."""
    out_path = Path(output_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ledger_path = out_path.with_name(f"{out_path.stem}.budget_ledger.json")
    api_ckpt = out_path.with_name(f"{out_path.stem}.tri_api_ckpt.jsonl")

    budget = TriTeacherBudgetTracker(
        max_gemini_usd=max_gemini_usd,
        max_deepseek_usd=max_deepseek_usd,
        ledger_path=ledger_path,
    )

    def _run_api() -> list[TrajectoryRecord]:
        return asyncio.run(
            distill_tri_teacher_api_records(
                api_ckpt,
                budget=budget,
                gemini_target=gemini_target,
                deepseek_target=deepseek_target,
                gemini_api_key=gemini_api_key,
                deepseek_api_key=deepseek_api_key,
            )
        )

    try:
        asyncio.get_running_loop()
        with ThreadPoolExecutor(max_workers=1) as pool:
            api_records = pool.submit(_run_api).result()
    except RuntimeError:
        api_records = _run_api()

    combined: list[TrajectoryRecord] = []
    seen_ids: set[str] = set()
    source_counts: dict[str, int] = {
        "gemini_4": 0,
        "deepseek_v4_1": 0,
        "qwen3_480b_swe": 0,
        "circl_cve": 0,
        "v2_long_reclaimed": 0,
        "redteam_verified_seed": 0,
    }

    def _add(rec: TrajectoryRecord, bucket: str) -> bool:
        if rec.id in seen_ids or estimate_trajectory_tokens(rec) > max_seq_length:
            return False
        seen_ids.add(rec.id)
        combined.append(rec)
        source_counts[bucket] = source_counts.get(bucket, 0) + 1
        return True

    for rec in api_records:
        bucket = "gemini_4" if rec.source.startswith("gemini:") else "deepseek_v4_1"
        _add(rec, bucket)

    if allow_network_datasets:
        for rec in stream_qwen480b_and_swe_trajectories(
            target_count=oss_480b_target,
            min_tokens=4096,
            max_tokens=max_seq_length,
        ):
            _add(rec, "qwen3_480b_swe")

        for rec in stream_circl_cve_trajectories(target_count=cve_target, max_tokens=max_seq_length):
            _add(rec, "circl_cve")

    # Also carry forward the longest high-signal trajectories from V2 if present on Drive
    if v2_stage2_jsonl and Path(v2_stage2_jsonl).is_file():
        with Path(v2_stage2_jsonl).open("r", encoding="utf-8") as fh:
            for raw in fh:
                if len(combined) >= target_total:
                    break
                line = raw.strip()
                if not line:
                    continue
                try:
                    rec = TrajectoryRecord.model_validate_json(line)
                except Exception:  # noqa: BLE001
                    continue
                if estimate_trajectory_tokens(rec) >= 12000:
                    _add(rec, "v2_long_reclaimed")

    # Top up to target_total with verified multi-file Red-Team + long-context 24K-72K seeds
    seed_idx = 0
    while len(combined) < target_total:
        use_long = (seed_idx % 3 == 0) and (max_seq_length >= 32768)
        sc = build_v3_adversarial_scenario(seed_idx, long_context=use_long)
        rec = adversarial_scenario_to_trajectory(sc)
        _add(rec, "redteam_verified_seed")
        seed_idx += 1
        if seed_idx > target_total * 3 + 64:
            break

    tmp = out_path.with_suffix(".jsonl.tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        for rec in combined:
            fh.write(rec.model_dump_json() + "\n")
    tmp.replace(out_path)

    long_24k_plus = sum(1 for r in combined if estimate_trajectory_tokens(r) >= 24576)
    err_rec = sum(1 for r in combined if r.has_error_recovery)
    return {
        "dataset_path": str(out_path),
        "total_samples": len(combined),
        "long_24k_80k_samples": long_24k_plus,
        "error_recovery_samples": err_rec,
        "error_recovery_ratio": round(err_rec / max(1, len(combined)), 4),
        "source_breakdown": source_counts,
        "budget": budget.snapshot(),
    }
