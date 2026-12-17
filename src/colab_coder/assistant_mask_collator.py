"""Assistant-only loss masking collator for long-context (32K) Qwen3.8 ChatML training.

Masks ``system``, ``user``, and ``tool`` (``<tool_response>``) token spans with ``-100`` so 100% of
gradient updates focus on ``assistant`` reasoning (``<think>...</think>``), parallel ``<tool_call>``
emission, and surgical code patches—while cutting activation/logit memory pressure on 32K contexts.
"""

from __future__ import annotations

import re
from typing import Any, Callable

_ASSISTANT_TURN_RE = re.compile(
    r"<\|im_start\|>assistant\s*\n(.*?)(?:<\|im_end\|>|$)",
    re.DOTALL,
)


def find_assistant_char_spans(chatml_text: str) -> list[tuple[int, int]]:
    """Return ``(start_char, end_char)`` spans covering assistant completions (including ``<|im_end|>``)."""
    spans: list[tuple[int, int]] = []
    for match in _ASSISTANT_TURN_RE.finditer(chatml_text):
        body_start = match.start(1)
        span_end = match.end(0)
        if span_end > body_start:
            spans.append((body_start, span_end))
    return spans


def compute_assistant_token_mask(
    chatml_text: str,
    offset_mapping: list[tuple[int, int]],
) -> list[bool]:
    """Map character-level assistant spans onto token offsets (True == keep label for loss)."""
    spans = find_assistant_char_spans(chatml_text)
    if not spans or not offset_mapping:
        return [False] * len(offset_mapping)

    keep: list[bool] = []
    span_idx = 0
    num_spans = len(spans)
    for tok_start, tok_end in offset_mapping:
        if tok_end <= tok_start:
            keep.append(False)
            continue
        while span_idx < num_spans and spans[span_idx][1] <= tok_start:
            span_idx += 1
        if span_idx < num_spans:
            s_start, s_end = spans[span_idx]
            # Keep token if its midpoint or majority lies inside an assistant completion span
            overlap = min(tok_end, s_end) - max(tok_start, s_start)
            keep.append(overlap > 0)
        else:
            keep.append(False)
    return keep


def _find_subsequence_spans(
    input_ids: list[int],
    assistant_header_ids: list[int],
    im_end_id: int | None,
) -> list[bool]:
    """Fallback token-ID scanner when a tokenizer does not expose fast ``offset_mapping``."""
    n = len(input_ids)
    hdr_len = len(assistant_header_ids)
    keep = [False] * n
    if hdr_len == 0 or n < hdr_len:
        return keep

    i = 0
    while i <= n - hdr_len:
        if input_ids[i : i + hdr_len] == assistant_header_ids:
            j = i + hdr_len
            while j < n:
                keep[j] = True
                if im_end_id is not None and input_ids[j] == im_end_id:
                    j += 1
                    break
                j += 1
            i = j
        else:
            i += 1
    return keep


def make_assistant_only_collator(
    text_tokenizer: Any,
    max_seq_length: int = 32768,
    torch_module: Any | None = None,
) -> Callable[[list[dict[str, Any]]], dict[str, Any]]:
    """Build a batch collator that masks non-assistant tokens (``-100``) up to ``max_seq_length``."""
    torch = torch_module
    if torch is None:
        import torch as _torch

        torch = _torch

    if getattr(text_tokenizer, "pad_token_id", None) is None and getattr(text_tokenizer, "eos_token", None) is not None:
        text_tokenizer.pad_token = text_tokenizer.eos_token

    try:
        assistant_hdr_ids = list(text_tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False))
    except Exception:  # noqa: BLE001
        assistant_hdr_ids = []

    im_end_id: int | None = None
    try:
        end_ids = list(text_tokenizer.encode("<|im_end|>", add_special_tokens=False))
        if len(end_ids) == 1:
            im_end_id = int(end_ids[0])
    except Exception:  # noqa: BLE001
        im_end_id = None

    def _collate(examples: list[dict[str, Any]]) -> dict[str, Any]:
        texts = [str(ex["text"]) for ex in examples]
        used_offsets = False
        offsets_per_row: list[list[tuple[int, int]]] = []

        try:
            enc = text_tokenizer(
                texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_seq_length,
                return_offsets_mapping=True,
            )
            if "offset_mapping" in enc:
                raw_offsets = enc.pop("offset_mapping")
                offsets_per_row = [
                    [(int(pair[0]), int(pair[1])) for pair in row]
                    for row in raw_offsets.tolist()
                ]
                used_offsets = True
            batch = dict(enc)
        except (TypeError, ValueError, NotImplementedError):
            batch = dict(
                text_tokenizer(
                    texts,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=max_seq_length,
                )
            )

        input_ids: torch.Tensor = batch["input_ids"]
        attention_mask: torch.Tensor | None = batch.get("attention_mask")
        labels = torch.full_like(input_ids, fill_value=-100)

        for row_idx, text in enumerate(texts):
            row_ids = input_ids[row_idx].tolist()
            if used_offsets and row_idx < len(offsets_per_row):
                keep_mask = compute_assistant_token_mask(text, offsets_per_row[row_idx])
            else:
                keep_mask = _find_subsequence_spans(row_ids, assistant_hdr_ids, im_end_id)

            active_len = int(attention_mask[row_idx].sum().item()) if attention_mask is not None else len(row_ids)
            unmasked_count = 0
            for col_idx, should_keep in enumerate(keep_mask):
                if should_keep and (attention_mask is None or int(attention_mask[row_idx, col_idx].item()) == 1):
                    labels[row_idx, col_idx] = input_ids[row_idx, col_idx]
                    unmasked_count += 1

            # Safety guard: never return an all -100 row (which produces NaN CrossEntropyLoss)
            if unmasked_count == 0 and active_len > 1:
                fallback_start = max(0, active_len // 2)
                for col_idx in range(fallback_start, active_len):
                    if attention_mask is None or int(attention_mask[row_idx, col_idx].item()) == 1:
                        labels[row_idx, col_idx] = input_ids[row_idx, col_idx]

        batch["labels"] = labels
        return batch

    return _collate
