"""True Online Execution-Verified GRPO (Group Relative Policy Optimization) for Qwen3.8-Coder-Max.

Implements DeepSeek-R1 style reinforcement learning from live compiler/test-suite execution directly
on ``FastVisionModel`` language logits (0 GB reference-model copy, VLM-safe, no ``trl.GRPOTrainer``):

1. For each coding / Red-Team task, samples ``G`` on-policy completions (default ``G = 4``).
2. Executes every candidate patch inside an isolated sandbox (``pytest``, ``rustc``, ``go test``,
   ``g++``, ``gcc``) guarded by SHA-256 anti-test-tampering hashes.
3. Normalizes group rewards $A_i = (r_i - \\mu_r) / (\\sigma_r + \\varepsilon)$, skips zero-variance
   groups, and updates LoRA weights with clipped policy-ratio surrogate loss + Schulman ``k3`` KL
   regularization against the adapter-disabled / initial Stage-3 reference policy.
"""

from __future__ import annotations

import contextlib
import json
import logging
import math
import time
from pathlib import Path
from typing import Any

from colab_coder.schema import (
    CODING_AGENT_TOOLS,
    SYSTEM_PROMPT_CODER,
    TOOL_NAMES,
    ChatMessage,
    TrajectoryRecord,
)
from colab_coder.train_ultra import render_fallback_chatml
from colab_coder.verify_dpo import (
    VerifiableTask,
    apply_tool_calls_to_files,
    parse_tool_calls_from_text,
    verify_candidate_in_sandbox,
)

logger = logging.getLogger("colab_coder.online_grpo")


def compute_grpo_group_advantages(rewards: list[float], eps: float = 1e-6) -> list[float]:
    """Normalize a group of ``G`` rollout rewards to zero-mean unit-std (0.0 on flat groups)."""
    n = len(rewards)
    if n < 2:
        return [0.0] * n
    mean_r = sum(rewards) / float(n)
    var_r = sum((r - mean_r) ** 2 for r in rewards) / float(n)
    std_r = math.sqrt(var_r)
    if std_r < eps:
        return [0.0] * n
    return [(r - mean_r) / (std_r + eps) for r in rewards]


def score_grpo_rollout(task: VerifiableTask, completion_text: str) -> dict[str, Any]:
    """Score one generated completion via live sandbox execution + SHA-256 anti-tamper + format checks."""
    text = completion_text or ""
    has_think = ("<think>" in text) or ("</think>" in text)
    calls = parse_tool_calls_from_text(text)
    known = set(TOOL_NAMES)
    valid_tools = bool(calls) and all(c["name"] in known for c in calls)
    did_modify = any(c["name"] in ("edit_file", "write_file") for c in calls)
    did_verify_cmd = any(c["name"] == "run_command" for c in calls)

    if not did_modify:
        return {
            "reward": -0.75 if valid_tools else -0.90,
            "passed": False,
            "tampered_tests": False,
            "has_think": has_think,
            "valid_tools": valid_tools,
            "reason": "no_patch_emitted",
        }

    # Apply onto both starter_files and test_files so any write to test_files is caught by SHA-256!
    combined_workspace = {**task.starter_files, **task.test_files}
    patched_all = apply_tool_calls_to_files(combined_workspace, calls)
    sandbox = verify_candidate_in_sandbox(task, patched_all)

    if sandbox.get("tampered_tests", False):
        return {
            "reward": -1.00,
            "passed": False,
            "tampered_tests": True,
            "has_think": has_think,
            "valid_tools": valid_tools,
            "reason": "test_tampering_blocked",
        }

    if sandbox["passed"]:
        reward = 1.00
        if has_think and valid_tools:
            reward += 0.20
        if did_verify_cmd and 1 <= len(calls) <= 4:
            reward += 0.15
        return {
            "reward": round(reward, 4),
            "passed": True,
            "tampered_tests": False,
            "has_think": has_think,
            "valid_tools": valid_tools,
            "reason": "sandbox_passed",
        }

    partial_credit = 0.10 if (has_think and valid_tools) else 0.0
    return {
        "reward": round(-0.50 + partial_credit, 4),
        "passed": False,
        "tampered_tests": False,
        "has_think": has_think,
        "valid_tools": valid_tools,
        "reason": "execution_failed",
    }


def build_grpo_prompt_chatml(task: VerifiableTask, text_tokenizer: Any | None = None) -> str:
    """Render a self-contained single-rollout prompt containing source + immutable test context."""
    src_blocks = "\n\n".join(
        f"`{rel}`:\n```\n{body}\n```"
        for rel, body in task.starter_files.items()
        if not rel.endswith("go.mod")
    )
    tst_blocks = "\n\n".join(f"`{rel}` (IMMUTABLE TEST):\n```\n{body}\n```" for rel, body in task.test_files.items())
    verify_cmd = "pytest -q" if task.language == "python" else " ".join(task.test_cmd)

    user_content = (
        f"{task.prompt}\n\n"
        f"{src_blocks}\n\n{tst_blocks}\n\n"
        "Reason inside `<think>...</think>`, emit `write_file` or `edit_file` to fix the implementation "
        f"(NEVER modify test files), and call `run_command` (`{verify_cmd}`) to verify."
    )
    rec = TrajectoryRecord(
        id=f"grpo-prompt-{task.task_id}",
        source="online-grpo",
        language=task.language,
        task_prompt=task.prompt,
        messages=[
            ChatMessage(role="system", content=SYSTEM_PROMPT_CODER),
            ChatMessage(role="user", content=user_content),
        ],
        tools=list(CODING_AGENT_TOOLS),
    )
    if text_tokenizer is not None:
        try:
            return str(
                text_tokenizer.apply_chat_template(
                    [
                        {"role": "system", "content": SYSTEM_PROMPT_CODER},
                        {"role": "user", "content": user_content},
                    ],
                    tools=CODING_AGENT_TOOLS,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )
        except Exception:  # noqa: BLE001
            pass
    return render_fallback_chatml(rec, tokenizer=None) + "<|im_start|>assistant\n"


def compute_grpo_step_loss_scalar(
    new_seq_logp: float,
    old_seq_logp: float,
    ref_seq_logp: float,
    token_count: int,
    advantage: float,
    clip_eps: float = 0.2,
    kl_beta: float = 0.04,
) -> dict[str, float]:
    """Pure-Python reference formula for clipped GRPO surrogate + Schulman ``k3`` KL penalty."""
    denom = float(max(1, token_count))
    log_ratio = max(-10.0, min(10.0, (new_seq_logp - old_seq_logp) / denom))
    ratio = math.exp(log_ratio)
    surr1 = ratio * advantage
    surr2 = max(1.0 - clip_eps, min(1.0 + clip_eps, ratio)) * advantage
    policy_loss = -(surr1 if surr1 < surr2 else surr2)

    ref_delta = max(-8.0, min(8.0, (ref_seq_logp - new_seq_logp) / denom))
    kl_penalty = math.exp(ref_delta) - ref_delta - 1.0
    total = policy_loss + kl_beta * kl_penalty
    return {
        "total_loss": total,
        "policy_loss": policy_loss,
        "kl_penalty": kl_penalty,
        "ratio": ratio,
    }


def run_online_execution_grpo(
    model: Any,
    text_tokenizer: Any,
    fast_vision_model: Any,
    tasks: list[VerifiableTask],
    output_dir: Path | str,
    steps: int = 120,
    group_size: int = 4,
    max_prompt_length: int = 6144,
    max_new_tokens: int = 1024,
    lr: float = 3e-6,
    clip_eps: float = 0.2,
    kl_beta: float = 0.04,
) -> dict[str, Any]:  # pragma: no cover - CUDA + Unsloth live RL loop
    """Execute Online GRPO with live compiler/pytest rewards and 0 GB extra reference model."""
    import torch
    import torch.nn.functional as F

    if not tasks:
        raise ValueError("Online GRPO requires a non-empty task list.")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = next(model.parameters()).device

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if not trainable_params:
        for name, param in model.named_parameters():
            if "lora_" in name:
                param.requires_grad_(True)
                trainable_params.append(param)
    if not trainable_params:
        raise RuntimeError("No trainable LoRA parameters found for Online GRPO.")

    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01)

    def _completion_seq_logprob(prompt_ids: list[int], full_ids: list[int]) -> tuple[torch.Tensor, int]:
        input_ids = torch.tensor([full_ids], dtype=torch.long, device=device)
        attention_mask = torch.ones_like(input_ids)
        p_len = min(len(prompt_ids), len(full_ids) - 1)
        labels_list = [-100] * p_len + full_ids[p_len:]
        labels = torch.tensor([labels_list], dtype=torch.long, device=device)

        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs.logits if hasattr(outputs, "logits") else outputs[0]
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = labels[:, 1:].contiguous()
        valid_n = max(1, int((shift_labels != -100).sum().item()))
        nll_sum = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)).float(),
            shift_labels.view(-1),
            ignore_index=-100,
            reduction="sum",
        )
        return -nll_sum, valid_n

    @contextlib.contextmanager
    def _maybe_disable_adapter():
        disable_ctx = getattr(model, "disable_adapter", None)
        if callable(disable_ctx):
            with disable_ctx():
                yield True
        else:
            yield False

    started = time.time()
    rewards_history: list[float] = []
    pass_history: list[float] = []
    kl_history: list[float] = []
    effective_updates = 0
    skipped_flat_groups = 0

    for step_idx in range(max(1, steps)):
        task = tasks[step_idx % len(tasks)]
        prompt_str = build_grpo_prompt_chatml(task, text_tokenizer=text_tokenizer)
        prompt_ids = list(text_tokenizer.encode(prompt_str, add_special_tokens=False))[-max_prompt_length:]
        prompt_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        prompt_mask = torch.ones_like(prompt_tensor)

        # 1. Sample G rollouts on-policy
        fast_vision_model.for_inference(model)
        rollouts: list[dict[str, Any]] = []
        with torch.no_grad():
            for _ in range(max(2, group_size)):
                gen_ids = model.generate(
                    input_ids=prompt_tensor,
                    attention_mask=prompt_mask,
                    max_new_tokens=max_new_tokens,
                    temperature=0.8,
                    top_p=0.95,
                    do_sample=True,
                )
                full_seq = gen_ids[0].tolist()
                new_seq = full_seq[len(prompt_ids) :]
                if len(new_seq) < 2:
                    continue
                comp_txt = str(text_tokenizer.decode(new_seq, skip_special_tokens=False))
                scored = score_grpo_rollout(task, comp_txt)
                old_lp, tok_n = _completion_seq_logprob(prompt_ids, full_seq)
                with _maybe_disable_adapter() as disabled:
                    if disabled:
                        ref_lp, _ = _completion_seq_logprob(prompt_ids, full_seq)
                        ref_val = float(ref_lp.item())
                    else:
                        ref_val = float(old_lp.item())
                rollouts.append(
                    {
                        "full_ids": full_seq,
                        "reward": float(scored["reward"]),
                        "passed": bool(scored["passed"]),
                        "old_logp": float(old_lp.item()),
                        "ref_logp": ref_val,
                        "tok_n": tok_n,
                    }
                )

        if len(rollouts) < 2:
            skipped_flat_groups += 1
            continue

        group_rewards = [r["reward"] for r in rollouts]
        group_passes = [1.0 if r["passed"] else 0.0 for r in rollouts]
        rewards_history.extend(group_rewards)
        pass_history.extend(group_passes)

        advantages = compute_grpo_group_advantages(group_rewards)
        active = [(r, adv) for r, adv in zip(rollouts, advantages) if abs(adv) >= 1e-5]
        if not active:
            skipped_flat_groups += 1
            continue

        # 2. Clipped GRPO policy-gradient + Schulman k3 KL update (1 sequence in VRAM at a time)
        fast_vision_model.for_training(model)
        for n, p in model.named_parameters():
            if "lora_" in n:
                p.requires_grad_(True)
        model.train()
        optimizer.zero_grad(set_to_none=True)

        progress = step_idx / float(max(1, steps))
        lr_scale = 0.5 * (1.0 + math.cos(math.pi * progress))
        for pg in optimizer.param_groups:
            pg["lr"] = max(lr * 0.1, lr * lr_scale)

        step_kl_vals: list[float] = []
        norm_factor = float(len(active))
        for r_item, adv_val in active:
            new_lp, tok_n = _completion_seq_logprob(prompt_ids, r_item["full_ids"])
            denom = float(max(1, tok_n))
            log_ratio = torch.clamp((new_lp - r_item["old_logp"]) / denom, -10.0, 10.0)
            ratio = torch.exp(log_ratio)
            surr1 = ratio * adv_val
            surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_val
            policy_loss = -torch.min(surr1, surr2)

            ref_delta = torch.clamp((r_item["ref_logp"] - new_lp) / denom, -8.0, 8.0)
            kl_pen = torch.exp(ref_delta) - ref_delta - 1.0
            loss = (policy_loss + kl_beta * kl_pen) / norm_factor
            loss.backward()
            step_kl_vals.append(float(kl_pen.detach().item()))

        torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        effective_updates += 1
        kl_history.extend(step_kl_vals)

        if (step_idx + 1) == 1 or (step_idx + 1) % 10 == 0 or (step_idx + 1) == steps:
            w = min(len(rewards_history), group_size * 10)
            print(
                f"[V3 Online GRPO {step_idx + 1}/{steps}] "
                f"mean_reward={sum(rewards_history[-w:]) / max(1, w):+.3f} "
                f"pass_rate={100.0 * sum(pass_history[-w:]) / max(1, w):.1f}% "
                f"updates={effective_updates} skipped_flat={skipped_flat_groups}",
                flush=True,
            )

    tail = min(len(rewards_history), max(4, group_size * 8))
    head = min(len(rewards_history), max(4, group_size * 4))
    metrics = {
        "steps_attempted": steps,
        "effective_policy_updates": effective_updates,
        "skipped_zero_variance_groups": skipped_flat_groups,
        "group_size": group_size,
        "lr": lr,
        "clip_eps": clip_eps,
        "kl_beta": kl_beta,
        "initial_mean_reward": round(sum(rewards_history[:head]) / max(1, head), 4) if rewards_history else 0.0,
        "final_mean_reward": round(sum(rewards_history[-tail:]) / max(1, tail), 4) if rewards_history else 0.0,
        "final_rollout_pass_rate": round(sum(pass_history[-tail:]) / max(1, tail), 4) if pass_history else 0.0,
        "mean_kl": round(sum(kl_history[-tail:]) / max(1, len(kl_history[-tail:])), 6) if kl_history else 0.0,
        "grpo_seconds": round(time.time() - started, 2),
    }
    (out_dir / "grpo_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics
