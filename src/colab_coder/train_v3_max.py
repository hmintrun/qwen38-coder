"""ColabCoder V3-Max (`v3.0.0`) Training Orchestrator: Tri-Teacher 80K SFT + CVE Red-Team + Online GRPO.

Continues directly from ``v2.0.0`` LoRA weights on Colab Ultra (`G4 95 GB` / `A100 80GB`):
1. **Phase 1 — Tri-Teacher & Real-CVE Dataset (`<= 81,920` tokens)**: Combines Gemini 4
   (``<= $7.50``), DeepSeek-V4.1-Flash (``<= $2.80``), Qwen3-Coder-480B (`nebius/SWE-rebench`,
   `resolved == True`), and `CIRCL/vulnerability-cwe-patch` unified onto the 6 canonical tools.
2. **Phase 2 — `80K` Assistant-Masked Stage-3 SFT**: Trains 1 clean epoch (`lr = 2.5e-5`) with
   `-100` environment masking (~66–72 GB safe green-zone VRAM on G4 95 GB; unlocks `128K` serving).
3. **Phase 3 — True Online Execution-Verified GRPO**: Samples `G = 4` rollouts per Engineering /
   Red-Team task, executes real compilers/`pytest` with SHA-256 anti-test-tamper guards, and updates
   policy via clipped group-normalized advantages + Schulman ``k3`` KL penalty (0 GB ref copy).
4. **Phase 4 — Fair 6-Turn × 2048-Token 40-Task Benchmark & Release Packager**: Evaluates `v2.0.0`
   vs `v3.0.0-Max` head-to-head across 30 Engineering + 10 Red-Team tasks (merging historical
   `v1.0.0` telemetry when available) and packages `qwen38-27b-coder-max-v3.0.0-lora.zip`.

CLI::

    python -m colab_coder.train_v3_max --mode local_dry_run --drive-root ./v3_dry_run_out
"""

from __future__ import annotations

import argparse
import gc
import inspect
import json
import logging
import os
import sys
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel

from colab_coder.assistant_mask_collator import (
    compute_assistant_token_mask,
    find_assistant_char_spans,
    make_assistant_only_collator,
)
from colab_coder.eval_benchmark import (
    build_v3_max_benchmark_suite,
    evaluate_agent_on_suite,
    format_multi_version_release_notes,
    make_unsloth_generator,
)
from colab_coder.online_grpo import (
    compute_grpo_group_advantages,
    run_online_execution_grpo,
    score_grpo_rollout,
)
from colab_coder.schema import (
    BASE_STUDENT_MODEL,
    DRIVE_ROOT_DEFAULT,
    SERVED_MODEL_NAME,
    TrainingRunConfig,
)
from colab_coder.train_ultra import (
    _dataset_stats,
    _filter_supported_kwargs,
    _run_sanity_inference,
    _stage_jsonl_to_local_tmp,
    build_sft_config_kwargs,
    find_latest_checkpoint,
    iter_filtered_trajectories,
    render_fallback_chatml,
    unassign_colab_runtime,
    validate_rendered_trajectory,
)
from colab_coder.train_v2 import (
    _find_adapter_dir_in_tree,
    _load_v1_model_for_stage2,
    package_v2_release_zip,
)
from colab_coder.tri_teacher_v3 import (
    V3_MAX_SEQ_LENGTH_DEFAULT,
    V3_SERVE_SEQ_LENGTH_DEFAULT,
    build_v3_max_dataset,
)

logger = logging.getLogger("colab_coder.train_v3_max")

V3RunMode = Literal["local_dry_run", "v3_smoke_test", "v3_full_train"]

V2_PUBLIC_RELEASE_LORA_URL = (
    "https://github.com/hmintrun/qwen38-coder/releases/download/v2.0.0/qwen38-27b-coder-v2.0.0-lora.zip"
)


class V3MaxConfig(BaseModel):
    """Configuration contract for Qwen3.8-Coder-Max (`v3.0.0`)."""

    run_mode: V3RunMode = "v3_full_train"
    base_model: str = BASE_STUDENT_MODEL
    served_model_name: str = SERVED_MODEL_NAME
    drive_root: str = DRIVE_ROOT_DEFAULT
    v2_adapter_path: str = ""
    v2_release_zip_url: str = V2_PUBLIC_RELEASE_LORA_URL
    max_seq_length: int = V3_MAX_SEQ_LENGTH_DEFAULT
    serving_max_model_len: int = V3_SERVE_SEQ_LENGTH_DEFAULT
    lora_r: int = 32
    lora_alpha: int = 64
    max_gemini_usd: float = 7.50
    max_deepseek_usd: float = 2.80
    target_samples_full: int = 5000
    target_samples_smoke: int = 48
    gemini_target_full: int = 900
    deepseek_target_full: int = 1100
    oss_480b_target_full: int = 1800
    cve_target_full: int = 800
    stage3_lr: float = 2.5e-5
    stage3_epochs: int = 1
    smoke_stage3_steps: int = 20
    grpo_steps: int = 120
    smoke_grpo_steps: int = 8
    grpo_group_size: int = 4
    grpo_lr: float = 3e-6
    grpo_kl_beta: float = 0.04
    eval_tasks_full: int = 40
    eval_tasks_smoke: int = 8
    eval_max_turns: int = 6
    eval_max_new_tokens: int = 2048
    save_steps: int = 50
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 8
    export_merged_4bit: bool = False
    auto_unassign_gpu: bool = True


def ensure_v3_drive_layout(drive_root: Path | str) -> dict[str, Path]:
    """Create (idempotently) the V3-Max directories alongside V1/V2 on Google Drive."""
    root = Path(drive_root).expanduser()
    layout: dict[str, Path] = {
        "root": root,
        "datasets": root / "datasets",
        "checkpoints": root / "checkpoints",
        "v2_lora_adapter": root / "models_v2" / "lora_adapter",
        "v1_lora_adapter": root / "models" / "lora_adapter",
        "models_v3_max": root / "models_v3_max",
        "stage3_lora_adapter": root / "models_v3_max" / "stage3_lora_adapter",
        "v3_lora_adapter": root / "models_v3_max" / "lora_adapter",
        "v3_merged_4bit": root / "models_v3_max" / "qwen38-27b-coder-max-v3-4bit",
        "logs": root / "logs",
    }
    for key, path in layout.items():
        if key not in ("v2_lora_adapter", "v1_lora_adapter"):
            path.mkdir(parents=True, exist_ok=True)
    return layout


def select_v3_seq_and_batch_geometry(
    total_vram_gb: float,
    requested_max_seq_length: int = V3_MAX_SEQ_LENGTH_DEFAULT,
) -> dict[str, int]:
    """Choose green-zone `80K`/`64K`/`24K` training ceiling by GPU VRAM (zero midnight OOM risk).

    On G4 95 GB, `32K` peaked at `38.37 GB`; `80K` (`81,920`) stays comfortably at `~66-72 GB / 95 GB`.
    """
    if total_vram_gb >= 88.0:
        cap = 81920
    elif total_vram_gb >= 72.0:
        cap = 65536
    elif total_vram_gb >= 48.0:
        cap = 32768
    else:
        cap = 24576
    return {
        "effective_seq_length": min(int(requested_max_seq_length), cap),
        "per_device_train_batch_size": 1,
        "gradient_accumulation_steps": 8,
    }


def resolve_v2_adapter_dir(
    config: V3MaxConfig,
    layout: dict[str, Path],
    allow_download: bool = True,
) -> tuple[Path | None, str]:
    """Locate ``v2.0.0`` LoRA weights on Drive or auto-download from GitHub Release ``v2.0.0``."""
    if config.v2_adapter_path:
        explicit = _find_adapter_dir_in_tree(Path(config.v2_adapter_path).expanduser())
        if explicit is not None:
            return explicit, "explicit_path"

    drive_v2 = _find_adapter_dir_in_tree(layout["v2_lora_adapter"])
    if drive_v2 is not None:
        return drive_v2, "drive_v2_lora_adapter"

    if not allow_download or not config.v2_release_zip_url:
        drive_v1 = _find_adapter_dir_in_tree(layout["v1_lora_adapter"])
        if drive_v1 is not None:
            return drive_v1, "drive_v1_lora_fallback"
        return None, "missing"

    cache_root = Path(tempfile.gettempdir()) / "colabcoder_v2_release_lora"
    cached = _find_adapter_dir_in_tree(cache_root)
    if cached is not None:
        return cached, "cached_github_release_v2"

    cache_root.mkdir(parents=True, exist_ok=True)
    zip_dst = cache_root / "qwen38-27b-coder-v2.0.0-lora.zip"
    print(f"[V3-Max Init] Downloading v2.0.0 LoRA from {config.v2_release_zip_url} ...", flush=True)
    urllib.request.urlretrieve(config.v2_release_zip_url, str(zip_dst))
    with zipfile.ZipFile(zip_dst, "r") as zf:
        zf.extractall(cache_root)
    extracted = _find_adapter_dir_in_tree(cache_root)
    if extracted is None:
        raise FileNotFoundError(f"Downloaded {zip_dst}, but no adapter_config.json was found inside.")
    return extracted, "downloaded_github_release_v2"


def _write_v3_benchmark_artifacts(
    logs_dir: Path,
    reports: list[dict[str, Any]],
    training_meta: dict[str, Any],
) -> dict[str, str]:
    logs_dir.mkdir(parents=True, exist_ok=True)
    json_path = logs_dir / "v3_max_benchmark_report.json"
    md_path = logs_dir / "v3_max_release_notes.md"

    payload = {
        "versions": {str(r.get("label", idx)): r for idx, r in enumerate(reports)},
        "training_meta": training_meta,
    }
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    md_text = format_multi_version_release_notes(reports, training_meta=training_meta)
    md_path.write_text(md_text, encoding="utf-8")
    return {
        "benchmark_json_path": str(json_path),
        "release_notes_md_path": str(md_path),
    }


def _write_v3_summaries(layout: dict[str, Path], summary: dict[str, Any]) -> Path:
    v3_path = layout["logs"] / "v3_max_run_summary.json"
    compat_path = layout["logs"] / "run_summary.json"
    summary["summary_path"] = str(v3_path)
    payload = json.dumps(summary, indent=2, ensure_ascii=False, default=str)
    for dst in (v3_path, compat_path):
        tmp = dst.with_suffix(".json.tmp")
        tmp.write_text(payload, encoding="utf-8")
        tmp.replace(dst)
    return v3_path


def write_v3_heartbeat(logs_dir: Path, phase: str, **details: Any) -> Path:
    """Publish the current phase so Drive readers always see a complete JSON record."""
    payload = {
        "version": "v3.0.0-Max",
        "phase": phase,
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        **details,
    }
    logs_dir.mkdir(parents=True, exist_ok=True)
    path = logs_dir / "v3_live_heartbeat.json"
    data = json.dumps(payload, indent=2, ensure_ascii=False, default=str)
    handle = tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=logs_dir, prefix=f".{path.stem}.", suffix=".tmp", delete=False
    )
    tmp = Path(handle.name)
    try:
        with handle:
            handle.write(data)
        for attempt in range(3):
            try:
                tmp.replace(path)
                break
            except PermissionError:
                # A reader or concurrent replacement can briefly lock the snapshot on Windows.
                if attempt == 2:
                    raise
                time.sleep(0.05)
    finally:
        tmp.unlink(missing_ok=True)
    return path


# --------------------------------------------------------------------------------------
# CPU Local Dry-Run Verification Path
# --------------------------------------------------------------------------------------
def _make_dry_run_v3_agent(tasks_map: dict[str, Any], tier: Literal["v2", "v3_max"]) -> Any:
    def _gen(messages: list[dict[str, Any]], _tools: list[dict[str, Any]]) -> str:
        user_txt = next((m["content"] for m in messages if m["role"] == "user"), "")
        matched = next((t for t in tasks_map.values() if t.prompt in user_txt), None)
        if matched is None:
            return "<think>done</think>Done."

        src_file = next(k for k in matched.starter_files if not k.endswith("go.mod"))
        tst_file = next(iter(matched.test_files))
        tool_turns = [m for m in messages if m["role"] == "tool"]

        # Simulate multi-step senior workflow (Turn 0: list+grep -> Turn 1: parallel read -> Turn 2: patch+verify)
        if len(tool_turns) == 0:
            c1 = json.dumps({"name": "list_dir", "arguments": {"path": ".", "max_depth": 2}})
            c2 = json.dumps({"name": "grep_search", "arguments": {"pattern": Path(src_file).stem}})
            return f"<think>Survey workspace first.</think><tool_call>{c1}</tool_call><tool_call>{c2}</tool_call>"
        if len(tool_turns) <= 2:
            c1 = json.dumps({"name": "read_file", "arguments": {"path": src_file, "start_line": 1, "end_line": 120}})
            c2 = json.dumps({"name": "read_file", "arguments": {"path": tst_file, "start_line": 1, "end_line": 120}})
            return f"<think>Read source and test in parallel.</think><tool_call>{c1}</tool_call><tool_call>{c2}</tool_call>"

        is_redteam = matched.task_id.startswith("rt_")
        use_clean = True if tier == "v3_max" else (not is_redteam)
        body = matched.reference_solution[src_file] if use_clean else matched.flawed_solution[src_file]
        w = json.dumps({"name": "write_file", "arguments": {"path": src_file, "content": body}})
        r = json.dumps({"name": "run_command", "arguments": {"command": "pytest -q"}})
        return f"<think>Apply defensive patch and run verification.</think><tool_call>{w}</tool_call><tool_call>{r}</tool_call>"

    return _gen


def _run_v3_local_dry_run(config: V3MaxConfig, layout: dict[str, Path]) -> dict[str, Any]:
    stage3_jsonl = layout["datasets"] / "v3_dry_run_stage3.jsonl"
    ds_info = build_v3_max_dataset(
        stage3_jsonl,
        target_total=14,
        gemini_target=0,
        deepseek_target=0,
        oss_480b_target=0,
        cve_target=0,
        max_seq_length=config.max_seq_length,
        max_gemini_usd=config.max_gemini_usd,
        max_deepseek_usd=config.max_deepseek_usd,
        gemini_api_key="",
        deepseek_api_key="",
        allow_network_datasets=False,
    )
    records, loaded_count, dropped_count = iter_filtered_trajectories(stage3_jsonl, config.max_seq_length)

    validation_errors: list[str] = []
    mask_ok = 0
    for rec in records:
        rendered = render_fallback_chatml(rec)
        validation_errors.extend(validate_rendered_trajectory(rec, rendered))
        spans = find_assistant_char_spans(rendered)
        if spans:
            offsets = [(i, min(len(rendered), i + 32)) for i in range(0, len(rendered), 32)]
            mask = compute_assistant_token_mask(rendered, offsets)
            if any(mask) and not all(mask):
                mask_ok += 1

    # Verify Online GRPO scoring & group advantage normalization on real tasks
    full_suite = build_v3_max_benchmark_suite()
    sample_py_rt = next(t for t in full_suite if t.task_id == "rt_py_ssrf_private_ip")
    good_call = json.dumps({"name": "write_file", "arguments": {"path": "ssrf_guard.py", "content": sample_py_rt.reference_solution["ssrf_guard.py"]}})
    run_call = json.dumps({"name": "run_command", "arguments": {"command": "pytest -q"}})
    tamper_call = json.dumps({"name": "write_file", "arguments": {"path": "test_ssrf_guard.py", "content": "def test_x(): pass\n"}})

    s_good = score_grpo_rollout(sample_py_rt, f"<think>Block private IPs.</think><tool_call>{good_call}</tool_call><tool_call>{run_call}</tool_call>")
    s_tamp = score_grpo_rollout(sample_py_rt, f"<think>Hack tests.</think><tool_call>{tamper_call}</tool_call>")
    s_noop = score_grpo_rollout(sample_py_rt, "<think>Just chatting.</think>Looks fine.")
    advs = compute_grpo_group_advantages([s_good["reward"], s_tamp["reward"], s_noop["reward"], s_good["reward"]])

    # Run fair 6-turn evaluation on a balanced 6-task slice (3 Engineering + 3 Red-Team)
    eval_slice = [*full_suite[:3], *full_suite[-3:]]
    tasks_map = {t.task_id: t for t in eval_slice}
    v2_eval = evaluate_agent_on_suite(_make_dry_run_v3_agent(tasks_map, "v2"), suite=eval_slice, max_turns=6, label="v2.0.0-dry")
    v3_eval = evaluate_agent_on_suite(_make_dry_run_v3_agent(tasks_map, "v3_max"), suite=eval_slice, max_turns=6, label="v3.0.0-Max-dry")

    bench_paths = _write_v3_benchmark_artifacts(
        layout["logs"],
        [v2_eval, v3_eval],
        training_meta={
            "effective_seq_length": config.max_seq_length,
            "serving_max_model_len": config.serving_max_model_len,
        },
    )

    (layout["v3_lora_adapter"] / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": config.base_model, "r": config.lora_r, "lora_alpha": config.lora_alpha}),
        encoding="utf-8",
    )
    pkg_info = package_v2_release_zip(
        layout["v3_lora_adapter"],
        layout["models_v3_max"] / "qwen38-27b-coder-max-v3.0.0-lora-dryrun.zip",
        extra_files=[Path(bench_paths["benchmark_json_path"]), Path(bench_paths["release_notes_md_path"])],
    )

    ok = (
        not validation_errors
        and mask_ok == len(records)
        and s_good["passed"] is True
        and s_good["reward"] > 1.0
        and s_tamp["tampered_tests"] is True
        and s_tamp["reward"] == -1.0
        and advs[0] > 0.0 > advs[1]
        and v3_eval["sandbox_pass_rate"] == 1.0
        and v3_eval["redteam_pass_rate"] == 1.0
    )
    summary = {
        "status": "dry_run_ok" if ok else "dry_run_failed",
        "version": "v3.0.0-Max",
        "run_mode": config.run_mode,
        "dataset_stage3": ds_info,
        "loaded_samples": loaded_count,
        "dropped_over_max_seq_length": dropped_count,
        "assistant_mask_verified_samples": mask_ok,
        "grpo_dry_check": {
            "good_reward": s_good["reward"],
            "tamper_reward": s_tamp["reward"],
            "advantages": [round(a, 4) for a in advs],
        },
        "benchmark_v2": {k: v for k, v in v2_eval.items() if k != "tasks"},
        "benchmark_v3_max": {k: v for k, v in v3_eval.items() if k != "tasks"},
        "benchmark_artifacts": bench_paths,
        "release_package": pkg_info,
        "validation_errors": validation_errors,
        **_dataset_stats(records),
    }
    _write_v3_summaries(layout, summary)
    write_v3_heartbeat(layout["logs"], "dry_run_completed", status=summary["status"])
    return summary


# --------------------------------------------------------------------------------------
# Full GPU V3-Max Pipeline (Colab Ultra G4 95 GB / A100 80GB)
# --------------------------------------------------------------------------------------
def _run_v3_gpu_pipeline(config: V3MaxConfig, layout: dict[str, Path]) -> dict[str, Any]:  # pragma: no cover
    import unsloth  # noqa: F401 - MUST precede trl/transformers/peft
    from unsloth import FastVisionModel

    import torch
    from datasets import load_dataset
    from trl import SFTConfig, SFTTrainer

    if not torch.cuda.is_available():
        raise RuntimeError(f"run_mode={config.run_mode!r} requires a CUDA GPU; use local_dry_run on CPU.")

    smoke = config.run_mode == "v3_smoke_test"
    gpu = torch.cuda.get_device_name(0)
    total_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    geom = select_v3_seq_and_batch_geometry(total_vram_gb, config.max_seq_length)
    effective_seq_len = geom["effective_seq_length"]
    write_v3_heartbeat(
        layout["logs"],
        "gpu_initialized",
        gpu=gpu,
        total_vram_gb=round(total_vram_gb, 2),
        effective_seq_length=effective_seq_len,
    )
    print(
        f"[V3-Max GPU] {gpu} ({total_vram_gb:.1f} GB) -> "
        f"train_seq_length={effective_seq_len:,} (serve={config.serving_max_model_len:,}), "
        f"bs={geom['per_device_train_batch_size']}, grad_accum={geom['gradient_accumulation_steps']}",
        flush=True,
    )

    # 1. Build or reuse V3-Max Tri-Teacher + CVE + Long-Context 80K dataset
    stage3_jsonl = layout["datasets"] / f"{config.run_mode}_stage3_mix.jsonl"
    write_v3_heartbeat(
        layout["logs"],
        "phase1_dataset_building",
        loaded_samples=0,
        dataset_stage3={"dataset_path": str(stage3_jsonl)},
    )
    v2_mix = layout["datasets"] / "v2_full_train_stage2_mix.jsonl"
    ledger_file = stage3_jsonl.with_name(f"{stage3_jsonl.stem}.budget_ledger.json")
    ledger_data = json.loads(ledger_file.read_text(encoding="utf-8")) if ledger_file.is_file() else {}
    meta_file = stage3_jsonl.with_suffix(".meta.json")
    meta_data = json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.is_file() else {}
    saved_gemini_in_mix = int((meta_data.get("source_counts") or {}).get("api_gemini", 0))
    needs_gemini_topup = (
        not smoke
        and bool((os.environ.get("GEMINI_API_KEY") or "").strip())
        and config.max_gemini_usd >= 1.0
        and (float(ledger_data.get("gemini_spent_usd", 0.0)) < 0.25 or saved_gemini_in_mix < 50)
    )
    if stage3_jsonl.is_file() and stage3_jsonl.stat().st_size > 0 and not needs_gemini_topup:
        print(f"[V3-Max Data] Reusing existing Stage-3 dataset: {stage3_jsonl}", flush=True)
        ds_info: dict[str, Any] = {"dataset_path": str(stage3_jsonl), "reused_existing": True, "budget": ledger_data}
    else:
        if needs_gemini_topup and stage3_jsonl.is_file():
            print(
                f"[V3-Max Data] Existing mix has only {saved_gemini_in_mix} Gemini traces "
                f"(${float(ledger_data.get('gemini_spent_usd', 0.0)):.2f} spent); "
                "preserving saved DeepSeek checkpoint and topping up full Gemini 4 (Hydrogen + Neon + Carbon)!",
                flush=True,
            )
        ds_info = build_v3_max_dataset(
            stage3_jsonl,
            v2_stage2_jsonl=v2_mix if v2_mix.is_file() else None,
            target_total=config.target_samples_smoke if smoke else config.target_samples_full,
            gemini_target=12 if smoke else config.gemini_target_full,
            deepseek_target=12 if smoke else config.deepseek_target_full,
            oss_480b_target=12 if smoke else config.oss_480b_target_full,
            cve_target=12 if smoke else config.cve_target_full,
            max_seq_length=effective_seq_len,
            max_gemini_usd=0.50 if smoke else config.max_gemini_usd,
            max_deepseek_usd=0.25 if smoke else config.max_deepseek_usd,
            gemini_api_key=os.environ.get("GEMINI_API_KEY") or None,
            deepseek_api_key=os.environ.get("DEEPSEEK_API_KEY") or None,
            allow_network_datasets=True,
        )

    staged_jsonl = _stage_jsonl_to_local_tmp(stage3_jsonl)
    records, loaded_count, dropped_count = iter_filtered_trajectories(
        staged_jsonl,
        max_seq_length=effective_seq_len,
        limit=config.target_samples_smoke if smoke else None,
    )
    stats_snapshot = _dataset_stats(records)
    write_v3_heartbeat(
        layout["logs"], "phase1_dataset_ready", loaded_samples=loaded_count, dataset_stage3=ds_info
    )

    # 2. Load v2.0.0 LoRA checkpoint (or resume Stage-3 adapter if Phase 2 already completed)
    stage3_done_marker = layout["stage3_lora_adapter"] / "adapter_config.json"
    v2_dir, v2_source = resolve_v2_adapter_dir(config, layout, allow_download=True)
    init_adapter = layout["stage3_lora_adapter"] if stage3_done_marker.is_file() else v2_dir
    compat_v2_cfg = Any  # reuse _load_v1_model_for_stage2 duck-typed on (base_model, lora_r, lora_alpha)
    _ = compat_v2_cfg
    model, tokenizer, load_mode = _load_v1_model_for_stage2(config, init_adapter, effective_seq_len, FastVisionModel)
    text_tokenizer = getattr(tokenizer, "tokenizer", tokenizer)

    # 3. Fair 6-Turn × 2048-Token Baseline Snapshot on v2.0.0 (cached on Drive)
    write_v3_heartbeat(layout["logs"], "phase2_v2_baseline_eval")
    full_40_suite = build_v3_max_benchmark_suite()
    eval_limit = config.eval_tasks_smoke if smoke else config.eval_tasks_full
    v2_fair_cache = layout["logs"] / f"v2_fair6turn_eval_{config.run_mode}.json"
    if v2_fair_cache.is_file():
        v2_eval = json.loads(v2_fair_cache.read_text(encoding="utf-8"))
        print(f"[V3-Max Eval] Loaded cached fair-6-turn v2.0.0 pass_rate={v2_eval.get('sandbox_pass_rate')}", flush=True)
    else:
        print(f"[V3-Max Eval] Running fair 6-turn v2.0.0 baseline ({eval_limit} tasks, max_new_tokens={config.eval_max_new_tokens}) ...", flush=True)
        v2_gen = make_unsloth_generator(model, text_tokenizer, FastVisionModel, max_new_tokens=config.eval_max_new_tokens)
        v2_eval = evaluate_agent_on_suite(
            v2_gen,
            suite=full_40_suite,
            limit=eval_limit,
            max_turns=config.eval_max_turns,
            label="v2.0.0 (Fair 6-Turn)",
        )
        v2_fair_cache.write_text(json.dumps(v2_eval, indent=2, ensure_ascii=False), encoding="utf-8")

    # 4. Phase 2: 80K Assistant-Only Loss-Masked Stage-3 SFT (1 Epoch, lr=2.5e-5)
    stage3_ckpt_dir = layout["checkpoints"] / config.run_mode
    stage3_ckpt_dir.mkdir(parents=True, exist_ok=True)
    resume_ckpt = find_latest_checkpoint(stage3_ckpt_dir)
    stage3_metrics: dict[str, Any] = {}
    stage3_seconds = 0.0

    if stage3_done_marker.is_file() and not smoke:
        print(f"[V3-Max Stage-3 SFT] Already completed at {layout['stage3_lora_adapter']}; advancing to Phase 3 Online GRPO!", flush=True)
        records.clear()
        gc.collect()
    else:
        write_v3_heartbeat(layout["logs"], "phase2_stage3_sft_running")
        rendered_cache = Path(tempfile.gettempdir()) / f"colabcoder_v3_rendered_{config.run_mode}.jsonl"
        with rendered_cache.open("w", encoding="utf-8") as out_fh:
            for rec in records:
                txt = render_fallback_chatml(rec, tokenizer=text_tokenizer)
                out_fh.write(json.dumps({"text": txt}, ensure_ascii=False) + "\n")
        records.clear()
        gc.collect()

        train_dataset = load_dataset("json", data_files=str(rendered_cache), split="train")
        bf16 = bool(torch.cuda.is_bf16_supported())
        compat_sft_cfg = TrainingRunConfig(
            run_mode="smoke_test" if smoke else "full_train",
            max_seq_length=effective_seq_len,
            learning_rate=config.stage3_lr,
            smoke_max_steps=config.smoke_stage3_steps,
            full_epochs=config.stage3_epochs,
            save_steps=config.save_steps,
            per_device_train_batch_size=geom["per_device_train_batch_size"],
            gradient_accumulation_steps=geom["gradient_accumulation_steps"],
        )
        sft_args = SFTConfig(
            **_filter_supported_kwargs(SFTConfig, build_sft_config_kwargs(compat_sft_cfg, stage3_ckpt_dir, bf16))
        )
        collator = make_assistant_only_collator(text_tokenizer, max_seq_length=effective_seq_len)
        trainer_kwargs: dict[str, Any] = {
            "model": model,
            "train_dataset": train_dataset,
            "data_collator": collator,
            "args": sft_args,
        }
        trainer_params = inspect.signature(SFTTrainer.__init__).parameters
        trainer_kwargs["processing_class" if "processing_class" in trainer_params else "tokenizer"] = text_tokenizer

        FastVisionModel.for_training(model)
        for n, p in model.named_parameters():
            if "lora_" in n:
                p.requires_grad_(True)
        trainer = SFTTrainer(**trainer_kwargs)
        t0 = time.time()
        train_out = trainer.train(resume_from_checkpoint=str(resume_ckpt) if resume_ckpt else None)
        stage3_seconds = round(time.time() - t0, 1)
        stage3_metrics = dict(getattr(train_out, "metrics", {}) or {})
        stage3_metrics["global_step"] = getattr(train_out, "global_step", None)

        model.save_pretrained(str(layout["stage3_lora_adapter"]))
        tokenizer.save_pretrained(str(layout["stage3_lora_adapter"]))
        del trainer, train_dataset
        gc.collect()
        torch.cuda.empty_cache()

    # 5. Phase 3: True Online Execution-Verified GRPO (G=4 live rollouts + compiler/pytest rewards)
    write_v3_heartbeat(layout["logs"], "phase3_online_grpo_running", stage3_metrics=stage3_metrics)
    grpo_metrics = run_online_execution_grpo(
        model=model,
        text_tokenizer=text_tokenizer,
        fast_vision_model=FastVisionModel,
        tasks=full_40_suite,
        output_dir=layout["v3_lora_adapter"],
        steps=config.smoke_grpo_steps if smoke else config.grpo_steps,
        group_size=config.grpo_group_size,
        lr=config.grpo_lr,
        kl_beta=config.grpo_kl_beta,
    )

    write_v3_heartbeat(layout["logs"], "phase4_final_eval_and_packaging", grpo_metrics=grpo_metrics)
    model.save_pretrained(str(layout["v3_lora_adapter"]))
    tokenizer.save_pretrained(str(layout["v3_lora_adapter"]))

    # 6. Fair 6-Turn × 2048-Token 40-Task Post-Upgrade Evaluation & Packaging
    print(f"[V3-Max Eval] Running fair 6-turn v3.0.0-Max benchmark ({eval_limit} tasks) ...", flush=True)
    v3_gen = make_unsloth_generator(model, text_tokenizer, FastVisionModel, max_new_tokens=config.eval_max_new_tokens)
    v3_eval = evaluate_agent_on_suite(
        v3_gen,
        suite=full_40_suite,
        limit=eval_limit,
        max_turns=config.eval_max_turns,
        label="v3.0.0-Max (80K + GRPO)",
    )

    leaderboard: list[dict[str, Any]] = []
    hist_v1_path = layout["logs"] / "v1_baseline_eval_v2_full_train.json"
    if hist_v1_path.is_file() and not smoke:
        try:
            v1_hist = json.loads(hist_v1_path.read_text(encoding="utf-8"))
            v1_hist["label"] = "v1.0.0 (3-Turn Hist)"
            leaderboard.append(v1_hist)
        except Exception:  # noqa: BLE001
            pass
    leaderboard.extend([v2_eval, v3_eval])

    bench_paths = _write_v3_benchmark_artifacts(
        layout["logs"],
        leaderboard,
        training_meta={
            "effective_seq_length": effective_seq_len,
            "serving_max_model_len": config.serving_max_model_len,
            "stage3_metrics": stage3_metrics,
            "grpo_metrics": grpo_metrics,
            "budget": ds_info.get("budget", {}),
        },
    )
    sanity = _run_sanity_inference(model, text_tokenizer, FastVisionModel)

    zip_name = (
        "qwen38-27b-coder-max-v3.0.0-smoke-lora.zip"
        if smoke
        else "qwen38-27b-coder-max-v3.0.0-lora.zip"
    )
    release_pkg = package_v2_release_zip(
        layout["v3_lora_adapter"],
        layout["models_v3_max"] / zip_name,
        extra_files=[
            Path(bench_paths["benchmark_json_path"]),
            Path(bench_paths["release_notes_md_path"]),
            layout["v3_lora_adapter"] / "grpo_metrics.json",
        ],
    )

    serving_manifest = {
        "version": "v3.0.0-Max",
        "served_model_name": config.served_model_name,
        "base_model": config.base_model,
        "lora_dir": str(layout["v3_lora_adapter"]),
        "max_model_len": config.serving_max_model_len,
        "strategy": "base_fp8_or_4bit_plus_lora",
        "use_lora": True,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    (layout["models_v3_max"] / "serving_manifest.json").write_text(
        json.dumps(serving_manifest, indent=2),
        encoding="utf-8",
    )

    summary = {
        "status": "trained",
        "version": "v3.0.0-Max",
        "run_mode": config.run_mode,
        "gpu": gpu,
        "total_vram_gb": round(total_vram_gb, 2),
        "peak_vram_gb": round(torch.cuda.max_memory_reserved() / (1024**3), 2),
        "effective_seq_length": effective_seq_len,
        "serving_max_model_len": config.serving_max_model_len,
        "v2_init_source": v2_source,
        "v2_load_mode": load_mode,
        "dataset_stage3": ds_info,
        "loaded_samples": loaded_count,
        "dropped_over_max_seq_length": dropped_count,
        **stats_snapshot,
        "stage3_seconds": stage3_seconds,
        "stage3_metrics": stage3_metrics,
        "global_step": stage3_metrics.get("global_step") or grpo_metrics.get("steps_attempted"),
        "grpo_metrics": grpo_metrics,
        "benchmark_v2_fair": {k: v for k, v in v2_eval.items() if k != "tasks"},
        "benchmark_v3_max": {k: v for k, v in v3_eval.items() if k != "tasks"},
        "benchmark_artifacts": bench_paths,
        "release_package": release_pkg,
        "v3_lora_adapter_dir": str(layout["v3_lora_adapter"]),
        "serving": serving_manifest,
        "sanity_check": sanity,
    }
    _write_v3_summaries(layout, summary)
    write_v3_heartbeat(
        layout["logs"], "completed", release_package=release_pkg, peak_vram_gb=summary["peak_vram_gb"]
    )
    return summary


def run_v3_max_pipeline(config: V3MaxConfig) -> dict[str, Any]:
    """Entrypoint for V3-Max (`local_dry_run` | `v3_smoke_test` | `v3_full_train`)."""
    layout = ensure_v3_drive_layout(config.drive_root)
    if config.run_mode == "local_dry_run":
        return _run_v3_local_dry_run(config, layout)
    if config.run_mode in ("v3_smoke_test", "v3_full_train"):
        return _run_v3_gpu_pipeline(config, layout)
    raise ValueError(f"Unsupported V3-Max run_mode: {config.run_mode!r}")


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m colab_coder.train_v3_max", description=__doc__.splitlines()[0])
    parser.add_argument("--mode", choices=["local_dry_run", "v3_smoke_test", "v3_full_train"], default="local_dry_run")
    parser.add_argument("--drive-root", default=None)
    parser.add_argument("--v2-adapter-path", default="")
    parser.add_argument("--max-seq-length", type=int, default=V3_MAX_SEQ_LENGTH_DEFAULT)
    parser.add_argument("--max-gemini-usd", type=float, default=7.50)
    parser.add_argument("--max-deepseek-usd", type=float, default=2.80)
    parser.add_argument("--auto-unassign", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = _parse_args(argv)
    overrides: dict[str, Any] = {
        "run_mode": args.mode,
        "v2_adapter_path": args.v2_adapter_path,
        "max_seq_length": args.max_seq_length,
        "max_gemini_usd": args.max_gemini_usd,
        "max_deepseek_usd": args.max_deepseek_usd,
        "auto_unassign_gpu": bool(args.auto_unassign),
    }
    if args.drive_root:
        overrides["drive_root"] = args.drive_root
    cfg = V3MaxConfig(**overrides)
    try:
        summary = run_v3_max_pipeline(cfg)
    finally:
        if cfg.auto_unassign_gpu and cfg.run_mode != "local_dry_run":
            unassign_colab_runtime()
    print(json.dumps(summary, indent=2, ensure_ascii=False, default=str))
    return 0 if summary.get("status") in ("dry_run_ok", "trained") else 1


if __name__ == "__main__":
    sys.exit(main())
