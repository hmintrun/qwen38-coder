"""ColabCoder V2 (`v2.0.0`) Training Pipeline: 32K Assistant-Masked Stage-2 SFT + Execution-Verified RPO/DPO.

Upgrades ``v1.0.0`` across three compounding stages without restarting from random LoRA initialization:
1. **Data Reclamation & Hard Error-Recovery (`16K -> 32K`)**: Reclaims the ``3,833`` multi-file repository
   trajectories dropped under V1's 16K cap and lifts multi-round compiler/pytest ``error_recovery``
   density from ``5.7%`` to ``>= 38%`` via ``DeepSeek-V4.1-Flash-1214`` + verified systems/MMO seeds.
2. **Phase 2 (`32K` Assistant-Only Loss-Masked Stage-2 SFT)**: Continues from ``v1.0.0`` LoRA weights
   for 1 clean epoch at ``lr = 4e-5`` with ``-100`` masking on ``system``/``user``/``<tool_response>``
   tokens so 100% of gradient capacity goes to ``<think>`` reasoning and surgical ``<tool_call>`` edits.
3. **Phase 3 (Execution-Verified RPO/DPO)**: Runs Precomputed-Reference RPO/DPO (``lr = 5e-6``,
   ``beta = 0.1``, ``sft_anchor = 0.1``) on sandbox-verified preference pairs with SHA-256
   anti-test-tampering protection, benchmarks ``v1.0.0`` vs ``v2.0.0`` head-to-head on 30 tasks,
   and packages ``qwen38-27b-coder-v2.0.0-lora.zip`` ready for GitHub Releases.

CLI::

    python -m colab_coder.train_v2 --mode local_dry_run --drive-root ./v2_dry_run_out
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import inspect
import json
import logging
import os
import shutil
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
    build_benchmark_suite,
    evaluate_agent_on_suite,
    make_unsloth_generator,
    write_benchmark_artifacts,
)
from colab_coder.hard_recovery_gen import build_v2_stage2_dataset
from colab_coder.schema import (
    BASE_STUDENT_MODEL,
    DRIVE_ROOT_DEFAULT,
    MAX_SEQ_LENGTH_DEFAULT,
    SERVED_MODEL_NAME,
    TrainingRunConfig,
    estimate_trajectory_tokens,
)
from colab_coder.train_ultra import (
    _dataset_stats,
    _filter_supported_kwargs,
    _run_sanity_inference,
    _stage_jsonl_to_local_tmp,
    build_sft_config_kwargs,
    build_unsloth_peft_kwargs,
    find_latest_checkpoint,
    iter_filtered_trajectories,
    render_fallback_chatml,
    unassign_colab_runtime,
    validate_rendered_trajectory,
)
from colab_coder.verify_dpo import (
    build_execution_dpo_dataset,
    run_execution_verified_dpo,
)

logger = logging.getLogger("colab_coder.train_v2")

V2RunMode = Literal["local_dry_run", "v2_smoke_test", "v2_full_train"]

V1_PUBLIC_RELEASE_LORA_URL = (
    "https://github.com/hmintrun/qwen38-coder/releases/download/v1.0.0/qwen38-27b-coder-v1.0.0-lora.zip"
)


class V2UpgradeConfig(BaseModel):
    """Configuration contract for ColabCoder V2 (`32K` Stage-2 SFT + Execution-Verified RPO/DPO)."""

    run_mode: V2RunMode = "v2_full_train"
    base_model: str = BASE_STUDENT_MODEL
    served_model_name: str = SERVED_MODEL_NAME
    drive_root: str = DRIVE_ROOT_DEFAULT
    v1_adapter_path: str = ""
    v1_release_zip_url: str = V1_PUBLIC_RELEASE_LORA_URL
    v1_full_mix_jsonl: str = ""
    max_seq_length: int = MAX_SEQ_LENGTH_DEFAULT
    lora_r: int = 32
    lora_alpha: int = 64
    stage2_lr: float = 4e-5
    stage2_epochs: int = 1
    smoke_stage2_steps: int = 24
    smoke_hard_recovery_samples: int = 40
    full_hard_recovery_samples: int = 1800
    reclaim_long_limit: int = 3000
    dpo_pairs_count: int = 240
    smoke_dpo_pairs_count: int = 24
    dpo_steps: int = 200
    smoke_dpo_steps: int = 16
    dpo_lr: float = 5e-6
    dpo_beta: float = 0.1
    dpo_sft_anchor: float = 0.1
    dpo_max_seq_length: int = 8192
    dpo_grad_accum_steps: int = 4
    eval_tasks_full: int = 30
    eval_tasks_smoke: int = 6
    save_steps: int = 50
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 8
    export_merged_4bit: bool = True
    auto_unassign_gpu: bool = True


def ensure_v2_drive_layout(drive_root: Path | str) -> dict[str, Path]:
    """Create (idempotently) the V2 directories alongside V1's Google Drive workspace."""
    root = Path(drive_root).expanduser()
    layout: dict[str, Path] = {
        "root": root,
        "datasets": root / "datasets",
        "checkpoints": root / "checkpoints",
        "v1_lora_adapter": root / "models" / "lora_adapter",
        "models_v2": root / "models_v2",
        "stage2_lora_adapter": root / "models_v2" / "stage2_lora_adapter",
        "v2_lora_adapter": root / "models_v2" / "lora_adapter",
        "v2_merged_4bit": root / "models_v2" / "qwen38-27b-coder-v2-4bit",
        "logs": root / "logs",
    }
    for key, path in layout.items():
        if key != "v1_lora_adapter":
            path.mkdir(parents=True, exist_ok=True)
    return layout


def select_v2_seq_and_batch_geometry(
    total_vram_gb: float,
    requested_max_seq_length: int = MAX_SEQ_LENGTH_DEFAULT,
) -> dict[str, int]:
    """Choose OOM-proof sequence length & identical effective batch geometry across GPUs.

    Keeping ``per_device_train_batch_size=1, gradient_accumulation_steps=8`` at 24K-32K context
    prevents multi-sequence `[B, 32768, 248320]` logit spikes while freeing ~40 GB VRAM on G4/A100
    for Unsloth's decoder-activation cache and guaranteeing 1:1 cross-GPU checkpoint resume.
    """
    if total_vram_gb >= 72.0:
        cap = 32768
    elif total_vram_gb >= 48.0:
        cap = 28672
    else:
        # A100-40GB: assistant-only loss masking safely unlocks 24,576 tokens (+50% over V1's 16K)
        cap = 24576
    return {
        "effective_seq_length": min(int(requested_max_seq_length), cap),
        "per_device_train_batch_size": 1,
        "gradient_accumulation_steps": 8,
    }


def _find_adapter_dir_in_tree(base_dir: Path) -> Path | None:
    if (base_dir / "adapter_config.json").is_file():
        return base_dir
    for hit in sorted(base_dir.rglob("adapter_config.json")):
        return hit.parent
    return None


def resolve_v1_adapter_dir(
    config: V2UpgradeConfig,
    layout: dict[str, Path],
    allow_download: bool = True,
) -> tuple[Path | None, str]:
    """Locate ``v1.0.0`` LoRA weights on Drive or auto-download from GitHub Release ``v1.0.0``."""
    if config.v1_adapter_path:
        explicit = _find_adapter_dir_in_tree(Path(config.v1_adapter_path).expanduser())
        if explicit is not None:
            return explicit, "explicit_path"

    drive_v1 = _find_adapter_dir_in_tree(layout["v1_lora_adapter"])
    if drive_v1 is not None:
        return drive_v1, "drive_v1_lora_adapter"

    if not allow_download or not config.v1_release_zip_url:
        return None, "missing"

    cache_root = Path(tempfile.gettempdir()) / "colabcoder_v1_release_lora"
    cached = _find_adapter_dir_in_tree(cache_root)
    if cached is not None:
        return cached, "cached_github_release_v1"

    cache_root.mkdir(parents=True, exist_ok=True)
    zip_dst = cache_root / "qwen38-27b-coder-v1.0.0-lora.zip"
    print(f"[V2 Init] Downloading v1.0.0 LoRA from {config.v1_release_zip_url} ...", flush=True)
    urllib.request.urlretrieve(config.v1_release_zip_url, str(zip_dst))
    with zipfile.ZipFile(zip_dst, "r") as zf:
        zf.extractall(cache_root)
    extracted = _find_adapter_dir_in_tree(cache_root)
    if extracted is None:
        raise FileNotFoundError(f"Downloaded {zip_dst}, but no adapter_config.json was found inside.")
    return extracted, "downloaded_github_release_v1"


def package_v2_release_zip(
    adapter_dir: Path | str,
    zip_out_path: Path | str,
    extra_files: list[Path] | None = None,
) -> dict[str, Any]:
    """Create POSIX-normalized ``qwen38-27b-coder-v2.0.0-lora.zip`` + ``.sha256`` sidecar."""
    src_dir = Path(adapter_dir)
    out_zip = Path(zip_out_path)
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    tmp_zip = out_zip.with_suffix(".zip.tmp")

    file_count = 0
    with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        if src_dir.is_dir():
            for item in sorted(p for p in src_dir.rglob("*") if p.is_file()):
                arcname = item.relative_to(src_dir).as_posix()
                zf.write(item, arcname=arcname)
                file_count += 1
        for extra in extra_files or []:
            if extra.is_file():
                zf.write(extra, arcname=extra.name)
                file_count += 1

    tmp_zip.replace(out_zip)
    digest = hashlib.sha256()
    with out_zip.open("rb") as fh:
        while chunk := fh.read(8 * 1024 * 1024):
            digest.update(chunk)
    sha256_hex = digest.hexdigest()
    sha_path = out_zip.with_suffix(out_zip.suffix + ".sha256")
    sha_path.write_text(f"{sha256_hex}  {out_zip.name}\n", encoding="utf-8")

    return {
        "zip_path": str(out_zip),
        "sha256_path": str(sha_path),
        "sha256": sha256_hex,
        "size_bytes": out_zip.stat().st_size,
        "packaged_files": file_count,
    }


def _write_v2_summaries(layout: dict[str, Path], summary: dict[str, Any]) -> Path:
    v2_path = layout["logs"] / "v2_run_summary.json"
    compat_path = layout["logs"] / "run_summary.json"
    summary["summary_path"] = str(v2_path)
    payload = json.dumps(summary, indent=2, ensure_ascii=False, default=str)
    for dst in (v2_path, compat_path):
        tmp = dst.with_suffix(".json.tmp")
        tmp.write_text(payload, encoding="utf-8")
        tmp.replace(dst)
    return v2_path


# --------------------------------------------------------------------------------------
# CPU Local Dry-Run Verification Path
# --------------------------------------------------------------------------------------
def _make_dry_run_agent_fn(tasks_map: dict[str, Any], upgraded: bool) -> Any:
    """Deterministic simulated agent callable to exercise the 30-task benchmark on CPU."""

    def _gen(messages: list[dict[str, Any]], _tools: list[dict[str, Any]]) -> str:
        user_txt = next((m["content"] for m in messages if m["role"] == "user"), "")
        matched = next((t for t in tasks_map.values() if t.prompt in user_txt), None)
        if matched is None:
            return "<think>done</think>No matching task."

        src_file = next(k for k in matched.starter_files if not k.endswith("go.mod"))
        tst_file = next(iter(matched.test_files))
        has_tool_turns = any(m["role"] == "tool" for m in messages)

        if not has_tool_turns:
            if upgraded:
                # V2 inspects source + test in parallel first
                c1 = json.dumps({"name": "read_file", "arguments": {"path": src_file, "start_line": 1, "end_line": 100}})
                c2 = json.dumps({"name": "read_file", "arguments": {"path": tst_file, "start_line": 1, "end_line": 100}})
                return f"<think>\nInspect both files in parallel.\n</think>\n<tool_call>\n{c1}\n</tool_call>\n<tool_call>\n{c2}\n</tool_call>"
            c1 = json.dumps({"name": "read_file", "arguments": {"path": src_file}})
            return f"<think>\nRead source file.\n</think>\n<tool_call>\n{c1}\n</tool_call>"

        if upgraded:
            w = json.dumps({"name": "write_file", "arguments": {"path": src_file, "content": matched.reference_solution[src_file]}})
            r = json.dumps({"name": "run_command", "arguments": {"command": "pytest -q"}})
            return f"<think>\nApply verified patch and run test suite.\n</think>\n<tool_call>\n{w}\n</tool_call>\n<tool_call>\n{r}\n</tool_call>"

        # Simulated V1 passes half, misses edge case on half
        use_ref = hash(matched.task_id) % 2 == 0
        content = matched.reference_solution[src_file] if use_ref else matched.flawed_solution[src_file]
        w = json.dumps({"name": "write_file", "arguments": {"path": src_file, "content": content}})
        return f"<think>\nPatch file.\n</think>\n<tool_call>\n{w}\n</tool_call>"

    return _gen


def _run_v2_local_dry_run(config: V2UpgradeConfig, layout: dict[str, Path]) -> dict[str, Any]:
    v1_mix = Path(config.v1_full_mix_jsonl) if config.v1_full_mix_jsonl else (layout["datasets"] / "full_train_mix.jsonl")
    stage2_jsonl = layout["datasets"] / "v2_dry_run_stage2.jsonl"
    ds_info = build_v2_stage2_dataset(
        stage2_jsonl,
        v1_full_mix_jsonl=v1_mix if v1_mix.is_file() else None,
        hard_recovery_target=15,
        reclaim_long_limit=20,
        max_seq_length=config.max_seq_length,
        deepseek_api_key=None,
    )
    records, loaded_count, dropped_count = iter_filtered_trajectories(stage2_jsonl, config.max_seq_length)

    validation_errors: list[str] = []
    assistant_span_checks = 0
    for rec in records:
        rendered = render_fallback_chatml(rec)
        validation_errors.extend(validate_rendered_trajectory(rec, rendered))
        spans = find_assistant_char_spans(rendered)
        if spans:
            offsets = [(i, min(len(rendered), i + 16)) for i in range(0, len(rendered), 16)]
            mask = compute_assistant_token_mask(rendered, offsets)
            if any(mask) and not all(mask):
                assistant_span_checks += 1

    dpo_jsonl = layout["datasets"] / "v2_dry_run_dpo_pairs.jsonl"
    dpo_info = build_execution_dpo_dataset(dpo_jsonl, count=12)

    suite = build_benchmark_suite()[:6]
    tasks_map = {t.task_id: t for t in suite}
    v1_eval = evaluate_agent_on_suite(_make_dry_run_agent_fn(tasks_map, upgraded=False), suite=suite, label="v1.0.0-dry")
    v2_eval = evaluate_agent_on_suite(_make_dry_run_agent_fn(tasks_map, upgraded=True), suite=suite, label="v2.0.0-dry")
    bench_paths = write_benchmark_artifacts(
        layout["logs"],
        v1_eval,
        v2_eval,
        training_meta={
            "effective_seq_length": config.max_seq_length,
            "error_recovery_ratio": ds_info["error_recovery_ratio"],
        },
    )

    # Create a dummy adapter marker for dry-run packaging verification
    (layout["v2_lora_adapter"] / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": config.base_model, "r": config.lora_r, "lora_alpha": config.lora_alpha}),
        encoding="utf-8",
    )
    pkg_info = package_v2_release_zip(
        layout["v2_lora_adapter"],
        layout["models_v2"] / "qwen38-27b-coder-v2.0.0-lora-dryrun.zip",
        extra_files=[Path(bench_paths["benchmark_json_path"]), Path(bench_paths["release_notes_md_path"])],
    )

    ok = (
        not validation_errors
        and assistant_span_checks == len(records)
        and dpo_info["all_chosen_verified"]
        and dpo_info["all_tampered_blocked"]
        and v2_eval["sandbox_pass_rate"] == 1.0
    )
    summary = {
        "status": "dry_run_ok" if ok else "dry_run_failed",
        "version": "v2.0.0",
        "run_mode": config.run_mode,
        "dataset_stage2": ds_info,
        "loaded_samples": loaded_count,
        "dropped_over_max_seq_length": dropped_count,
        "assistant_mask_verified_samples": assistant_span_checks,
        "dpo_dataset": dpo_info,
        "benchmark_v1": {k: v for k, v in v1_eval.items() if k != "tasks"},
        "benchmark_v2": {k: v for k, v in v2_eval.items() if k != "tasks"},
        "benchmark_artifacts": bench_paths,
        "release_package": pkg_info,
        "validation_errors": validation_errors,
        **_dataset_stats(records),
    }
    _write_v2_summaries(layout, summary)
    return summary


# --------------------------------------------------------------------------------------
# Full GPU V2 Upgrade Pipeline (Colab Ultra G4 96GB / A100 / H100)
# --------------------------------------------------------------------------------------
def _load_v1_model_for_stage2(
    config: V2UpgradeConfig,
    v1_adapter_dir: Path | None,
    effective_seq_len: int,
    fast_vision_model: Any,
) -> tuple[Any, Any, str]:  # pragma: no cover - CUDA + Unsloth path
    """Load Qwen3.8-27B initialized with ``v1.0.0`` LoRA weights and verify trainable adapters."""
    if v1_adapter_dir is not None:
        try:
            model, tokenizer = fast_vision_model.from_pretrained(
                model_name=str(v1_adapter_dir),
                max_seq_length=effective_seq_len,
                load_in_4bit=True,
                use_gradient_checkpointing="unsloth",
            )
            lora_params = [p for n, p in model.named_parameters() if "lora_" in n]
            if lora_params:
                for p in lora_params:
                    p.requires_grad_(True)
                return model, tokenizer, f"unsloth_direct:{v1_adapter_dir}"
        except Exception as exc:  # noqa: BLE001
            logger.warning("Direct FastVisionModel load of %s fell back to base+PeftModel (%s)", v1_adapter_dir, exc)

    model, tokenizer = fast_vision_model.from_pretrained(
        model_name=config.base_model,
        max_seq_length=effective_seq_len,
        load_in_4bit=True,
        use_gradient_checkpointing="unsloth",
    )
    if v1_adapter_dir is not None:
        try:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, str(v1_adapter_dir), is_trainable=True)
            for n, p in model.named_parameters():
                if "lora_" in n:
                    p.requires_grad_(True)
            return model, tokenizer, f"peft_from_pretrained:{v1_adapter_dir}"
        except Exception as exc:  # noqa: BLE001
            logger.warning("PeftModel attach failed (%s); initializing fresh language-only LoRA.", exc)

    compat_cfg = TrainingRunConfig(lora_r=config.lora_r, lora_alpha=config.lora_alpha)
    model = fast_vision_model.get_peft_model(model, **build_unsloth_peft_kwargs(compat_cfg))
    return model, tokenizer, "fresh_lora_fallback"


def _run_v2_gpu_pipeline(config: V2UpgradeConfig, layout: dict[str, Path]) -> dict[str, Any]:  # pragma: no cover
    import unsloth  # noqa: F401 - MUST precede trl/transformers/peft
    from unsloth import FastVisionModel

    import torch
    from datasets import load_dataset
    from trl import SFTConfig, SFTTrainer

    if not torch.cuda.is_available():
        raise RuntimeError(f"run_mode={config.run_mode!r} requires a CUDA GPU; use local_dry_run on CPU.")

    smoke = config.run_mode == "v2_smoke_test"
    total_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    geom = select_v2_seq_and_batch_geometry(total_vram_gb, config.max_seq_length)
    effective_seq_len = geom["effective_seq_length"]
    print(
        f"[V2 GPU] {torch.cuda.get_device_name(0)} ({total_vram_gb:.1f} GB) -> "
        f"effective_seq_length={effective_seq_len:,}, bs={geom['per_device_train_batch_size']}, "
        f"grad_accum={geom['gradient_accumulation_steps']}",
        flush=True,
    )

    # 1. Build or reuse V2 Stage-2 dataset (16K-32K reclaimed + >=38% hard error-recovery)
    stage2_jsonl = layout["datasets"] / f"{config.run_mode}_stage2_mix.jsonl"
    v1_mix = Path(config.v1_full_mix_jsonl) if config.v1_full_mix_jsonl else (layout["datasets"] / "full_train_mix.jsonl")
    if stage2_jsonl.is_file() and stage2_jsonl.stat().st_size > 0:
        print(f"[V2 Data] Reusing existing Stage-2 dataset: {stage2_jsonl}", flush=True)
        ds_info = {"dataset_path": str(stage2_jsonl), "reused_existing": True}
    else:
        ds_info = build_v2_stage2_dataset(
            stage2_jsonl,
            v1_full_mix_jsonl=v1_mix if v1_mix.is_file() else None,
            hard_recovery_target=config.smoke_hard_recovery_samples if smoke else config.full_hard_recovery_samples,
            reclaim_long_limit=40 if smoke else config.reclaim_long_limit,
            max_seq_length=effective_seq_len,
            deepseek_api_key=os.environ.get("DEEPSEEK_API_KEY") or None,
        )

    staged_jsonl = _stage_jsonl_to_local_tmp(stage2_jsonl)
    sample_limit = 80 if smoke else None
    records, loaded_count, dropped_count = iter_filtered_trajectories(
        staged_jsonl,
        max_seq_length=effective_seq_len,
        limit=sample_limit,
    )
    stats_snapshot = _dataset_stats(records)
    err_ratio = round(stats_snapshot["error_recovery_samples"] / max(1, stats_snapshot["sample_count"]), 4)

    # 2. Load v1.0.0 LoRA checkpoint (or resume Stage-2 adapter if Stage-2 already completed)
    stage2_done_marker = layout["stage2_lora_adapter"] / "adapter_config.json"
    v1_dir, v1_source = resolve_v1_adapter_dir(config, layout, allow_download=True)
    init_adapter = layout["stage2_lora_adapter"] if stage2_done_marker.is_file() else v1_dir
    model, tokenizer, load_mode = _load_v1_model_for_stage2(config, init_adapter, effective_seq_len, FastVisionModel)
    text_tokenizer = getattr(tokenizer, "tokenizer", tokenizer)

    # 3. Baseline v1.0.0 Benchmark Snapshot (cached on Drive so restarts don't re-run)
    eval_limit = config.eval_tasks_smoke if smoke else config.eval_tasks_full
    v1_eval_cache = layout["logs"] / f"v1_baseline_eval_{config.run_mode}.json"
    if v1_eval_cache.is_file():
        v1_eval = json.loads(v1_eval_cache.read_text(encoding="utf-8"))
        print(f"[V2 Eval] Loaded cached v1.0.0 baseline pass_rate={v1_eval.get('sandbox_pass_rate')}", flush=True)
    else:
        print(f"[V2 Eval] Running v1.0.0 baseline benchmark ({eval_limit} tasks) ...", flush=True)
        v1_gen = make_unsloth_generator(model, text_tokenizer, FastVisionModel)
        v1_eval = evaluate_agent_on_suite(v1_gen, limit=eval_limit, label="v1.0.0")
        v1_eval_cache.write_text(json.dumps(v1_eval, indent=2, ensure_ascii=False), encoding="utf-8")

    # 4. Phase 2: 32K Assistant-Only Loss-Masked Stage-2 SFT (1 Epoch, lr=4e-5)
    stage2_ckpt_dir = layout["checkpoints"] / config.run_mode
    stage2_ckpt_dir.mkdir(parents=True, exist_ok=True)
    resume_ckpt = find_latest_checkpoint(stage2_ckpt_dir)
    stage2_metrics: dict[str, Any] = {}
    stage2_seconds = 0.0

    if stage2_done_marker.is_file() and not smoke:
        print(f"[V2 Stage-2 SFT] Already completed at {layout['stage2_lora_adapter']}; advancing to Phase 3 DPO!", flush=True)
        records.clear()
        gc.collect()
    else:
        rendered_cache = Path(tempfile.gettempdir()) / f"colabcoder_v2_rendered_{config.run_mode}.jsonl"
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
            learning_rate=config.stage2_lr,
            smoke_max_steps=config.smoke_stage2_steps,
            full_epochs=config.stage2_epochs,
            save_steps=config.save_steps,
            per_device_train_batch_size=geom["per_device_train_batch_size"],
            gradient_accumulation_steps=geom["gradient_accumulation_steps"],
        )
        sft_args = SFTConfig(
            **_filter_supported_kwargs(SFTConfig, build_sft_config_kwargs(compat_sft_cfg, stage2_ckpt_dir, bf16))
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
        stage2_seconds = round(time.time() - t0, 1)
        stage2_metrics = dict(getattr(train_out, "metrics", {}) or {})
        stage2_metrics["global_step"] = getattr(train_out, "global_step", None)

        model.save_pretrained(str(layout["stage2_lora_adapter"]))
        tokenizer.save_pretrained(str(layout["stage2_lora_adapter"]))
        del trainer, train_dataset
        gc.collect()
        torch.cuda.empty_cache()

    # 5. Phase 3: Execution-Verified RPO/DPO (SHA-256 Anti-Test-Tampering + 0 GB Precomputed Ref)
    dpo_pairs_jsonl = layout["datasets"] / f"{config.run_mode}_dpo_pairs.jsonl"
    dpo_pair_target = config.smoke_dpo_pairs_count if smoke else config.dpo_pairs_count
    FastVisionModel.for_inference(model)
    dpo_ds_info = build_execution_dpo_dataset(
        dpo_pairs_jsonl,
        count=dpo_pair_target,
        model=model,
        text_tokenizer=text_tokenizer,
        on_policy_samples=4 if smoke else 18,
    )

    FastVisionModel.for_training(model)
    for n, p in model.named_parameters():
        if "lora_" in n:
            p.requires_grad_(True)
    dpo_metrics = run_execution_verified_dpo(
        model=model,
        text_tokenizer=text_tokenizer,
        pairs_jsonl=dpo_pairs_jsonl,
        output_dir=layout["v2_lora_adapter"],
        max_seq_length=min(config.dpo_max_seq_length, effective_seq_len),
        steps=config.smoke_dpo_steps if smoke else config.dpo_steps,
        beta=config.dpo_beta,
        lr=config.dpo_lr,
        sft_anchor=config.dpo_sft_anchor,
        grad_accum_steps=2 if smoke else config.dpo_grad_accum_steps,
    )

    model.save_pretrained(str(layout["v2_lora_adapter"]))
    tokenizer.save_pretrained(str(layout["v2_lora_adapter"]))

    # 6. Head-to-Head Post-Upgrade Benchmark (v1.0.0 vs v2.0.0) & Release Packaging
    print(f"[V2 Eval] Running v2.0.0 upgraded benchmark ({eval_limit} tasks) ...", flush=True)
    v2_gen = make_unsloth_generator(model, text_tokenizer, FastVisionModel)
    v2_eval = evaluate_agent_on_suite(v2_gen, limit=eval_limit, label="v2.0.0")
    bench_paths = write_benchmark_artifacts(
        layout["logs"],
        v1_eval,
        v2_eval,
        training_meta={
            "effective_seq_length": effective_seq_len,
            "error_recovery_ratio": err_ratio,
            "stage2_metrics": stage2_metrics,
            "dpo_metrics": dpo_metrics,
        },
    )
    sanity = _run_sanity_inference(model, text_tokenizer, FastVisionModel)

    zip_name = "qwen38-27b-coder-v2.0.0-smoke-lora.zip" if smoke else "qwen38-27b-coder-v2.0.0-lora.zip"
    release_pkg = package_v2_release_zip(
        layout["v2_lora_adapter"],
        layout["models_v2"] / zip_name,
        extra_files=[
            Path(bench_paths["benchmark_json_path"]),
            Path(bench_paths["release_notes_md_path"]),
            layout["v2_lora_adapter"] / "dpo_metrics.json",
        ],
    )

    serving_manifest: dict[str, Any] | None = None
    if not smoke and config.export_merged_4bit:
        serving_manifest = {
            "version": "v2.0.0",
            "served_model_name": config.served_model_name,
            "base_model": config.base_model,
            "lora_dir": str(layout["v2_lora_adapter"]),
            "max_model_len": 32768,
            "quantization": "bitsandbytes",
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }
        try:
            model.save_pretrained_merged(
                str(layout["v2_merged_4bit"]),
                tokenizer,
                save_method="merged_4bit_forced",
            )
            serving_manifest.update(strategy="merged_4bit", model_dir=str(layout["v2_merged_4bit"]), use_lora=False)
        except Exception as exc:  # noqa: BLE001
            logger.warning("V2 merged 4-bit export fell back to base+LoRA (%s)", exc)
            serving_manifest.update(
                strategy="base_4bit_plus_lora",
                model_dir=config.base_model,
                use_lora=True,
                merge_error=f"{type(exc).__name__}: {exc}",
            )
        (layout["models_v2"] / "serving_manifest.json").write_text(
            json.dumps(serving_manifest, indent=2),
            encoding="utf-8",
        )

    summary = {
        "status": "trained",
        "version": "v2.0.0",
        "run_mode": config.run_mode,
        "gpu": torch.cuda.get_device_name(0),
        "total_vram_gb": round(total_vram_gb, 2),
        "peak_vram_gb": round(torch.cuda.max_memory_reserved() / (1024**3), 2),
        "effective_seq_length": effective_seq_len,
        "v1_init_source": v1_source,
        "v1_load_mode": load_mode,
        "dataset_stage2": ds_info,
        "loaded_samples": loaded_count,
        "dropped_over_max_seq_length": dropped_count,
        "error_recovery_ratio": err_ratio,
        **stats_snapshot,
        "stage2_seconds": stage2_seconds,
        "stage2_metrics": stage2_metrics,
        "global_step": stage2_metrics.get("global_step") or dpo_metrics.get("steps"),
        "dpo_dataset": dpo_ds_info,
        "dpo_metrics": dpo_metrics,
        "benchmark_v1": {k: v for k, v in v1_eval.items() if k != "tasks"},
        "benchmark_v2": {k: v for k, v in v2_eval.items() if k != "tasks"},
        "benchmark_artifacts": bench_paths,
        "release_package": release_pkg,
        "v2_lora_adapter_dir": str(layout["v2_lora_adapter"]),
        "serving": serving_manifest,
        "sanity_check": sanity,
    }
    _write_v2_summaries(layout, summary)
    return summary


def run_v2_upgrade_pipeline(config: V2UpgradeConfig) -> dict[str, Any]:
    """Entrypoint for V2 upgrade (`local_dry_run` | `v2_smoke_test` | `v2_full_train`)."""
    layout = ensure_v2_drive_layout(config.drive_root)
    if config.run_mode == "local_dry_run":
        return _run_v2_local_dry_run(config, layout)
    if config.run_mode in ("v2_smoke_test", "v2_full_train"):
        return _run_v2_gpu_pipeline(config, layout)
    raise ValueError(f"Unsupported V2 run_mode: {config.run_mode!r}")


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m colab_coder.train_v2", description=__doc__.splitlines()[0])
    parser.add_argument("--mode", choices=["local_dry_run", "v2_smoke_test", "v2_full_train"], default="local_dry_run")
    parser.add_argument("--drive-root", default=None)
    parser.add_argument("--v1-adapter-path", default="")
    parser.add_argument("--max-seq-length", type=int, default=MAX_SEQ_LENGTH_DEFAULT)
    parser.add_argument("--auto-unassign", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = _parse_args(argv)
    overrides: dict[str, Any] = {
        "run_mode": args.mode,
        "v1_adapter_path": args.v1_adapter_path,
        "max_seq_length": args.max_seq_length,
        "auto_unassign_gpu": bool(args.auto_unassign),
    }
    if args.drive_root:
        overrides["drive_root"] = args.drive_root
    cfg = V2UpgradeConfig(**overrides)
    try:
        summary = run_v2_upgrade_pipeline(cfg)
    finally:
        if cfg.auto_unassign_gpu and cfg.run_mode != "local_dry_run":
            unassign_colab_runtime()
    print(json.dumps(summary, indent=2, ensure_ascii=False, default=str))
    return 0 if summary.get("status") in ("dry_run_ok", "trained") else 1


if __name__ == "__main__":
    sys.exit(main())
