"""Tests for the Unsloth trainer (CPU dry-run path), vLLM Pro server helpers and notebooks."""

from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from colab_coder import train_ultra
from colab_coder.schema import (
    SERVED_MODEL_NAME,
    ChatMessage,
    ToolCallItem,
    ToolFunctionCall,
    TrainingRunConfig,
    TrajectoryRecord,
)
from colab_coder.serve_pro import (
    IdleShutdownWatchdog,
    build_cloudflared_command,
    build_vllm_serve_command,
    extract_tunnel_url,
    generate_api_key,
    load_serving_manifest,
    parse_vllm_activity_metrics,
    stage_model_from_drive,
)
from colab_coder.train_ultra import (
    build_sft_config_kwargs,
    build_unsloth_peft_kwargs,
    ensure_drive_layout,
    find_latest_checkpoint,
    generate_synthetic_trajectories,
    render_fallback_chatml,
    run_training_pipeline,
    validate_rendered_trajectory,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_DIR = REPO_ROOT / "notebooks"
NB01 = NOTEBOOK_DIR / "01_Ultra_Distill_And_Train_Qwen38_27B.ipynb"
NB02 = NOTEBOOK_DIR / "02_Pro5TB_Serve_vLLM_L4.ipynb"
SECRET_RE = re.compile(r"sk-[A-Za-z0-9_\-]{8,}")


# ----------------------------------------------------------------------------- fixtures
def _parallel_record(record_id: str = "rec-1", language: str = "rust") -> TrajectoryRecord:
    def call(cid: str, name: str, args: dict) -> ToolCallItem:
        return ToolCallItem(id=cid, function=ToolFunctionCall(name=name, arguments=json.dumps(args)))

    return TrajectoryRecord(
        id=record_id,
        source="unit-test",
        language=language,
        task_prompt="Fix average() panic on empty slice",
        has_parallel_tools=True,
        has_error_recovery=True,
        messages=[
            ChatMessage(role="system", content="You are a coder."),
            ChatMessage(role="user", content="Fix average() panic on empty slice"),
            ChatMessage(
                role="assistant",
                reasoning_content="Search and list in parallel.",
                tool_calls=[
                    call("a", "grep_search", {"pattern": "fn average"}),
                    call("b", "list_dir", {"path": "src"}),
                ],
            ),
            ChatMessage(role="tool", tool_call_id="a", name="grep_search", content="src/lib.rs:1"),
            ChatMessage(role="tool", tool_call_id="b", name="list_dir", content="lib.rs"),
            ChatMessage(role="assistant", content="Fixed; cargo test passes."),
        ],
    )


def _write_jsonl(path: Path, records: list[TrajectoryRecord]) -> Path:
    path.write_text("".join(r.model_dump_json() + "\n" for r in records), encoding="utf-8")
    return path


# ----------------------------------------------------------------------------- drive layout
def test_ensure_drive_layout_creates_all_dirs(tmp_path: Path) -> None:
    layout = ensure_drive_layout(tmp_path / "drive")
    assert set(layout) == {"root", "datasets", "checkpoints", "lora_adapter", "merged_4bit", "logs"}
    assert layout["lora_adapter"] == tmp_path / "drive" / "models" / "lora_adapter"
    assert layout["merged_4bit"] == tmp_path / "drive" / "models" / "qwen38-27b-coder-4bit"
    assert all(p.is_dir() for p in layout.values())
    assert ensure_drive_layout(str(tmp_path / "drive")) == layout  # idempotent, accepts str


def test_find_latest_checkpoint_picks_highest_valid(tmp_path: Path) -> None:
    ckpts = tmp_path / "checkpoints"
    for name, marker in [
        ("checkpoint-50", "trainer_state.json"),
        ("checkpoint-150", "adapter_config.json"),
        ("checkpoint-9999", None),  # no state files -> ignored
        ("checkpoint-abc", "trainer_state.json"),  # invalid step -> ignored
        ("ckpt-500", "trainer_state.json"),  # wrong prefix -> ignored
    ]:
        (ckpts / name).mkdir(parents=True)
        if marker:
            (ckpts / name / marker).write_text("{}", encoding="utf-8")
    (ckpts / "checkpoint-700").write_text("not a dir", encoding="utf-8")
    assert find_latest_checkpoint(ckpts) == ckpts / "checkpoint-150"


def test_find_latest_checkpoint_none_cases(tmp_path: Path) -> None:
    assert find_latest_checkpoint(tmp_path / "missing") is None
    (tmp_path / "empty").mkdir()
    assert find_latest_checkpoint(tmp_path / "empty") is None


# ----------------------------------------------------------------------------- peft / sft
def test_build_unsloth_peft_kwargs_language_only() -> None:
    cfg = TrainingRunConfig(lora_r=16, lora_alpha=32)
    kwargs = build_unsloth_peft_kwargs(cfg)
    assert kwargs["finetune_vision_layers"] is False
    assert kwargs["finetune_language_layers"] is True
    assert kwargs["finetune_attention_modules"] is True
    assert kwargs["finetune_mlp_modules"] is True
    assert kwargs["r"] == 16 and kwargs["lora_alpha"] == 32
    assert kwargs["lora_dropout"] == 0 and kwargs["bias"] == "none"
    assert kwargs["target_modules"] == "all-linear"


def test_build_sft_config_kwargs_modes(tmp_path: Path) -> None:
    smoke = build_sft_config_kwargs(TrainingRunConfig(run_mode="smoke_test"), tmp_path, bf16=True)
    assert smoke["max_steps"] == 60 and smoke["num_train_epochs"] == 1 and smoke["save_steps"] == 20
    assert smoke["optim"] == "adamw_8bit" and smoke["logging_steps"] == 5 and smoke["bf16"] is True
    full = build_sft_config_kwargs(TrainingRunConfig(run_mode="full_train"), tmp_path, bf16=False)
    assert full["max_steps"] == -1 and full["num_train_epochs"] == 2 and full["save_steps"] == 50
    assert full["output_dir"] == str(tmp_path)


# ----------------------------------------------------------------------------- chatml
def test_render_fallback_chatml_think_and_parallel_tool_calls() -> None:
    rec = _parallel_record()
    text = render_fallback_chatml(rec)
    assert text.startswith("<|im_start|>system\nYou are a coder.")
    assert "<tools>" in text and '"grep_search"' in text
    assert "<|im_start|>user\nFix average()" in text
    assert "<think>\nSearch and list in parallel.\n</think>" in text
    assert text.count('<tool_call>\n{"name": "') == 2
    assert '<tool_call>\n{"name": "grep_search", "arguments": {"pattern": "fn average"}}\n</tool_call>' in text
    assert text.count("<|im_start|>tool\n<tool_response>") == 2
    assert text.count("<|im_start|>") == text.count("<|im_end|>")
    assert validate_rendered_trajectory(rec, text) == []


def test_render_uses_tokenizer_chat_template_when_present() -> None:
    class FakeTokenizer:
        def __init__(self) -> None:
            self.calls: list[dict] = []

        def apply_chat_template(self, messages, **kwargs):
            self.calls.append({"messages": messages, **kwargs})
            return "TEMPLATED"

    tok = FakeTokenizer()
    rec = _parallel_record()
    assert render_fallback_chatml(rec, tokenizer=tok) == "TEMPLATED"
    call = tok.calls[0]
    assert call["tokenize"] is False and call["add_generation_prompt"] is False
    assert call["tools"] == rec.tools
    assert call["messages"][2]["content"].startswith("<think>")
    assert len(call["messages"][2]["tool_calls"]) == 2
    assert isinstance(call["messages"][2]["tool_calls"][0]["function"]["arguments"], dict)
    assert call["messages"][2]["tool_calls"][0]["function"]["arguments"] == {"pattern": "fn average"}


def test_qwen38_jinja_items_and_dataclass_kwarg_filtering() -> None:
    import dataclasses

    class StrictQwen38JinjaTokenizer:
        def apply_chat_template(self, messages, **kwargs):
            # Reproduces Qwen3.5/3.8 Jinja `{% for k, v in tool_call.arguments | items %}`
            for m in messages:
                for tc in m.get("tool_calls") or []:
                    args = tc["function"]["arguments"]
                    assert isinstance(args, dict), f"Expected dict arguments, got {type(args)}"
                    _ = list(args.items())
            return "JINJA_OK"

    assert render_fallback_chatml(_parallel_record(), tokenizer=StrictQwen38JinjaTokenizer()) == "JINJA_OK"

    @dataclasses.dataclass
    class FakeParentArgs:
        output_dir: str = "out"
        max_length: int = 1024

    @dataclasses.dataclass
    class FakeSFTConfig(FakeParentArgs):
        packing: bool = False

        def __init__(self, **kwargs):  # Simulates **kwargs wrapper that forwards to strict parent
            super().__init__(**kwargs)

    filtered = train_ultra._filter_supported_kwargs(
        FakeSFTConfig,
        {"output_dir": "x", "max_length": 4096, "max_seq_length": 4096, "warmup_ratio": 0.03, "packing": False},
    )
    assert filtered == {"output_dir": "x", "max_length": 4096, "packing": False}


def test_run_sanity_inference_self_contained() -> None:
    class DummyTensor(dict):
        def to(self, _device):
            return {"input_ids": type("Arr", (), {"shape": (1, 3)})()}

    class DummyModel:
        device = "cpu"

        def generate(self, **_kwargs):
            return [[1, 2, 3, 4, 5]]

    class DummyTok:
        def apply_chat_template(self, *_a, **_kw):
            return "prompt"

        def __call__(self, *_a, **_kw):
            return DummyTensor()

        def decode(self, *_a, **_kw):
            return "<think>ok</think><tool_call>{\"name\":\"grep_search\"}</tool_call>"

    class DummyFVM:
        @staticmethod
        def for_inference(_m):
            return None

    res = train_ultra._run_sanity_inference(DummyModel(), DummyTok(), DummyFVM)
    assert res["ok"] is True and res["has_tool_call"] is True and res["has_think"] is True


def test_inspect_checkpoint_geometry_cross_gpu_resume(tmp_path: Path) -> None:
    ckpt = tmp_path / "checkpoint-800"
    ckpt.mkdir()
    (ckpt / "trainer_state.json").write_text(
        json.dumps({"global_step": 800, "max_steps": 1542, "train_batch_size": 1, "num_train_epochs": 2.0}),
        encoding="utf-8",
    )
    geom = train_ultra.inspect_checkpoint_geometry(ckpt)
    assert geom == {"global_step": 800, "max_steps": 1542, "train_batch_size": 1, "num_train_epochs": 2}
    assert train_ultra.inspect_checkpoint_geometry(None) is None


def test_validate_detects_bad_trajectory() -> None:
    rec = _parallel_record()
    rec.messages[2].tool_calls[0].function.arguments = "{not json"
    rec.messages[2].tool_calls[1].function.name = "rm_rf"
    errors = validate_rendered_trajectory(rec, render_fallback_chatml(rec))
    assert any("invalid JSON" in e for e in errors)
    assert any("undeclared tool" in e for e in errors)


def test_synthetic_trajectories_cover_languages() -> None:
    recs = generate_synthetic_trajectories(10)
    assert {r.language for r in recs} == {"python", "rust", "cpp", "c", "go"}
    for r in recs:
        assert validate_rendered_trajectory(r, render_fallback_chatml(r)) == []


# ----------------------------------------------------------------------------- pipeline
def test_local_dry_run_with_provided_dataset(tmp_path: Path) -> None:
    drive = tmp_path / "drive"
    huge = _parallel_record("huge", "python")
    huge.messages[-1].content = "x" * 200_000  # exceeds max_seq_length -> filtered
    dataset = _write_jsonl(tmp_path / "mix.jsonl", [_parallel_record("r1", "rust"), _parallel_record("r2", "go"), huge])
    ckpt = drive / "checkpoints" / "checkpoint-42"
    ckpt.mkdir(parents=True)
    (ckpt / "trainer_state.json").write_text("{}", encoding="utf-8")

    summary = run_training_pipeline(
        TrainingRunConfig(run_mode="local_dry_run", drive_root=str(drive), dataset_jsonl_path=str(dataset))
    )
    assert summary["status"] == "dry_run_ok", summary["validation_errors"]
    assert summary["sample_count"] == 2
    assert summary["dropped_over_max_seq_length"] == 1
    assert summary["languages"] == {"go": 1, "rust": 1}
    assert summary["parallel_tool_samples"] == 2
    assert summary["error_recovery_samples"] == 2
    assert 0 < summary["max_estimated_tokens"] <= 32768
    assert summary["peft_kwargs"]["finetune_vision_layers"] is False
    assert summary["resume_checkpoint"] == str(ckpt)
    assert summary["dataset_provenance"] == "provided_jsonl"
    assert "<think>" in summary["chatml_preview"] and "<tool_call>" in summary["chatml_preview"]

    summary_path = Path(summary["summary_path"])
    assert summary_path == drive / "logs" / "run_summary.json"
    on_disk = json.loads(summary_path.read_text(encoding="utf-8"))
    assert on_disk["status"] == "dry_run_ok" and on_disk["sample_count"] == 2


def test_local_dry_run_builds_dataset_when_missing(tmp_path: Path) -> None:
    drive = tmp_path / "drive"
    summary = run_training_pipeline(TrainingRunConfig(run_mode="local_dry_run", drive_root=str(drive)))
    assert summary["status"] == "dry_run_ok", summary["validation_errors"]
    assert summary["sample_count"] > 0
    assert summary["dataset_path"] == str(drive / "datasets" / "local_dry_run_mix.jsonl")
    assert summary["dataset_provenance"] in {"dataset_mixer", "synthetic_fallback"}
    assert summary["resume_checkpoint"] is None
    for key in ("root", "datasets", "checkpoints", "lora_adapter", "merged_4bit", "logs"):
        assert Path(summary["layout"][key]).is_dir()


def test_fallback_without_dataset_mixer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(train_ultra, "_mixer_build_dataset", None)
    monkeypatch.setattr(train_ultra, "_mixer_load_jsonl", None)
    summary = run_training_pipeline(TrainingRunConfig(run_mode="local_dry_run", drive_root=str(tmp_path)))
    assert summary["status"] == "dry_run_ok"
    assert summary["dataset_provenance"] == "synthetic_fallback"
    assert summary["parallel_tool_samples"] == summary["sample_count"] == 10
    assert set(summary["languages"]) == {"python", "rust", "cpp", "c", "go"}


def test_full_train_without_dataset_or_mixer_fails_fast(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(train_ultra, "_mixer_build_dataset", None)
    with pytest.raises(RuntimeError, match="full_train requires a real dataset"):
        run_training_pipeline(TrainingRunConfig(run_mode="full_train", drive_root=str(tmp_path)))


def test_cli_local_dry_run(tmp_path: Path) -> None:
    drive = tmp_path / "cli_drive"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    env["PYTHONIOENCODING"] = "utf-8"
    proc = subprocess.run(
        [sys.executable, "-m", "colab_coder.train_ultra", "--mode", "local_dry_run", "--drive-root", str(drive)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        timeout=180,
    )
    assert proc.returncode == 0, proc.stderr
    out = json.loads(proc.stdout)
    assert out["status"] == "dry_run_ok"
    assert (drive / "logs" / "run_summary.json").is_file()
    assert (drive / "models" / "lora_adapter").is_dir()


# ----------------------------------------------------------------------------- serve_pro
def test_stage_model_from_drive_incremental(tmp_path: Path) -> None:
    src = tmp_path / "drive_model"
    (src / "sub").mkdir(parents=True)
    (src / "config.json").write_text('{"a": 1}', encoding="utf-8")
    (src / "sub" / "model.safetensors").write_bytes(b"\x00" * 4096)
    dst = tmp_path / "local_model"

    assert stage_model_from_drive(src, dst) == dst
    assert (dst / "config.json").read_text(encoding="utf-8") == '{"a": 1}'
    assert (dst / "sub" / "model.safetensors").stat().st_size == 4096

    # Same size -> skipped (marker content survives); size change -> recopied.
    (dst / "config.json").write_text('{"b": 2}', encoding="utf-8")
    (src / "sub" / "model.safetensors").write_bytes(b"\x01" * 8192)
    stage_model_from_drive(src, dst)
    assert (dst / "config.json").read_text(encoding="utf-8") == '{"b": 2}'
    assert (dst / "sub" / "model.safetensors").read_bytes() == b"\x01" * 8192
    assert not list(dst.rglob("*.partial"))


def test_stage_model_missing_source(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        stage_model_from_drive(tmp_path / "nope", tmp_path / "dst")


def test_build_vllm_serve_command_defaults() -> None:
    cmd = build_vllm_serve_command()
    assert cmd[:3] == ["vllm", "serve", "/content/local_model"]

    def value(flag: str) -> str:
        return cmd[cmd.index(flag) + 1]

    assert value("--served-model-name") == SERVED_MODEL_NAME == "qwen38-coder"
    assert "--enable-auto-tool-choice" in cmd
    assert value("--tool-call-parser") == "qwen3_coder"
    assert value("--reasoning-parser") == "qwen3"
    assert value("--max-model-len") == "32768"
    assert value("--gpu-memory-utilization") == "0.92"
    assert value("--port") == "8000"
    for absent in ("--api-key", "--quantization", "--enable-lora", "--lora-modules"):
        assert absent not in cmd


def test_build_vllm_serve_command_options() -> None:
    cmd = build_vllm_serve_command(
        model_dir="/m", lora_dir="/content/local_lora", port=9001, api_key="pcoder-x",
        max_model_len=16384, gpu_memory_utilization=0.9, quantization="bitsandbytes",
    )
    assert cmd[cmd.index("--api-key") + 1] == "pcoder-x"
    assert cmd[cmd.index("--quantization") + 1] == "bitsandbytes"
    assert "--enable-lora" in cmd
    assert cmd[cmd.index("--lora-modules") + 1] == "qwen38-coder=/content/local_lora"
    assert int(cmd[cmd.index("--max-lora-rank") + 1]) >= TrainingRunConfig().lora_r
    assert cmd[cmd.index("--port") + 1] == "9001"
    assert cmd[cmd.index("--max-model-len") + 1] == "16384"


def test_idle_shutdown_watchdog() -> None:
    clock = {"t": 1000.0}
    wd = IdleShutdownWatchdog(idle_timeout_minutes=30, clock=lambda: clock["t"])
    assert wd.last_active_monotonic == 1000.0
    assert wd.should_shutdown(1000.0 + 29 * 60) is False
    assert wd.should_shutdown(1000.0 + 30 * 60) is True

    calls: list[int] = []
    clock["t"] += 10 * 60
    assert wd.trigger_shutdown(lambda: calls.append(1)) is False
    wd.record_activity()
    assert wd.last_active_monotonic == clock["t"]
    clock["t"] += 31 * 60
    assert wd.trigger_shutdown(lambda: calls.append(1)) is True
    assert wd.trigger_shutdown(lambda: calls.append(1)) is False  # fires once
    assert calls == [1]
    with pytest.raises(ValueError):
        IdleShutdownWatchdog(idle_timeout_minutes=0)


def test_watchdog_monitor_loop() -> None:
    clock = {"t": 0.0}
    wd = IdleShutdownWatchdog(idle_timeout_minutes=1, clock=lambda: clock["t"])
    activity = iter([True, True, False, False, False])
    fired: list[bool] = []

    def sleep(seconds: float) -> None:
        clock["t"] += seconds

    assert wd.monitor(lambda: next(activity), poll_seconds=30, unassign_fn=lambda: fired.append(True),
                      sleep_fn=sleep, max_iterations=10) is True
    assert fired == [True]
    assert wd.last_active_monotonic == 30.0  # last active poll


def test_serve_helpers(tmp_path: Path) -> None:
    key = generate_api_key()
    assert key.startswith("pcoder-") and len(key) > 30 and not SECRET_RE.search(key)
    assert build_cloudflared_command(8000)[-2:] == ["--url", "http://localhost:8000"]
    assert extract_tunnel_url("INF |  https://abc-def-1.trycloudflare.com  |") == "https://abc-def-1.trycloudflare.com"
    assert extract_tunnel_url("nothing") is None
    metrics = parse_vllm_activity_metrics(
        'vllm:num_requests_running{model_name="qwen38-coder"} 2.0\n'
        'vllm:request_success_total{finished_reason="stop",model_name="q"} 5.0\n'
        'vllm:request_success_total{finished_reason="length",model_name="q"} 1.0\n'
    )
    assert metrics == {"vllm:num_requests_running": 2.0, "vllm:request_success_total": 6.0}
    assert load_serving_manifest(tmp_path) is None
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "serving_manifest.json").write_text('{"strategy": "merged_4bit"}', encoding="utf-8")
    assert load_serving_manifest(tmp_path) == {"strategy": "merged_4bit"}


# ----------------------------------------------------------------------------- notebooks
def _load_nb(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _code_sources(nb: dict) -> list[str]:
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


@pytest.mark.parametrize("path", [NB01, NB02], ids=lambda p: p.name)
def test_notebook_structure_and_code_parses(path: Path) -> None:
    nb = _load_nb(path)
    assert nb["nbformat"] == 4 and nb["nbformat_minor"] == 5
    ids = [c["id"] for c in nb["cells"]]
    assert len(ids) == len(set(ids))
    for cell in nb["cells"]:
        assert cell["cell_type"] in {"markdown", "code"}
        assert isinstance(cell["metadata"], dict) and isinstance(cell["source"], list)
        if cell["cell_type"] == "code":
            assert cell["outputs"] == [] and cell["execution_count"] is None
    codes = _code_sources(nb)
    assert codes
    for src in codes:
        assert not any(line.lstrip().startswith(("%", "!")) for line in src.splitlines())
        ast.parse(src)
    markdown = "".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "markdown")
    assert any(ch in markdown for ch in "ạảấầẩẫậắằẳẵặẹẻẽếềểễệịọỏốồổỗộớờởỡợụủứừửữựỳỷỹđ")


@pytest.mark.parametrize("path", [NB01, NB02], ids=lambda p: p.name)
def test_notebooks_have_no_hardcoded_secrets(path: Path) -> None:
    raw = path.read_text(encoding="utf-8")
    assert not SECRET_RE.search(raw)
    assert "sk-" not in raw


def _is_runtime_unassign(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "unassign"
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "runtime"
    )


def test_notebook01_contract() -> None:
    codes = _code_sources(_load_nb(NB01))
    joined = "\n".join(codes)
    assert 'RUN_MODE = "smoke_test"' in codes[0]
    assert 'DRIVE_ROOT = "/content/drive/MyDrive/ColabCoder"' in codes[0]
    assert "AUTO_UNASSIGN_GPU = True" in codes[0]
    assert 'drive.mount("/content/drive")' in codes[0]
    assert "ColabCoder_src.zip" in codes[0] and "sys.path.insert" in codes[0]
    for pkg in ('"unsloth"', '"trl"', '"datasets"', '"openai"'):
        assert pkg in codes[0]
    assert 'userdata.get("DEEPSEEK_API_KEY")' in codes[0]
    assert "nvidia-smi" in codes[1] and "38" in codes[1]
    assert "run_training_pipeline(" in joined and "TrainingRunConfig(" in joined

    found = False
    for src in codes:
        for node in ast.walk(ast.parse(src)):
            if isinstance(node, ast.Try) and node.finalbody:
                final_nodes = [n for stmt in node.finalbody for n in ast.walk(stmt)]
                if any(_is_runtime_unassign(n) for n in final_nodes):
                    found = True
                    assert any(
                        isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "sleep"
                        and n.args and isinstance(n.args[0], ast.Constant) and n.args[0].value == 15
                        for n in final_nodes
                    )
                    body_src = "\n".join(ast.unparse(s) for s in node.body)
                    assert "run_training_pipeline" in body_src
    assert found, "runtime.unassign() must be inside a try/finally finalbody"


def test_notebook02_contract() -> None:
    joined = "\n".join(_code_sources(_load_nb(NB02)))
    for needle in (
        'drive.mount("/content/drive")',
        "stage_model_from_drive(",
        "/content/local_model",
        "PERSONAL_CODER_API_KEY",
        "build_vllm_serve_command(",
        "cloudflared",
        "colab ssh",
        "IdleShutdownWatchdog(idle_timeout_minutes=IDLE_TIMEOUT_MINUTES)",
        "IDLE_TIMEOUT_MINUTES = 30",
    ):
        assert needle in joined, needle
