"""Unit and integration tests for Slice 3: WSL2 bridge, Drive uploader, IDE configs, and Vietnamese guide."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import zipfile

import pytest

from colab_coder.schema import MAX_SEQ_LENGTH_DEFAULT, SERVED_MODEL_NAME

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIGS_DIR = REPO_ROOT / "configs"
SCRIPTS_DIR = REPO_ROOT / "scripts"
README_PATH = REPO_ROOT / "README.md"
README_VI_PATH = REPO_ROOT / "README_VI.md"

POWERSHELL_SCRIPTS = (
    "setup_local_bridge.ps1",
    "push_to_gdrive.ps1",
    "run_smoke_test.ps1",
    "configure_opencode.ps1",
)


def _find_powershell_exe() -> str:
    exe = shutil.which("powershell.exe") or shutil.which("powershell")
    if not exe:
        pytest.skip("Windows PowerShell 5.1 executable not found on PATH.")
    return exe


def test_colab_mcp_config_valid() -> None:
    mcp_path = CONFIGS_DIR / "colab_mcp_config.json"
    assert mcp_path.is_file(), f"Missing {mcp_path}"

    data = json.loads(mcp_path.read_text(encoding="utf-8"))
    assert "mcpServers" in data
    server = data["mcpServers"]["colab-mcp"]
    assert server["command"] == "uvx"
    assert server["args"] == ["git+https://github.com/googlecolab/colab-mcp"]
    assert server["timeout"] == 30000


def test_vscode_agent_provider_matches_frozen_schema() -> None:
    cfg_path = CONFIGS_DIR / "vscode_agent_provider.json"
    assert cfg_path.is_file(), f"Missing {cfg_path}"

    data = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert data["provider"] == "openai-compatible"
    assert data["modelId"] == SERVED_MODEL_NAME == "qwen38-coder"
    assert data["baseUrl"] == "http://127.0.0.1:8000/v1"
    assert data["apiKeyEnv"] == "PERSONAL_CODER_API_KEY"
    assert data["contextWindow"] == MAX_SEQ_LENGTH_DEFAULT == 32768
    assert data["maxTokens"] == 8192
    assert data["supportsNativeTools"] is True
    assert data["parallelToolCalls"] is True

    continue_cfg = data["continue_config.json"]
    assert isinstance(continue_cfg["models"], list) and len(continue_cfg["models"]) >= 1
    first_model = continue_cfg["models"][0]
    assert first_model["model"] == SERVED_MODEL_NAME
    assert first_model["contextLength"] == MAX_SEQ_LENGTH_DEFAULT
    assert first_model["capabilities"]["tools"] is True

    roo_cfg = data["roo_code_custom_provider"]
    assert roo_cfg["openAiModelId"] == SERVED_MODEL_NAME
    assert roo_cfg["openAiBaseUrl"] == "http://127.0.0.1:8000/v1"
    model_info = roo_cfg["openAiCustomModelInfo"]
    assert model_info["contextWindow"] == MAX_SEQ_LENGTH_DEFAULT
    assert model_info["maxTokens"] == 8192
    assert model_info["supportsNativeTools"] is True
    assert model_info["parallelToolCalls"] is True


@pytest.mark.parametrize("script_name", POWERSHELL_SCRIPTS)
def test_powershell_scripts_ast_parse_cleanly_without_bash_operators(script_name: str) -> None:
    script_path = SCRIPTS_DIR / script_name
    assert script_path.is_file(), f"Missing PowerShell script: {script_path}"

    source = script_path.read_text(encoding="utf-8")
    assert "Set-StrictMode -Version Latest" in source
    assert "$ErrorActionPreference = 'Stop'" in source
    assert "&&" not in source, f"{script_name} must not contain bash/PS7 '&&' chaining"
    assert "||" not in source, f"{script_name} must not contain bash/PS7 '||' chaining"

    ps_exe = _find_powershell_exe()
    ast_check_cmd = (
        "$tokens = $null; $errors = $null; "
        f"$ast = [System.Management.Automation.Language.Parser]::ParseFile('{script_path}', [ref]$tokens, [ref]$errors); "
        "$badOps = @($tokens | Where-Object { $_.Text -in @('&&', '||') }); "
        "$paramNames = @(); "
        "if ($null -ne $ast.ParamBlock) { "
        "  $paramNames = @($ast.ParamBlock.Parameters | ForEach-Object { $_.Name.VariablePath.UserPath }) "
        "}; "
        "[PSCustomObject]@{ "
        "  ErrorCount = $errors.Count; "
        "  Errors = @($errors | ForEach-Object { $_.ToString() }); "
        "  BadOpCount = $badOps.Count; "
        "  Params = $paramNames "
        "} | ConvertTo-Json -Compress"
    )
    proc = subprocess.run(
        [ps_exe, "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", ast_check_cmd],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert proc.returncode == 0, f"AST parser invocation failed: {proc.stderr}"
    report = json.loads(proc.stdout.strip())
    assert report["ErrorCount"] == 0, f"Parse errors in {script_name}: {report['Errors']}"
    assert report["BadOpCount"] == 0, f"Disallowed &&/|| tokens in {script_name}"

    params = set(report["Params"])
    if script_name == "setup_local_bridge.ps1":
        assert {"CheckOnly", "WslDistro"}.issubset(params)
        assert "--python 3.12" in source
        assert "google-colab-cli" in source
    elif script_name == "push_to_gdrive.ps1":
        assert {"DryRun", "DriveFolderName", "OutBundlePath"}.issubset(params)
        assert "Compress-Archive" in source
        assert "https://colab.research.google.com/drive/" in source
    elif script_name == "run_smoke_test.ps1":
        assert {"SmokeOutDir"}.issubset(params)
        assert "colab_coder.train_ultra" in source
        assert "local_dry_run" in source
    elif script_name == "configure_opencode.ps1":
        assert {"BaseUrl", "ApiKey", "ConfigPath", "DryRun"}.issubset(params)
        assert "colab-vllm/qwen38-coder" in source


def test_push_to_gdrive_dry_run_creates_valid_bundle(tmp_path: Path) -> None:
    ps_exe = _find_powershell_exe()
    tmp_zip = tmp_path / "out" / "ColabCoder_src.zip"
    script_path = SCRIPTS_DIR / "push_to_gdrive.ps1"

    proc = subprocess.run(
        [
            ps_exe,
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(script_path),
            "-DryRun",
            "-OutBundlePath",
            str(tmp_zip),
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert proc.returncode == 0, f"push_to_gdrive.ps1 -DryRun failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert tmp_zip.is_file() and tmp_zip.stat().st_size > 0

    with zipfile.ZipFile(tmp_zip, "r") as zf:
        assert zf.testzip() is None
        names = set(zf.namelist())

    assert "pyproject.toml" in names
    assert "src/colab_coder/schema.py" in names
    assert "src/colab_coder/__init__.py" in names
    assert "configs/colab_mcp_config.json" in names
    assert "configs/vscode_agent_provider.json" in names
    assert "README.md" in names
    assert not any("__pycache__" in entry or entry.endswith(".pyc") for entry in names)


def test_setup_local_bridge_check_only_exits_cleanly() -> None:
    ps_exe = _find_powershell_exe()
    script_path = SCRIPTS_DIR / "setup_local_bridge.ps1"

    proc = subprocess.run(
        [
            ps_exe,
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(script_path),
            "-CheckOnly",
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert proc.returncode == 0, (
        f"setup_local_bridge.ps1 -CheckOnly failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    assert '"mode":  "check_only"' in proc.stdout or '"mode": "check_only"' in proc.stdout


def test_readme_english_model_card_and_vietnamese_playbook() -> None:
    assert README_PATH.is_file(), f"Missing {README_PATH}"
    content = README_PATH.read_text(encoding="utf-8")
    assert len(content.strip()) > 1500

    required_english_terms = (
        "Open-Weights Autonomous Software Engineering Model",
        "v2.0.0",
        "v1.0.0",
        "Qwen3.8-27B",
        "DeepSeek-V4.1-Flash-1214",
        "DEEPSEEK_API_KEY",
        "smoke_test",
        "full_train",
        "runtime.unassign()",
        "L4",
        "02_Pro5TB_Serve_vLLM_L4.ipynb",
        "03_Try_Qwen38_Coder_Public.ipynb",
        "configs/vscode_agent_provider.json",
        "setup_local_bridge.ps1",
        "push_to_gdrive.ps1",
        "run_smoke_test.ps1",
        "configure_opencode.ps1",
        "colab-vllm/qwen38-coder",
        "README_VI.md",
    )
    for term in required_english_terms:
        assert term in content, f"README.md missing required model-card term: {term}"

    assert README_VI_PATH.is_file(), f"Missing {README_VI_PATH}"
    vi_content = README_VI_PATH.read_text(encoding="utf-8")
    vietnamese_markers = ("Hướng dẫn", "huấn luyện", "Vận hành", "máy")
    assert any(marker in vi_content for marker in vietnamese_markers)
