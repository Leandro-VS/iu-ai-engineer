import json
from pathlib import Path

from typer.testing import CliRunner

from iu_ai_engineer import __version__
from iu_ai_engineer.cli.main import app

runner = CliRunner()
EXAMPLE = Path(__file__).parents[1] / "src/iu_ai_engineer/templates/lora-sft/job.yaml"


def test_help_lists_commands():
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    for command in ("doctor", "validate", "submit", "skills", "studio"):
        assert command in result.output


def test_version_json():
    result = runner.invoke(app, ["--json", "version"])
    assert json.loads(result.output) == {"ok": True, "version": __version__}


def test_validate_example_json():
    result = runner.invoke(app, ["--json", "validate", str(EXAMPLE), "--bucket", "b"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["ok"] is True


def test_deploy_not_implemented_yet():
    result = runner.invoke(app, ["--json", "deploy", "qualquer-job"])
    assert result.exit_code == 2
    assert json.loads(result.output)["error"] == "not_implemented"


def test_doctor_without_credentials(monkeypatch, tmp_path):
    for var in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN", "AWS_PROFILE"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "config"))
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "credentials"))
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")
    monkeypatch.setenv("HOME", str(tmp_path))
    result = runner.invoke(app, ["--json", "doctor"])
    assert result.exit_code == 1
    assert json.loads(result.output)["ok"] is False
