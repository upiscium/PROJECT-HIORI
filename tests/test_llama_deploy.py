"""The llama.cpp service example and the settings HIORI checks the server against must agree."""

from __future__ import annotations

from pathlib import Path
import re
import subprocess

from hiori.config.schema import LlamaServerSettings

HERE = Path(__file__).resolve().parents[1] / "deploy" / "llama"


def _command() -> list[str]:
    text = (HERE / "hiori-llama.service.example").read_text()
    found = re.search(r"^ExecStart=((?:.*\\\n)*.*)$", text, re.MULTILINE)
    assert found is not None
    return found.group(1).replace("\\\n", " ").split()


def test_the_service_starts_the_server_the_way_the_defaults_expect() -> None:
    command = _command()
    value = {name: command[command.index(name) + 1] for name in ("--host", "--ctx-size", "--alias", "--parallel", "--cache-ram", "--fit")}
    defaults = LlamaServerSettings()
    assert value["--host"] == defaults.socket_path and int(value["--ctx-size"]) == defaults.context_tokens
    assert re.fullmatch(r"[0-9a-f]{40}", value["--alias"]) and value["--alias"] in (HERE / "README.md").read_text()
    assert (value["--parallel"], value["--cache-ram"], value["--fit"]) == ("1", "0", "off")
    assert {"--no-ui", "--no-slots", "--no-cache-idle-slots", "--no-context-shift", "--offline"} <= set(command)
    assert not {"--port", "--metrics", "--props", "--slot-save-path", "--log-prompts-dir", "--cache-disk"} & set(command)


def test_a_socket_left_by_a_killed_server_is_removed_before_the_next_start() -> None:
    text = (HERE / "hiori-llama.service.example").read_text()
    assert f"ExecStartPre=/usr/bin/env rm -f {LlamaServerSettings().socket_path}\n" in text


def test_prepare_refuses_a_snapshot_without_a_revision_and_never_replaces_weights(tmp_path: Path) -> None:
    def run(snapshot: Path) -> subprocess.CompletedProcess[str]:
        return subprocess.run([str(HERE / "prepare.sh"), str(snapshot), str(tmp_path), str(tmp_path), "false", str(tmp_path / "out")],
                              capture_output=True, text=True, check=False)

    unnamed = tmp_path / "main"
    unnamed.mkdir()
    assert "named by its revision" in run(unnamed).stderr
    named = tmp_path / ("a" * 40)
    named.mkdir()
    (named / "config.json").write_text("{}")
    (tmp_path / "out").mkdir(exist_ok=True)
    (tmp_path / "out" / "model.gguf").write_text("weights")
    result = run(named)
    assert result.returncode == 1 and "not replacing" in result.stderr
    assert (tmp_path / "out" / "model.gguf").read_text() == "weights"
