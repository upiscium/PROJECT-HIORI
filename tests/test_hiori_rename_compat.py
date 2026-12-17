"""The SUZKA -> HIORI rename: legacy env var fallback and the guard against a fresh subject next to the old data directory."""

from __future__ import annotations

from pathlib import Path

import pytest

from hiori.config.legacy_data_guard import LegacyDataDirectoryError, check_legacy_data_directory
from hiori.config.settings import config_path_from_env


def test_config_path_env_prefers_the_new_name_and_falls_back_to_the_legacy_one() -> None:
    assert config_path_from_env({}) is None
    assert config_path_from_env({"SUZKA_CONFIG_PATH": "/old.yaml"}) == "/old.yaml"
    assert config_path_from_env({"HIORI_CONFIG_PATH": "/new.yaml"}) == "/new.yaml"
    assert config_path_from_env({"HIORI_CONFIG_PATH": "/new.yaml", "SUZKA_CONFIG_PATH": "/old.yaml"}) == "/new.yaml"


def test_a_legacy_data_directory_next_to_an_unmoved_config_refuses_to_start(tmp_path: Path) -> None:
    (tmp_path / ".suzka").mkdir()
    paths = [Path(".hiori/agent_state.json"), Path(".hiori/private/state_wal")]
    with pytest.raises(LegacyDataDirectoryError) as caught:
        check_legacy_data_directory(paths, tmp_path)
    assert "EMPTY subject" in str(caught.value) and "mv .suzka .hiori" in str(caught.value)


def test_the_guard_is_silent_when_there_is_nothing_to_protect(tmp_path: Path) -> None:
    paths = [Path(".hiori/agent_state.json")]
    check_legacy_data_directory(paths, tmp_path)  # neither directory: a first start
    (tmp_path / ".hiori").mkdir()
    (tmp_path / ".suzka").mkdir()
    check_legacy_data_directory(paths, tmp_path)  # both exist: the operator already moved / decided
    only_legacy_paths = [Path(".suzka/agent_state.json"), Path("/var/lib/hiori/x")]
    (tmp_path / ".hiori").rmdir()
    check_legacy_data_directory(only_legacy_paths, tmp_path)  # config still on the old paths: fine
