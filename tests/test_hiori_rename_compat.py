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


def test_a_history_store_created_under_the_old_project_name_is_still_the_same_subject(tmp_path: Path) -> None:
    """The SubjectHistory subject id is project.name at creation.  After the rename, ``project.name`` may read PROJECT-HIORI while the
    existing store says PROJECT-SUZKA: it must open (same subject); an unrelated id must still be refused."""

    from types import SimpleNamespace

    from hiori.config.legacy_data_guard import LEGACY_SUBJECT_IDS
    from hiori.r16 import history_adoption
    from hiori.r16.history_adoption import HistoryAdoptionError, open_or_create_store
    from hiori.r16.history_store import SubjectHistoryStore

    path = tmp_path / "private" / "subject_history.sqlite3"
    path.parent.mkdir(mode=0o700)
    store = SubjectHistoryStore.create(path, subject_id="PROJECT-SUZKA", journal_lineage_id="lineage-1", max_page_count=4096,
                                       r18_enabled=False, r19_enabled=False, plan_hold_receipts=False)
    store.activate(adopted_baseline_id="baseline-1", adopted_baseline_hash="0" * 64, genesis_incarnation_id="1" * 0 + "a" * 64)

    class Journal:
        def inspect(self):  # noqa: ANN202
            return SimpleNamespace(journal_lineage_id="lineage-1")

    original = history_adoption.adopted_history_baseline
    history_adoption.adopted_history_baseline = lambda inspection: object()  # type: ignore[assignment]
    try:
        assert LEGACY_SUBJECT_IDS == ("PROJECT-SUZKA",)
        opened = open_or_create_store(Journal(), path, subject_id="PROJECT-HIORI", max_page_count=4096,  # type: ignore[arg-type]
                                      accepted_subject_ids=LEGACY_SUBJECT_IDS)
        assert opened.meta().subject_id == "PROJECT-SUZKA"  # never rewritten
        with pytest.raises(HistoryAdoptionError, match="another subject"):
            open_or_create_store(Journal(), path, subject_id="PROJECT-HIORI", max_page_count=4096)  # type: ignore[arg-type]  # no alias
        with pytest.raises(HistoryAdoptionError, match="another subject"):
            open_or_create_store(Journal(), path, subject_id="SOMEONE-ELSE", max_page_count=4096,  # type: ignore[arg-type]
                                 accepted_subject_ids=("ALSO-NOT-IT",))
    finally:
        history_adoption.adopted_history_baseline = original  # type: ignore[assignment]


def test_the_pre_rename_entry_point_still_runs_the_renamed_server() -> None:
    """A unit whose ExecStart is still ``python -m suzka.api.server`` must keep working after the code is renamed."""

    import hiori.api.server as renamed
    import suzka.api.server as legacy

    assert legacy.main is renamed.main


def _path_fields(model: object, prefix: str = "") -> list[tuple[str, Path]]:
    from pydantic import BaseModel

    found: list[tuple[str, Path]] = []
    for name in type(model).model_fields:
        value = getattr(model, name)
        if isinstance(value, Path):
            found.append((prefix + name, value))
        elif isinstance(value, BaseModel):
            found.extend(_path_fields(value, f"{prefix}{name}."))
    return found


def test_every_default_state_path_is_still_under_the_old_data_directory() -> None:
    """Regression (2026-12-19): the first rename moved the DEFAULT data directory to ``.hiori``.  A production config that spells out only some
    sections then pointed the rest (chat_log, ...) at a new empty place, and the guard refused to start.  Until the data are moved (phase P2),
    every default relative state path must stay under ``.suzka/`` so that a config naming only some sections cannot split the state."""

    from hiori.config.settings import DEFAULT_CONFIG_PATH, load_settings

    relative = [(name, path) for name, path in _path_fields(load_settings(DEFAULT_CONFIG_PATH))
                if not path.is_absolute() and path.parts[:1] in ((".suzka",), (".hiori",))]
    assert len(relative) >= 10
    assert {path.parts[0] for _, path in relative} == {".suzka"}, [n for n, p in relative if p.parts[0] != ".suzka"]


def test_a_config_that_names_only_some_state_paths_never_trips_the_guard(tmp_path: Path) -> None:
    """The deployed shape: agent_state / event_journal / state_wal / subject_history / adapter_registry named under ``.suzka``, everything else
    left to the defaults.  With only ``./.suzka`` on disk, the guard must stay silent."""

    import hiori.api.server as server
    from hiori.config.settings import DEFAULT_CONFIG_PATH, load_settings

    (tmp_path / ".suzka").mkdir()
    settings = load_settings(DEFAULT_CONFIG_PATH)
    check_legacy_data_directory(server._configured_state_paths(settings), tmp_path)
