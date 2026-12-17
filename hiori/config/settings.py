"""Configuration loading utilities."""

from collections.abc import Mapping
from functools import lru_cache
import os
from pathlib import Path
from typing import Any

import yaml  # type: ignore[import-untyped]  # PyYAML has no bundled stubs in the frozen baseline.

from hiori.config.schema import Settings


CONFIG_PATH_ENV = "HIORI_CONFIG_PATH"
# The project was renamed (SUZKA -> HIORI).  Until every deployment's env file is updated, the old name is still read (the new
# name wins when both are set).  Remove once /etc/project-hiori/backend.env and any scripts use HIORI_CONFIG_PATH.
LEGACY_CONFIG_PATH_ENV = "SUZKA_CONFIG_PATH"
DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "config.yaml"


def config_path_from_env(environ: Mapping[str, str] | None = None) -> str | None:
    """The configured config path: ``HIORI_CONFIG_PATH``, else the legacy ``SUZKA_CONFIG_PATH``, else None."""

    env = os.environ if environ is None else environ
    return env.get(CONFIG_PATH_ENV) if CONFIG_PATH_ENV in env else env.get(LEGACY_CONFIG_PATH_ENV)


def load_settings(path: str | Path | None = None) -> Settings:
    """Load typed settings from a YAML configuration file."""

    if path is None:
        configured_path = config_path_from_env()
        config_path = (
            DEFAULT_CONFIG_PATH
            if configured_path is None
            else Path(configured_path)
        )
    else:
        config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as config_file:
        raw_config: dict[str, Any] = yaml.safe_load(config_file) or {}
    return Settings.model_validate(raw_config)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings."""

    return load_settings()
