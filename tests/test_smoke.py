"""Smoke tests: the package is installed and importable."""

import tomllib
from importlib.metadata import version
from pathlib import Path

import llm_residency

PYPROJECT = Path(__file__).parent.parent / "pyproject.toml"


def test_package_imports() -> None:
    assert llm_residency.__doc__


def test_installed_metadata_matches_pyproject() -> None:
    # Reads metadata from the installed distribution, not from the source folder,
    # so a stale install (forgot to `uv sync` after a version bump) fails here.
    project = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))["project"]
    assert version("llm-residency") == project["version"]
