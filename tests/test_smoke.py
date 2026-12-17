"""Smoke tests: the package is installed and importable."""

from importlib.metadata import version

import llm_residency


def test_package_imports() -> None:
    assert llm_residency.__doc__


def test_distribution_metadata_is_installed() -> None:
    # Reads metadata from the installed distribution, not from the source folder.
    assert version("llm-residency") == "0.1.0"
