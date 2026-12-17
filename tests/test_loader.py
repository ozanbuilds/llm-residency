"""Loading registry files with load_registry(path=...).

These tests write small YAML files to a temporary folder, so they don't depend
on the real bundled registry.
"""

from datetime import date
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from llm_residency import load_registry

MINIMAL = """\
registry_version: "2026.12.17"
entries:
  - id: example-gb
    provider: bedrock
    model: example-model
    params:
      region: eu-west-2
      model_id: vendor.example-model
    inference:
      scope: countries
      countries: [GB]
      evidence: "Example quote."
      sources: [https://example.com/docs]
      last_checked: 2026-12-17
"""


def write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "registry.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_loads_a_valid_file(tmp_path: Path) -> None:
    registry = load_registry(write(tmp_path, MINIMAL))
    assert registry.registry_version == "2026.12.17"
    [entry] = registry.entries
    assert entry.inference.countries == ["GB"]
    assert entry.inference.last_checked == date(2026, 12, 17)


def test_invalid_yaml_raises_yaml_error(tmp_path: Path) -> None:
    with pytest.raises(yaml.YAMLError):
        load_registry(write(tmp_path, "entries: [unclosed"))


def test_rule_violations_raise_validation_error(tmp_path: Path) -> None:
    broken = MINIMAL.replace("      sources: [https://example.com/docs]\n", "")
    with pytest.raises(ValidationError, match="sources"):
        load_registry(write(tmp_path, broken))


def test_the_norway_problem_fails_loudly(tmp_path: Path) -> None:
    # YAML 1.1 (which PyYAML follows) reads an unquoted NO as the boolean False.
    # Validation must reject it, not silently drop Norway.
    norway = MINIMAL.replace("countries: [GB]", "countries: [GB, NO]")
    with pytest.raises(ValidationError, match="put the code in quotes, as 'NO'"):
        load_registry(write(tmp_path, norway))
    quoted = MINIMAL.replace("countries: [GB]", "countries: [GB, 'NO']")
    assert load_registry(write(tmp_path, quoted)).entries[0].inference.countries == [
        "GB",
        "NO",
    ]


def test_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_registry(tmp_path / "nope.yaml")
