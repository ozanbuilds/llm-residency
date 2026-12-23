"""The README's examples must run.

They use the real bundled registry, on the day of its registry_version. With
today's date they would start failing 90 days after the last re-check, with
nothing wrong in the code.
"""

import re
from datetime import date
from pathlib import Path

import pytest

from llm_residency import load_registry, selection

README = Path(__file__).parent.parent / "README.md"


def python_blocks() -> list[str]:
    text = README.read_text(encoding="utf-8")
    return re.findall(r"```python\n(.*?)```", text, flags=re.DOTALL)


def test_readme_has_a_python_example() -> None:
    assert python_blocks()


@pytest.mark.parametrize("block", python_blocks())
def test_readme_example_runs(
    block: str, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    version = load_registry().registry_version
    registry_day = date(*map(int, version.split(".")[:3]))

    class RegistryDay(date):
        @classmethod
        def today(cls) -> date:
            return registry_day

    monkeypatch.setattr(selection, "date", RegistryDay)
    # Running code from a file is the point here, and the file is our own README.
    exec(compile(block, str(README), "exec"), {})  # noqa: S102
    assert capsys.readouterr().out
