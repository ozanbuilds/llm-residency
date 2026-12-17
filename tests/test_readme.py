"""The README's examples must run.

They use the real bundled registry, so the result changes as provider docs
change and as entries age. Either outcome passes: an allowed deployment, or a
NoAllowedModel that the example catches and prints. Any other error fails.
"""

import re
from pathlib import Path

import pytest

README = Path(__file__).parent.parent / "README.md"


def python_blocks() -> list[str]:
    text = README.read_text(encoding="utf-8")
    return re.findall(r"```python\n(.*?)```", text, flags=re.DOTALL)


def test_readme_has_a_python_example() -> None:
    assert python_blocks()


@pytest.mark.parametrize("block", python_blocks())
def test_readme_example_runs(block: str, capsys: pytest.CaptureFixture[str]) -> None:
    # Running code from a file is the point here, and the file is our own README.
    exec(compile(block, str(README), "exec"), {})  # noqa: S102
    assert capsys.readouterr().out
