"""The examples users copy into their own repos must keep working.

The example workflow names a registry entry and a model. If either is renamed
or removed, everyone who copied it gets a broken check, so these tests fail
first. They use the real bundled registry: exit 0 or 1 is a correct answer
that depends on the data and the date, while exit 2 means the check couldn't
run at all.
"""

import re
from pathlib import Path

import pytest

from llm_residency.cli import main

EXAMPLES = Path(__file__).parent.parent / "examples"
POLICY = EXAMPLES / "policy.yaml"
WORKFLOW = EXAMPLES / "github-actions" / "llm-residency.yml"


def names_after(flag: str) -> list[str]:
    """The value after ``flag`` on each ``llm-residency ... check`` command line."""
    text = WORKFLOW.read_text(encoding="utf-8")
    return re.findall(rf"llm-residency\S* check .*{flag} (\S+)", text)


def test_example_workflow_shows_both_kinds_of_pin() -> None:
    assert names_after("--entry")
    assert names_after("--model")


@pytest.mark.parametrize("flag", ["--entry", "--model"])
def test_example_policy_and_pinned_names_work_with_the_bundled_registry(
    flag: str,
) -> None:
    for name in names_after(flag):
        assert main(["check", "--policy", str(POLICY), flag, name]) in (0, 1), name
