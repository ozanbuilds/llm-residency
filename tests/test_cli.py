"""The ``llm-residency check`` command.

Most tests call ``main()`` directly with the fixture registry and a fixed date,
so they're fast and never depend on real provider data. The last tests run the
installed command in a subprocess, the way CI will.
"""

import shutil
import subprocess
import sys
from datetime import date
from pathlib import Path
from typing import Any

import pytest
import yaml

from llm_residency.cli import main

FIXTURE = Path(__file__).parent / "fixtures" / "registry.yaml"
TODAY = date(2026, 6, 1)
PINNED = "bedrock-uk-model-eu-west-2"


@pytest.fixture
def gb_policy(tmp_path: Path) -> Path:
    path = tmp_path / "policy.yaml"
    path.write_text("inference_in: GB\n", encoding="utf-8")
    return path


def check(
    policy: Path, *args: str, registry: Path = FIXTURE, today: date = TODAY
) -> int:
    return main(
        ["check", "--policy", str(policy), "--registry", str(registry), *args],
        today=today,
    )


def edited_fixture(tmp_path: Path, entry_id: str, **inference: Any) -> Path:
    """A copy of the fixture registry with one entry's inference fields changed."""
    data = yaml.safe_load(FIXTURE.read_text(encoding="utf-8"))
    entry = next(e for e in data["entries"] if e["id"] == entry_id)
    entry["inference"].update(inference)
    path = tmp_path / "registry.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


# --- The core promise: CI fails once a pinned deployment stops qualifying ----


def test_ci_fails_once_a_pinned_entry_stops_qualifying(
    tmp_path: Path, gb_policy: Path
) -> None:
    assert check(gb_policy, "--entry", PINNED) == 0

    # The provider's docs change, and the entry is updated to an EU profile.
    changed = edited_fixture(tmp_path, PINNED, countries=["DE", "GB"], label="EU")
    assert check(gb_policy, "--entry", PINNED, registry=changed) == 1

    # Or nobody re-checks the docs for more than 90 days.
    assert check(gb_policy, "--entry", PINNED, today=date(2026, 7, 31)) == 1


# --- --entry ----------------------------------------------------------------


def test_allowed_entry_prints_settings_and_when_it_goes_stale(
    gb_policy: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert check(gb_policy, "--entry", PINNED) == 0
    out = capsys.readouterr().out
    assert f"allowed: {PINNED} keeps inference in GB (registry 2026.05.01)" in out
    assert "model_id  vendor.uk-model" in out
    assert "params    region=eu-west-2 model_id=vendor.uk-model" in out
    # Checked 2026-05-01, limit 90 days: fresh up to and including 2026-07-30.
    assert "goes stale after 2026-07-30 (in 59 days)" in out
    assert "source    https://example.com/docs/uk-model" in out


def test_rejected_entry_prints_its_reason(
    gb_policy: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert check(gb_policy, "--entry", "openai-eu-model-eu") == 1
    out = capsys.readouterr().out
    assert "not allowed: openai-eu-model-eu doesn't keep inference in GB" in out
    assert "outside_policy  docs describe a multi-country area: Europe" in out


def test_pinned_entry_fails_even_if_another_deployment_of_its_model_passes(
    gb_policy: Path,
) -> None:
    # mixed-model has an allowed Bedrock London entry, but the app is pinned to
    # the global Anthropic one. Checking by model name would wrongly pass.
    assert check(gb_policy, "--entry", "anthropic-mixed-model-global") == 1
    assert check(gb_policy, "--model", "mixed-model") == 0


def test_stale_entry_is_not_allowed(
    gb_policy: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert check(gb_policy, "--entry", "bedrock-stale-model-eu-west-2") == 1
    assert (
        "stale  last checked 2026-01-15, 137 days ago (limit 90)"
        in capsys.readouterr().out
    )


def test_policy_file_can_set_max_age_days(tmp_path: Path) -> None:
    lenient = tmp_path / "lenient.yaml"
    lenient.write_text("inference_in: GB\nmax_age_days: 200\n", encoding="utf-8")
    assert check(lenient, "--entry", "bedrock-stale-model-eu-west-2") == 0


# --- --model ----------------------------------------------------------------


def test_model_passes_when_select_finds_a_deployment(
    gb_policy: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert check(gb_policy, "--model", "us-model", "--model", "mixed-model") == 0
    out = capsys.readouterr().out
    assert "allowed: bedrock-mixed-model-eu-west-2" in out
    assert "other options considered:" in out
    assert "anthropic-us-model-us" in out
    assert "anthropic-mixed-model-global" in out


def test_model_fails_with_every_reason_when_nothing_passes(
    gb_policy: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert check(gb_policy, "--model", "eu-model", "--model", "unknown-model") == 1
    out = capsys.readouterr().out
    assert "no deployment keeps inference in GB" in out
    for entry_id in (
        "openai-eu-model-eu",
        "bedrock-eu-model-eu-profile-from-eu-west-2",
        "openai-unknown-model-gb",
    ):
        assert entry_id in out


# --- The check couldn't run: exit 2 -----------------------------------------


def test_unknown_entry_suggests_close_matches(
    gb_policy: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert check(gb_policy, "--entry", "bedrock-uk-model-eu-west2") == 2
    err = capsys.readouterr().err
    assert "no entry 'bedrock-uk-model-eu-west2' in registry 2026.05.01" in err
    assert f"Did you mean: {PINNED}" in err


def test_unknown_model_is_an_error(
    gb_policy: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert check(gb_policy, "--model", "uk-modle") == 2
    assert "Did you mean: uk-model" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("inference_in: UK\n", "use 'GB'"),
        ("inference_in: NO\n", "put the code in quotes, as 'NO'"),
        ("inference-in: GB\n", "inference-in: Extra inputs are not permitted"),
        ("- GB\n", "must be a mapping"),
        ("inference_in: [GB\n", "not valid YAML"),
        ("inference_in: GB\nmax_age_days: 9999999999\n", "max_age_days"),
    ],
)
def test_bad_policy_file_is_an_error(
    tmp_path: Path, content: str, message: str, capsys: pytest.CaptureFixture[str]
) -> None:
    policy = tmp_path / "policy.yaml"
    policy.write_text(content, encoding="utf-8")
    assert check(policy, "--entry", PINNED) == 2
    assert message in capsys.readouterr().err


UNREADABLE = [
    pytest.param("inference_in: GB\n".encode("utf-16"), id="utf-16"),
    pytest.param(b"inference_in: 2026-13-45\n", id="impossible date"),
]


@pytest.mark.parametrize("content", UNREADABLE)
def test_unreadable_files_are_errors_not_rejections(
    tmp_path: Path, gb_policy: Path, content: bytes, capsys: pytest.CaptureFixture[str]
) -> None:
    # A traceback would exit 1, which means "not allowed".
    bad = tmp_path / "bad.yaml"
    bad.write_bytes(content)
    assert check(bad, "--entry", PINNED) == 2
    assert "can't read policy file" in capsys.readouterr().err
    assert check(gb_policy, "--entry", PINNED, registry=bad) == 2
    assert "can't read registry file" in capsys.readouterr().err


def test_missing_files_are_errors(
    tmp_path: Path, gb_policy: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert check(tmp_path / "nope.yaml", "--entry", PINNED) == 2
    assert "can't read policy file" in capsys.readouterr().err
    assert check(gb_policy, "--entry", PINNED, registry=tmp_path / "nope.yaml") == 2
    assert "can't read registry file" in capsys.readouterr().err


def test_invalid_registry_file_is_an_error(
    tmp_path: Path, gb_policy: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    broken = edited_fixture(tmp_path, PINNED, scope="somewhere")
    assert check(gb_policy, "--entry", PINNED, registry=broken) == 2
    assert "registry file" in capsys.readouterr().err


@pytest.mark.parametrize(
    "args",
    [
        [],  # no command
        ["check", "--entry", PINNED],  # no --policy
        ["check", "--policy", "p.yaml"],  # neither --entry nor --model
        ["check", "--policy", "p.yaml", "--entry", PINNED, "--model", "uk-model"],
    ],
)
def test_argument_mistakes_exit_2(args: list[str]) -> None:
    with pytest.raises(SystemExit) as caught:
        main(args)
    assert caught.value.code == 2


# --- The installed command --------------------------------------------------


def installed_command() -> str:
    # The console script sits next to the Python running the tests.
    command = shutil.which("llm-residency", path=str(Path(sys.executable).parent))
    assert command, "llm-residency is not installed: run `uv sync`"
    return command


def test_installed_command_shows_help() -> None:
    result = subprocess.run(
        [installed_command(), "check", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0
    assert "--entry" in result.stdout


def test_installed_command_checks_the_bundled_registry(gb_policy: Path) -> None:
    # Real data: allowed today, but its entries go stale with time, so both
    # outcomes are correct. Exit 2 or a crash would mean a real bug.
    result = subprocess.run(
        [
            installed_command(),
            "check",
            "--policy",
            str(gb_policy),
            "--model",
            "claude-sonnet-5-5",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode in (0, 1), result.stderr
    assert "keeps inference in GB" in result.stdout


# --- Storage rules in policy files ------------------------------------------


def policy_file(tmp_path: Path, content: str) -> Path:
    path = tmp_path / "policy.yaml"
    path.write_text(content, encoding="utf-8")
    return path


def test_storage_rule_fails_without_the_account_setting(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    policy = policy_file(tmp_path, "inference_in: GB\nstorage_in: GB\n")
    assert check(policy, "--entry", PINNED) == 1
    out = capsys.readouterr().out
    assert f"not allowed: {PINNED} doesn't keep inference and data at rest in GB" in out
    assert "passes if you declare account setting example-retention-none" in out


def test_declared_account_setting_passes_and_is_shown(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    policy = policy_file(
        tmp_path,
        "inference_in: GB\nstorage_in: GB\naccount_settings: [example-retention-none]\n",
    )
    assert check(policy, "--entry", PINNED) == 0
    out = capsys.readouterr().out
    assert f"allowed: {PINNED} keeps inference and data at rest in GB" in out
    assert "storage   nothing kept at rest (requires example-retention-none)" in out


def test_entry_failing_both_rules_prints_both_reasons(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    policy = policy_file(tmp_path, "inference_in: GB\nstorage_in: GB\n")
    assert check(policy, "--entry", "anthropic-us-model-us") == 1
    out = capsys.readouterr().out
    assert "docs say inference may run outside GB: US" in out
    assert "docs say data at rest may be kept outside GB: US" in out


def test_unknown_account_setting_in_a_policy_file_is_an_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    policy = policy_file(tmp_path, "storage_in: GB\naccount_settings: [example-typo]\n")
    assert check(policy, "--entry", PINNED) == 2
    assert "unknown account settings ['example-typo']" in capsys.readouterr().err
    assert check(policy, "--model", "uk-model") == 2


def test_policy_file_needs_at_least_one_rule(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    policy = policy_file(tmp_path, "max_age_days: 30\n")
    assert check(policy, "--entry", PINNED) == 2
    assert "inference_in, storage_in, or both" in capsys.readouterr().err
