"""check_reported(): judging a location a provider reported after a call.

Uses the fixture registry's made-up mappings (tests/fixtures/registry.yaml),
checked 2026-05-01, and a fixed "today", like the select() tests.
"""

from datetime import date
from pathlib import Path

import pytest

from llm_residency import (
    Policy,
    Registry,
    RejectionReason,
    ReportedCheck,
    check_reported,
    load_registry,
)

FIXTURE = Path(__file__).parent / "fixtures" / "registry.yaml"
TODAY = date(2026, 6, 1)
GB = Policy(inference_in="GB")
US = Policy(inference_in="US")


@pytest.fixture(scope="module")
def registry() -> Registry:
    return load_registry(FIXTURE)


def check(
    registry: Registry,
    policy: Policy,
    provider: str,
    reported: str | None,
    today: date = TODAY,
) -> ReportedCheck:
    return check_reported(policy, provider, reported, registry=registry, today=today)


# --- Complete reports (Anthropic-style) ---------------------------------------


def test_reported_location_inside_the_policy_is_allowed(registry: Registry) -> None:
    result = check(registry, US, "anthropic", "us")
    assert result.allowed and result.reason is None
    assert result.countries == ["US"]
    assert result.complete
    assert result.detail == "anthropic reported 'us': inference ran in US"


def test_reported_location_outside_the_policy_is_flagged(registry: Registry) -> None:
    result = check(registry, GB, "anthropic", "us")
    assert not result.allowed
    assert result.reason == RejectionReason.OUTSIDE_POLICY
    assert result.detail == "anthropic reported 'us': inference ran outside GB: US"


def test_reported_global_never_satisfies_a_country_policy(registry: Registry) -> None:
    result = check(registry, US, "anthropic", "global")
    assert result.reason == RejectionReason.OUTSIDE_POLICY
    assert (
        result.detail
        == "anthropic reported 'global': inference may have run in any geography"
    )
    assert result.countries == []


def test_missing_report_is_unknown(registry: Registry) -> None:
    result = check(registry, US, "anthropic", None)
    assert result.reason == RejectionReason.UNKNOWN
    assert result.detail == "anthropic reported no location"


@pytest.mark.parametrize(
    "value", ["eu", "US"]
)  # undocumented, or not exactly as documented
def test_value_the_docs_dont_define_is_unknown(registry: Registry, value: str) -> None:
    result = check(registry, US, "anthropic", value)
    assert result.reason == RejectionReason.UNKNOWN
    assert result.detail == f"anthropic reported {value!r}, which its docs don't define"


# --- Partial reports (Bedrock-style) ------------------------------------------


def test_partial_report_inside_the_policy_is_allowed_with_a_caveat(
    registry: Registry,
) -> None:
    result = check(registry, GB, "bedrock", "eu-west-2")
    assert result.allowed
    assert not result.complete
    assert result.detail == (
        "bedrock reported 'eu-west-2' (Europe (London)): inference ran in GB "
        "(bedrock's report may not name every location involved)"
    )


def test_partial_report_outside_the_policy_is_still_a_violation(
    registry: Registry,
) -> None:
    result = check(registry, GB, "bedrock", "eu-central-1")
    assert result.reason == RejectionReason.OUTSIDE_POLICY
    assert result.countries == ["DE"]
    assert result.detail == (
        "bedrock reported 'eu-central-1' (Europe (Frankfurt)): inference ran outside GB: DE"
    )


# --- Staleness ------------------------------------------------------------------


def test_mapping_older_than_the_policy_limit_is_stale(registry: Registry) -> None:
    result = check(registry, GB, "bedrock", "eu-west-2", today=date(2026, 8, 1))
    assert result.reason == RejectionReason.STALE
    assert result.detail == (
        "bedrock reported 'eu-west-2' (Europe (London)), but the docs defining its values "
        "were last checked 2026-05-01, 92 days ago (limit 90)"
    )


def test_location_is_judged_before_staleness(registry: Registry) -> None:
    result = check(registry, GB, "bedrock", "eu-central-1", today=date(2026, 8, 1))
    assert result.reason == RejectionReason.OUTSIDE_POLICY


# --- The result and its sources -----------------------------------------------


def test_result_names_the_docs_behind_it(registry: Registry) -> None:
    result = check(registry, GB, "bedrock", "eu-west-2")
    assert result.provider == "bedrock"
    assert result.reported == "eu-west-2"
    assert [str(url) for url in result.sources] == [
        "https://example.com/docs/bedrock-reported"
    ]
    assert result.last_checked == date(2026, 5, 1)


# --- Mistakes -------------------------------------------------------------------


@pytest.mark.parametrize("provider", ["openai", "azure"])
def test_provider_without_a_documented_report_is_an_error(
    registry: Registry, provider: str
) -> None:
    with pytest.raises(
        ValueError, match=r"Providers with one: \['anthropic', 'bedrock'\]"
    ):
        check(registry, GB, provider, "anything")


# --- The bundled registry -------------------------------------------------------


def test_bundled_registry_maps_bedrock_london_to_gb() -> None:
    # Real data: allowed today, stale once the mapping is over 90 days old.
    result = check_reported(GB, "bedrock", "eu-west-2")
    assert result.countries == ["GB"]
    assert result.reason in (None, RejectionReason.STALE)
