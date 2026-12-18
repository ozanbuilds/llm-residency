"""The rule for a single entry: does it satisfy the policy, and if not, why not?

These call the private ``_check_entry`` directly because it holds the matching
rule that ``select()`` is built on. The entries are made up.
"""

from datetime import date, timedelta
from typing import Any

import pytest

from llm_residency import Policy, RegistryEntry, Rejection, RejectionReason
from llm_residency.selection import _check_entry as _check_all


def _check_entry(entry: RegistryEntry, policy: Policy, today: date) -> Rejection | None:
    """The one rejection an inference-only policy can produce, or None."""
    rejections = _check_all(entry, policy, today)
    assert len(rejections) <= 1
    if rejections:
        assert rejections[0].rule == "inference"
    return rejections[0] if rejections else None


TODAY = date(2026, 6, 1)
GB = Policy(inference_in="GB")


def entry(days_old: int = 0, **inference: Any) -> RegistryEntry:
    """A Bedrock entry whose inference fields can be overridden."""
    data: dict[str, Any] = {
        "scope": "countries",
        "countries": ["GB"],
        "evidence": "Example quote from a docs page.",
        "sources": ["https://example.com/docs"],
        "last_checked": TODAY - timedelta(days=days_old),
    }
    data.update(inference)
    return RegistryEntry.model_validate(
        {
            "id": "bedrock-example",
            "provider": "bedrock",
            "model": "example-model",
            "params": {"region": "eu-west-2", "model_id": "vendor.example-model"},
            "inference": data,
        }
    )


# --- Location ---------------------------------------------------------------


def test_entry_documenting_only_the_policy_country_is_allowed() -> None:
    assert _check_entry(entry(countries=["GB"]), GB, TODAY) is None


def test_entry_in_another_country_is_outside_policy() -> None:
    rejection = _check_entry(entry(countries=["US"]), GB, TODAY)
    assert rejection is not None
    assert rejection.reason == RejectionReason.OUTSIDE_POLICY
    assert rejection.detail == "docs say inference may run outside GB: US"


def test_multi_country_entry_including_the_policy_country_is_outside_policy() -> None:
    # Like Bedrock's eu. profile called from London: GB is one of several places.
    rejection = _check_entry(entry(countries=["DE", "GB", "FR"]), GB, TODAY)
    assert rejection is not None
    assert rejection.reason == RejectionReason.OUTSIDE_POLICY
    assert rejection.detail == "docs say inference may run outside GB: DE, FR"


def test_geography_is_outside_a_country_policy() -> None:
    rejection = _check_entry(
        entry(scope="geography", countries=[], label="Europe (EEA + Switzerland)"),
        GB,
        TODAY,
    )
    assert rejection is not None
    assert rejection.reason == RejectionReason.OUTSIDE_POLICY
    assert (
        rejection.detail
        == "docs describe a multi-country area: Europe (EEA + Switzerland)"
    )


def test_global_is_outside_a_country_policy() -> None:
    rejection = _check_entry(entry(scope="global", countries=[]), GB, TODAY)
    assert rejection is not None
    assert rejection.reason == RejectionReason.OUTSIDE_POLICY


def test_unknown_location_is_rejected_as_unknown() -> None:
    rejection = _check_entry(entry(scope="unknown", countries=[]), GB, TODAY)
    assert rejection is not None
    assert rejection.reason == RejectionReason.UNKNOWN
    assert rejection.detail == "docs don't say where inference runs"


def test_matching_works_for_any_country() -> None:
    us = Policy(inference_in="US")
    assert _check_entry(entry(countries=["US"]), us, TODAY) is None
    assert _check_entry(entry(countries=["GB"]), us, TODAY) is not None


# --- Staleness --------------------------------------------------------------


def test_exactly_max_age_days_old_is_still_fresh() -> None:
    assert _check_entry(entry(days_old=90), GB, TODAY) is None


def test_one_day_over_max_age_is_stale() -> None:
    rejection = _check_entry(entry(days_old=91), GB, TODAY)
    assert rejection is not None
    assert rejection.reason == RejectionReason.STALE
    assert rejection.detail == "last checked 2026-03-02, 91 days ago (limit 90)"


def test_policy_can_set_its_own_max_age() -> None:
    strict = Policy(inference_in="GB", max_age_days=30)
    assert _check_entry(entry(days_old=30), strict, TODAY) is None
    rejection = _check_entry(entry(days_old=31), strict, TODAY)
    assert rejection is not None
    assert rejection.reason == RejectionReason.STALE


@pytest.mark.parametrize(
    ("inference", "reason"),
    [
        ({"countries": ["US"]}, RejectionReason.OUTSIDE_POLICY),
        ({"scope": "global", "countries": []}, RejectionReason.OUTSIDE_POLICY),
        ({"scope": "unknown", "countries": []}, RejectionReason.UNKNOWN),
    ],
)
def test_location_is_reported_before_staleness(
    inference: dict[str, Any], reason: RejectionReason
) -> None:
    rejection = _check_entry(entry(days_old=365, **inference), GB, TODAY)
    assert rejection is not None
    assert rejection.reason == reason


# --- The rejection record ---------------------------------------------------


def test_rejection_names_the_entry_it_belongs_to() -> None:
    rejection = _check_entry(entry(countries=["US"]), GB, TODAY)
    assert rejection is not None
    assert (rejection.entry_id, rejection.provider, rejection.model) == (
        "bedrock-example",
        "bedrock",
        "example-model",
    )
