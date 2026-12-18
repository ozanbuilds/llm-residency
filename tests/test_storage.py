"""The storage rule: where data at rest is kept, and declared account settings.

Uses the fixture registry's made-up storage claims (tests/fixtures/registry.yaml),
all checked 2026-05-01, and a fixed "today", like the select() tests.
"""

from collections.abc import Sequence
from datetime import date
from pathlib import Path

import pytest

from llm_residency import (
    NoAllowedModel,
    Policy,
    Registry,
    Rejection,
    RejectionReason,
    SelectionResult,
    check_reported,
    load_registry,
    select,
)

FIXTURE = Path(__file__).parent / "fixtures" / "registry.yaml"
TODAY = date(2026, 6, 1)
SETTING = "example-retention-none"

STORE_GB = Policy(storage_in="GB")
STORE_GB_WITH_SETTING = Policy(storage_in="GB", account_settings=[SETTING])
BOTH_GB = Policy(inference_in="GB", storage_in="GB")


@pytest.fixture(scope="module")
def registry() -> Registry:
    return load_registry(FIXTURE)


def run(
    registry: Registry, policy: Policy, prefer: Sequence[str], today: date = TODAY
) -> SelectionResult:
    return select(policy, prefer, registry=registry, today=today)


def rejections(
    registry: Registry, policy: Policy, prefer: Sequence[str], today: date = TODAY
) -> list[Rejection]:
    with pytest.raises(NoAllowedModel) as caught:
        run(registry, policy, prefer, today)
    return caught.value.rejected


# --- Account settings -------------------------------------------------------


def test_storage_unknown_by_default_names_the_setting_that_would_fix_it(
    registry: Registry,
) -> None:
    [rejection] = rejections(registry, STORE_GB, ["uk-model"])
    assert (rejection.rule, rejection.reason) == ("storage", RejectionReason.UNKNOWN)
    assert rejection.detail == (
        "docs don't say where all data at rest is kept; "
        "passes if you declare account setting example-retention-none"
    )


def test_declared_setting_unlocks_the_claim_that_depends_on_it(
    registry: Registry,
) -> None:
    result = run(registry, STORE_GB_WITH_SETTING, ["uk-model"])
    assert result.entry_id == "bedrock-uk-model-eu-west-2"
    assert result.storage is not None
    assert (result.storage.scope, result.storage.requires) == ("none", [SETTING])


def test_unknown_account_setting_is_an_error(registry: Registry) -> None:
    policy = Policy(storage_in="GB", account_settings=["example-retention-nope"])
    with pytest.raises(
        ValueError, match=r"unknown account settings \['example-retention-nope'\]"
    ):
        run(registry, policy, ["uk-model"])


# --- Where data at rest is kept ---------------------------------------------


def test_storage_in_another_country_is_outside_policy(registry: Registry) -> None:
    [rejection] = rejections(registry, STORE_GB, ["us-model"])
    assert (rejection.rule, rejection.reason) == (
        "storage",
        RejectionReason.OUTSIDE_POLICY,
    )
    assert rejection.detail == "docs say data at rest may be kept outside GB: US"


def test_storage_in_a_named_area_is_outside_a_country_policy(
    registry: Registry,
) -> None:
    by_id = {r.entry_id: r for r in rejections(registry, STORE_GB, ["eu-model"])}
    detail = by_id["openai-eu-model-eu"].detail
    assert detail == "docs say data at rest may be kept in a multi-country area: Europe"


def test_entry_with_no_storage_claim_is_unknown(registry: Registry) -> None:
    [rejection] = rejections(registry, STORE_GB, ["mixed-model"])[:1]
    assert rejection.reason == RejectionReason.UNKNOWN
    assert rejection.detail == "no storage claim is recorded for this deployment"


def test_storage_in_the_policy_country_is_allowed(registry: Registry) -> None:
    result = run(registry, STORE_GB, ["second-uk-model"])
    assert result.storage is not None
    assert result.storage.countries == ["GB"]


def test_old_storage_evidence_is_stale(registry: Registry) -> None:
    [rejection] = rejections(
        registry, STORE_GB, ["second-uk-model"], today=date(2026, 8, 1)
    )
    assert (rejection.rule, rejection.reason) == ("storage", RejectionReason.STALE)
    assert rejection.detail == (
        "storage evidence last checked 2026-05-01, 92 days ago (limit 90)"
    )


# --- Two rules, checked independently ---------------------------------------


def test_entry_failing_both_rules_gets_a_reason_for_each(registry: Registry) -> None:
    found = rejections(registry, BOTH_GB, ["us-model"])
    assert [(r.rule, r.reason) for r in found] == [
        ("inference", RejectionReason.OUTSIDE_POLICY),
        ("storage", RejectionReason.OUTSIDE_POLICY),
    ]


def test_rules_are_independent(registry: Registry) -> None:
    # unknown-model: inference location unknown, data at rest kept in GB.
    assert (
        run(registry, STORE_GB, ["unknown-model"]).entry_id == "openai-unknown-model-gb"
    )
    found = rejections(registry, BOTH_GB, ["unknown-model"])
    assert [(r.rule, r.reason) for r in found] == [
        ("inference", RejectionReason.UNKNOWN)
    ]


def test_inference_only_policy_ignores_storage(registry: Registry) -> None:
    result = run(registry, Policy(inference_in="GB"), ["uk-model"])
    assert result.entry_id == "bedrock-uk-model-eu-west-2"
    assert result.storage is None


def test_message_names_everything_the_policy_asks_for(registry: Registry) -> None:
    with pytest.raises(NoAllowedModel) as caught:
        run(registry, BOTH_GB, ["us-model"])
    assert str(caught.value).startswith(
        "no deployment keeps inference and data at rest in GB"
    )


# --- Policy -----------------------------------------------------------------


def test_a_policy_needs_at_least_one_rule() -> None:
    with pytest.raises(ValueError, match="inference_in, storage_in, or both"):
        Policy()


@pytest.mark.parametrize(
    ("policy", "words"),
    [
        (Policy(inference_in="GB"), "inference in GB"),
        (Policy(storage_in="GB"), "data at rest in GB"),
        (
            Policy(inference_in="GB", storage_in="GB"),
            "inference and data at rest in GB",
        ),
        (
            Policy(inference_in="US", storage_in="GB"),
            "inference in US and data at rest in GB",
        ),
    ],
)
def test_policy_describes_itself(policy: Policy, words: str) -> None:
    assert policy.describe() == words


def test_check_reported_needs_an_inference_rule(registry: Registry) -> None:
    with pytest.raises(ValueError, match="needs a policy with inference_in"):
        check_reported(STORE_GB, "bedrock", "eu-west-2", registry=registry, today=TODAY)
