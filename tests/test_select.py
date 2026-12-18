"""select() against a fixture registry.

The first group covers the acceptance scenarios for select(), one test each. The
fixture data is made up (tests/fixtures/registry.yaml), and "today" is fixed,
so these tests never change result when a provider or the calendar does.
"""

import pickle
from collections.abc import Sequence
from datetime import date
from pathlib import Path

import pytest

from llm_residency import (
    NoAllowedModel,
    Policy,
    Registry,
    RejectionReason,
    SelectionResult,
    load_registry,
    select,
)

FIXTURE = Path(__file__).parent / "fixtures" / "registry.yaml"
TODAY = date(2026, 6, 1)
GB = Policy(inference_in="GB")

OUTSIDE = RejectionReason.OUTSIDE_POLICY


@pytest.fixture(scope="module")
def registry() -> Registry:
    return load_registry(FIXTURE)


def run(
    registry: Registry, prefer: Sequence[str] | None, policy: Policy = GB
) -> SelectionResult:
    return select(policy, prefer, registry=registry, today=TODAY)


def reasons_when_nothing_passes(
    registry: Registry, prefer: Sequence[str]
) -> list[tuple[str, RejectionReason]]:
    with pytest.raises(NoAllowedModel) as caught:
        run(registry, prefer)
    return [(r.entry_id, r.reason) for r in caught.value.rejected]


# --- Acceptance scenarios ---------------------------------------------------


def test_entry_documenting_uk_inference_is_allowed(registry: Registry) -> None:
    result = run(registry, ["uk-model"])
    assert result.entry_id == "bedrock-uk-model-eu-west-2"
    assert result.provider == "bedrock"
    assert result.model == "uk-model"
    assert result.model_id == "vendor.uk-model"
    assert result.params == {"region": "eu-west-2", "model_id": "vendor.uk-model"}
    assert result.rejected == []


def test_entry_documenting_us_inference_only_is_outside_policy(
    registry: Registry,
) -> None:
    assert reasons_when_nothing_passes(registry, ["us-model"]) == [
        ("anthropic-us-model-us", OUTSIDE),
    ]


def test_eu_wide_entry_is_outside_a_gb_policy(registry: Registry) -> None:
    # Both forms: a named area, and a country list that includes GB.
    assert reasons_when_nothing_passes(registry, ["eu-model"]) == [
        ("openai-eu-model-eu", OUTSIDE),
        ("bedrock-eu-model-eu-profile-from-eu-west-2", OUTSIDE),
    ]


def test_entry_with_unknown_location_is_rejected_as_unknown(registry: Registry) -> None:
    assert reasons_when_nothing_passes(registry, ["unknown-model"]) == [
        ("openai-unknown-model-gb", RejectionReason.UNKNOWN),
    ]


def test_entry_checked_over_90_days_ago_is_stale(registry: Registry) -> None:
    assert reasons_when_nothing_passes(registry, ["stale-model"]) == [
        ("bedrock-stale-model-eu-west-2", RejectionReason.STALE),
    ]


def test_when_two_entries_pass_the_first_in_prefer_wins(registry: Registry) -> None:
    assert run(registry, ["second-uk-model", "uk-model"]).model == "second-uk-model"
    assert run(registry, ["uk-model", "second-uk-model"]).model == "uk-model"


def test_when_nothing_passes_it_raises_with_every_reason(registry: Registry) -> None:
    prefer = ["us-model", "eu-model", "unknown-model", "stale-model"]
    with pytest.raises(NoAllowedModel) as caught:
        run(registry, prefer)

    error = caught.value
    assert [(r.entry_id, r.reason) for r in error.rejected] == [
        ("anthropic-us-model-us", OUTSIDE),
        ("openai-eu-model-eu", OUTSIDE),
        ("bedrock-eu-model-eu-profile-from-eu-west-2", OUTSIDE),
        ("openai-unknown-model-gb", RejectionReason.UNKNOWN),
        ("bedrock-stale-model-eu-west-2", RejectionReason.STALE),
    ]
    assert error.policy == GB
    assert error.registry_version == "2026.05.01"

    message = str(error)
    assert "keeps inference in GB (registry 2026.05.01)" in message
    for rejection in error.rejected:
        assert rejection.entry_id in message
        assert rejection.detail in message


# --- Ordering and what "rejected" contains ----------------------------------


def test_one_model_with_one_allowed_deployment(registry: Registry) -> None:
    result = run(registry, ["mixed-model"])
    assert result.entry_id == "bedrock-mixed-model-eu-west-2"
    assert [(r.entry_id, r.reason) for r in result.rejected] == [
        ("anthropic-mixed-model-global", OUTSIDE),
    ]


def test_rejected_covers_every_preferred_model_not_just_the_winner(
    registry: Registry,
) -> None:
    result = run(registry, ["uk-model", "us-model"])
    assert result.model == "uk-model"
    assert [r.entry_id for r in result.rejected] == ["anthropic-us-model-us"]


def test_entries_that_passed_but_lost_are_not_listed_as_rejected(
    registry: Registry,
) -> None:
    assert run(registry, ["uk-model", "second-uk-model"]).rejected == []


def test_entries_for_the_same_model_are_tried_in_registry_order(
    registry: Registry,
) -> None:
    original = next(e for e in registry.entries if e.id == "bedrock-uk-model-eu-west-2")
    twin = original.model_copy(update={"id": "bedrock-uk-model-twin"})
    reordered = Registry(
        registry_version="2026.05.01",
        entries=[twin, original],
        account_settings=registry.account_settings,
    )
    assert run(reordered, ["uk-model"]).entry_id == "bedrock-uk-model-twin"


def test_without_prefer_every_entry_is_considered_in_registry_order(
    registry: Registry,
) -> None:
    result = run(registry, None)
    assert result.entry_id == "bedrock-uk-model-eu-west-2"
    # Three fixture entries are allowed; every other entry is listed.
    assert len(result.rejected) == len(registry.entries) - 3


def test_the_policy_country_and_age_limit_come_from_the_policy(
    registry: Registry,
) -> None:
    assert run(registry, ["us-model"], Policy(inference_in="US")).model == "us-model"
    lenient = Policy(inference_in="GB", max_age_days=200)
    assert run(registry, ["stale-model"], lenient).model == "stale-model"


# --- The result -------------------------------------------------------------


def test_result_carries_the_evidence_for_the_chosen_entry(registry: Registry) -> None:
    inference = run(registry, ["uk-model"]).inference
    assert inference.countries == ["GB"]
    assert inference.last_checked == date(2026, 5, 1)
    assert [str(url) for url in inference.sources] == [
        "https://example.com/docs/uk-model"
    ]


def test_changing_a_result_does_not_change_the_registry(registry: Registry) -> None:
    first = run(registry, ["uk-model"])
    first.params["region"] = "us-east-1"
    first.inference.countries.append("US")

    second = run(registry, ["uk-model"])
    assert second.params["region"] == "eu-west-2"
    assert second.inference.countries == ["GB"]


def test_no_allowed_model_survives_pickling(registry: Registry) -> None:
    with pytest.raises(NoAllowedModel) as caught:
        run(registry, ["us-model"])
    copy = pickle.loads(pickle.dumps(caught.value))
    assert copy.rejected == caught.value.rejected
    assert str(copy) == str(caught.value)


# --- Mistakes in prefer -----------------------------------------------------


def test_unknown_model_name_raises_and_lists_known_models(registry: Registry) -> None:
    with pytest.raises(
        ValueError, match=r"no registry entries for \['uk-modle'\]"
    ) as caught:
        run(registry, ["uk-modle", "uk-model"])
    assert "'uk-model'" in str(caught.value)


def test_empty_prefer_raises(registry: Registry) -> None:
    with pytest.raises(ValueError, match="prefer is empty"):
        run(registry, [])


def test_a_single_string_raises_instead_of_being_read_letter_by_letter(
    registry: Registry,
) -> None:
    with pytest.raises(TypeError, match=r"use \['uk-model'\]"):
        run(registry, "uk-model")


def test_repeated_names_are_considered_once(registry: Registry) -> None:
    result = run(registry, ["mixed-model", "mixed-model"])
    assert [r.entry_id for r in result.rejected] == ["anthropic-mixed-model-global"]
