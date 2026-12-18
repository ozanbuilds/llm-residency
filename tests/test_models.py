"""Validation rules for the data models.

These tests use made-up entries, not the real registry, so they only test our rules.
"""

from typing import Any

import pytest
from pydantic import ValidationError

from llm_residency import (
    Inference,
    Policy,
    Registry,
    RegistryEntry,
    RejectionReason,
    ReportedCheck,
    ReportedLocation,
    SelectionResult,
)


def inference_data(**overrides: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "scope": "countries",
        "countries": ["GB"],
        "evidence": "Example quote from a docs page.",
        "sources": ["https://example.com/docs"],
        "last_checked": "2026-12-17",
    }
    data.update(overrides)
    return data


def entry_data(**overrides: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "id": "bedrock-example-eu-west-2",
        "provider": "bedrock",
        "model": "example-model",
        "params": {"region": "eu-west-2", "model_id": "vendor.example-model"},
        "inference": inference_data(),
    }
    data.update(overrides)
    return data


# --- Policy -----------------------------------------------------------------


def test_policy_upper_cases_country_and_defaults_to_90_days() -> None:
    policy = Policy(inference_in="gb")
    assert policy.inference_in == "GB"
    assert policy.max_age_days == 90


def test_policy_rejects_uk_and_points_to_gb() -> None:
    with pytest.raises(ValidationError, match="use 'GB'"):
        Policy(inference_in="UK")


def test_policy_rejects_eu_because_a_country_is_not_a_region() -> None:
    with pytest.raises(ValidationError, match="a country is not a region"):
        Policy(inference_in="EU")


@pytest.mark.parametrize("code", ["GBR", "G", "", "1A", "G B"])
def test_policy_rejects_codes_that_are_not_two_letters(code: str) -> None:
    with pytest.raises(ValidationError, match="ISO 3166-1 alpha-2"):
        Policy(inference_in=code)


@pytest.mark.parametrize("days", [0, -1])
def test_policy_max_age_must_be_positive(days: int) -> None:
    with pytest.raises(ValidationError):
        Policy(inference_in="GB", max_age_days=days)


# --- Inference --------------------------------------------------------------


def test_inference_with_countries_is_valid() -> None:
    inference = Inference(**inference_data(countries=["gb", "de"]))
    assert inference.countries == ["GB", "DE"]


def test_scope_countries_needs_countries() -> None:
    with pytest.raises(ValidationError, match="needs at least one country"):
        Inference(**inference_data(countries=[]))


@pytest.mark.parametrize("scope", ["global", "unknown", "geography"])
def test_other_scopes_must_not_list_countries(scope: str) -> None:
    with pytest.raises(ValidationError, match="must not list countries"):
        Inference(**inference_data(scope=scope, label="Somewhere"))


def test_geography_needs_a_label() -> None:
    with pytest.raises(ValidationError, match="needs a label"):
        Inference(**inference_data(scope="geography", countries=[]))


def test_global_and_unknown_scopes_are_valid_without_countries() -> None:
    assert Inference(**inference_data(scope="global", countries=[])).scope == "global"
    assert Inference(**inference_data(scope="unknown", countries=[])).scope == "unknown"


def test_duplicate_countries_are_rejected() -> None:
    with pytest.raises(ValidationError, match="duplicates"):
        Inference(**inference_data(countries=["GB", "gb"]))


def test_registry_countries_reject_uk_too() -> None:
    with pytest.raises(ValidationError, match="use 'GB'"):
        Inference(**inference_data(countries=["UK"]))


def test_sources_must_be_https() -> None:
    with pytest.raises(ValidationError, match="https"):
        Inference(**inference_data(sources=["http://example.com/docs"]))


def test_sources_must_not_be_empty() -> None:
    with pytest.raises(ValidationError):
        Inference(**inference_data(sources=[]))


def test_evidence_must_not_be_empty() -> None:
    with pytest.raises(ValidationError):
        Inference(**inference_data(evidence=""))


# --- RegistryEntry ----------------------------------------------------------


def test_valid_entry() -> None:
    entry = RegistryEntry(**entry_data())
    assert entry.inference.countries == ["GB"]


def test_misspelt_field_is_an_error_not_ignored() -> None:
    data = entry_data()
    data["inference"]["last_checkd"] = data["inference"].pop("last_checked")
    with pytest.raises(ValidationError, match="last_checkd"):
        RegistryEntry(**data)


@pytest.mark.parametrize(
    ("provider", "params", "missing"),
    [
        ("anthropic", {"model": "m"}, "inference_geo"),
        ("openai", {"model": "m"}, "base_url"),
        ("bedrock", {"region": "eu-west-2"}, "model_id"),
        (
            "azure",
            {"location": "uksouth", "sku": "Standard", "model": "gpt-x"},
            "model_version",
        ),
    ],
)
def test_each_provider_needs_its_params(
    provider: str, params: dict[str, str], missing: str
) -> None:
    with pytest.raises(ValidationError, match=missing):
        RegistryEntry(**entry_data(provider=provider, params=params))


@pytest.mark.parametrize(
    ("provider", "params", "expected"),
    [
        ("anthropic", {"model": "claude-x", "inference_geo": "us"}, "claude-x"),
        ("openai", {"model": "gpt-x", "base_url": "https://example.com/v1"}, "gpt-x"),
        ("bedrock", {"region": "eu-west-2", "model_id": "eu.vendor.x"}, "eu.vendor.x"),
        (
            "azure",
            {
                "location": "uksouth",
                "sku": "Standard",
                "model": "gpt-x",
                "model_version": "2026-01-01",
            },
            "gpt-x",
        ),
    ],
)
def test_model_id_comes_from_the_provider_specific_param(
    provider: str, params: dict[str, str], expected: str
) -> None:
    assert (
        RegistryEntry(**entry_data(provider=provider, params=params)).model_id
        == expected
    )


def test_unknown_provider_is_rejected() -> None:
    with pytest.raises(ValidationError):
        RegistryEntry(**entry_data(provider="example-cloud"))


@pytest.mark.parametrize("bad_id", ["Has-Capitals", "has spaces", "-leading-dash", ""])
def test_entry_id_format(bad_id: str) -> None:
    with pytest.raises(ValidationError):
        RegistryEntry(**entry_data(id=bad_id))


def test_entries_are_frozen() -> None:
    entry = RegistryEntry(**entry_data())
    with pytest.raises(ValidationError):
        entry.model = "something-else"  # type: ignore[misc]


# --- Registry ---------------------------------------------------------------


def test_registry_rejects_duplicate_ids() -> None:
    with pytest.raises(ValidationError, match="duplicate entry ids"):
        Registry(registry_version="2026.12.17", entries=[entry_data(), entry_data()])


@pytest.mark.parametrize("version", ["2026.12.17", "2026.12.17.1"])
def test_registry_version_accepts_dates(version: str) -> None:
    assert (
        Registry(registry_version=version, entries=[entry_data()]).registry_version
        == version
    )


@pytest.mark.parametrize("version", ["0.1.0", "2026-12-17", "26.12.17"])
def test_registry_version_rejects_non_dates(version: str) -> None:
    with pytest.raises(ValidationError):
        Registry(registry_version=version, entries=[entry_data()])


# --- Reported-location mappings ----------------------------------------------


def mapping_data(**overrides: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "provider": "bedrock",
        "field": "inferenceRegion in the CloudTrail event",
        "complete": False,
        "values": [{"value": "eu-west-2", "scope": "countries", "countries": ["GB"]}],
        "evidence": "Example quote.",
        "sources": ["https://example.com/docs"],
        "last_checked": "2026-12-18",
    }
    data.update(overrides)
    return data


def test_reported_values_follow_the_same_scope_rules_as_entries() -> None:
    with pytest.raises(ValidationError, match="needs at least one country"):
        ReportedLocation.model_validate(
            mapping_data(values=[{"value": "eu-west-2", "scope": "countries"}])
        )
    with pytest.raises(ValidationError, match="use 'GB'"):
        ReportedLocation.model_validate(
            mapping_data(
                values=[{"value": "x", "scope": "countries", "countries": ["UK"]}]
            )
        )


def test_reported_values_must_be_unique() -> None:
    value = {"value": "eu-west-2", "scope": "countries", "countries": ["GB"]}
    with pytest.raises(ValidationError, match="duplicate reported values"):
        ReportedLocation.model_validate(mapping_data(values=[value, value]))


def test_registry_allows_one_mapping_per_provider() -> None:
    data = {
        "registry_version": "2026.12.18",
        "entries": [entry_data()],
        "reported_locations": [mapping_data(), mapping_data()],
    }
    with pytest.raises(
        ValidationError, match="more than one reported_locations mapping"
    ):
        Registry.model_validate(data)


def test_reported_locations_are_optional() -> None:
    registry = Registry.model_validate(
        {"registry_version": "2026.12.18", "entries": [entry_data()]}
    )
    assert registry.reported_locations == []


# --- Results ----------------------------------------------------------------


def test_rejection_reasons_compare_equal_to_strings() -> None:
    assert RejectionReason.OUTSIDE_POLICY == "outside_policy"
    assert {r.value for r in RejectionReason} == {"outside_policy", "unknown", "stale"}


def test_selection_result_defaults_to_no_rejections() -> None:
    result = SelectionResult(
        entry_id="e",
        provider="bedrock",
        model="example-model",
        model_id="vendor.example-model",
        params={"region": "eu-west-2", "model_id": "vendor.example-model"},
        inference=inference_data(),
    )
    assert result.rejected == []


def test_reported_check_has_a_reason_exactly_when_not_allowed() -> None:
    base = {
        "provider": "bedrock",
        "reported": "eu-west-2",
        "detail": "x",
        "complete": False,
        "sources": ["https://example.com/docs"],
        "last_checked": "2026-12-18",
    }
    with pytest.raises(ValidationError, match="reason exactly when"):
        ReportedCheck.model_validate({**base, "allowed": True, "reason": "stale"})
    with pytest.raises(ValidationError, match="reason exactly when"):
        ReportedCheck.model_validate({**base, "allowed": False})


# --- Storage claims and account settings --------------------------------------


def storage_data(**overrides: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "scope": "none",
        "evidence": "Example quote.",
        "sources": ["https://example.com/docs"],
        "last_checked": "2026-12-18",
    }
    data.update(overrides)
    return data


def setting_data(**overrides: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "id": "example-setting",
        "provider": "bedrock",
        "description": "Example.",
        "evidence": "Example quote.",
        "sources": ["https://example.com/docs"],
        "last_checked": "2026-12-18",
    }
    data.update(overrides)
    return data


def registry_with(
    storage: list[dict[str, Any]], settings: list[dict[str, Any]]
) -> Registry:
    return Registry.model_validate(
        {
            "registry_version": "2026.12.18",
            "entries": [entry_data(storage=storage)],
            "account_settings": settings,
        }
    )


def test_storage_scope_none_means_nothing_kept_and_lists_no_countries() -> None:
    with pytest.raises(ValidationError, match="scope 'none' must not list countries"):
        RegistryEntry.model_validate(
            entry_data(storage=[storage_data(countries=["GB"])])
        )


def test_inference_cannot_be_none() -> None:
    with pytest.raises(ValidationError):
        Inference.model_validate(inference_data(scope="none", countries=[]))


def test_an_entry_has_at_most_one_default_storage_claim() -> None:
    with pytest.raises(ValidationError, match="more than one default claim"):
        RegistryEntry.model_validate(
            entry_data(storage=[storage_data(), storage_data(scope="unknown")])
        )


def test_storage_claims_must_reference_defined_account_settings() -> None:
    with pytest.raises(
        ValidationError, match="unknown account setting 'example-setting'"
    ):
        registry_with([storage_data(requires=["example-setting"])], [])


def test_account_setting_must_belong_to_the_entry_provider() -> None:
    with pytest.raises(ValidationError, match="belongs to openai, not bedrock"):
        registry_with(
            [storage_data(requires=["example-setting"])],
            [setting_data(provider="openai")],
        )


def test_account_setting_ids_are_unique() -> None:
    with pytest.raises(ValidationError, match="duplicate account_settings ids"):
        registry_with([], [setting_data(), setting_data()])


def test_newer_registry_schema_fails_with_a_clear_message() -> None:
    with pytest.raises(ValidationError, match="newer than this library understands"):
        Registry.model_validate(
            {
                "schema_version": 99,
                "registry_version": "2026.12.18",
                "entries": [entry_data()],
            }
        )
