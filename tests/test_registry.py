"""Checks on the real, bundled registry data.

Logic tests use small fixture files instead (tests/test_loader.py). These tests
check that the shipped data is well formed and follows the source rules.
"""

import re
from datetime import date

import pytest

from llm_residency import Registry, RegistryEntry, ReportedLocation, load_registry


@pytest.fixture(scope="module")
def registry() -> Registry:
    return load_registry()


def ids(entries: list[RegistryEntry]) -> list[str]:
    return [entry.id for entry in entries]


def test_bundled_registry_loads_and_validates(registry: Registry) -> None:
    assert registry.entries


def test_every_entry_has_an_https_source_and_a_date(registry: Registry) -> None:
    for entry in registry.entries:
        assert entry.inference.sources, entry.id
        assert all(url.scheme == "https" for url in entry.inference.sources), entry.id
        assert entry.inference.last_checked <= date.today(), entry.id


def test_registry_version_is_not_older_than_its_newest_check(
    registry: Registry,
) -> None:
    # The version must be bumped whenever an entry is re-checked or changed.
    newest = max(
        [entry.inference.last_checked for entry in registry.entries]
        + [claim.last_checked for entry in registry.entries for claim in entry.storage]
        + [mapping.last_checked for mapping in registry.reported_locations]
        + [setting.last_checked for setting in registry.account_settings]
    )
    version_date = date(*map(int, registry.registry_version.split(".")[:3]))
    assert version_date >= newest


def test_every_provider_is_covered(registry: Registry) -> None:
    assert {entry.provider for entry in registry.entries} == {
        "anthropic",
        "openai",
        "bedrock",
        "azure",
    }


def test_azure_deployment_type_matches_where_inference_runs(
    registry: Registry,
) -> None:
    # On Azure the deployment type (sku) decides the processing location, so an
    # entry whose scope contradicts its sku is a data-entry mistake.
    expected = {
        "GlobalStandard": "global",
        "DataZoneStandard": "geography",
        "Standard": "countries",
    }
    azure = [e for e in registry.entries if e.provider == "azure"]
    assert azure
    for entry in azure:
        assert entry.inference.scope == expected[entry.params["sku"]], entry.id
    by_id = {e.id: e for e in azure}
    # A regional deployment in London stays in the UK geography...
    london = by_id["azure-gpt-4o-2024-11-20-standard-uksouth"]
    assert london.inference.countries == ["GB"]
    # ...but Azure's "Europe" geography spans two countries.
    west_europe = by_id["azure-text-embedding-ada-002-2-standard-westeurope"]
    assert west_europe.inference.countries == ["IE", "NL"]


def test_the_awkward_cases_are_present(registry: Registry) -> None:
    entries = registry.entries
    scopes = {entry.inference.scope for entry in entries}
    # Anthropic's global default, OpenAI's Europe region, and the UK region
    # that stores but doesn't process data.
    assert {"global", "geography", "unknown"} <= scopes
    # A multi-country Bedrock profile (looks regional but spans countries).
    assert [e for e in entries if len(e.inference.countries) > 1], ids(entries)
    # At least one deployment documented to run inference only in GB.
    assert [e for e in entries if e.inference.countries == ["GB"]], ids(entries)


def test_unconfirmed_entries_are_never_selectable(registry: Registry) -> None:
    for entry in registry.entries:
        if "TODO: verify" in entry.inference.evidence:
            assert entry.inference.scope == "unknown", entry.id


def test_evidence_never_claims_to_be_verified(registry: Registry) -> None:
    # Entries record evidence, not proof.
    for entry in registry.entries:
        assert "verified" not in entry.inference.evidence.lower(), entry.id


# --- Reported-location mappings ----------------------------------------------


def mapping(registry: Registry, provider: str) -> ReportedLocation:
    return next(m for m in registry.reported_locations if m.provider == provider)


def test_anthropic_and_bedrock_reported_locations_are_mapped(
    registry: Registry,
) -> None:
    assert {m.provider for m in registry.reported_locations} == {"anthropic", "bedrock"}
    for m in registry.reported_locations:
        assert all(url.scheme == "https" for url in m.sources), m.provider
        assert m.last_checked <= date.today(), m.provider


def test_anthropic_reports_us_or_global_and_says_where_inference_ran(
    registry: Registry,
) -> None:
    anthropic = mapping(registry, "anthropic")
    assert anthropic.complete
    values = {v.value: (v.scope, v.countries) for v in anthropic.values}
    assert values == {"us": ("countries", ["US"]), "global": ("global", [])}


def test_bedrock_reports_one_region_among_possibly_several(registry: Registry) -> None:
    bedrock = mapping(registry, "bedrock")
    assert not bedrock.complete
    london = next(v for v in bedrock.values if v.value == "eu-west-2")
    assert (london.countries, london.label) == (["GB"], "Europe (London)")
    for value in bedrock.values:
        assert re.fullmatch(r"[a-z]{2}(-[a-z]+)+-\d", value.value), value.value
        assert value.scope == "countries" and len(value.countries) == 1, value.value


# --- Storage claims -------------------------------------------------------------


def storage_by_requires(
    entry: RegistryEntry,
) -> dict[tuple[str, ...], tuple[str, list[str]]]:
    return {tuple(c.requires): (c.scope, c.countries) for c in entry.storage}


def test_bundled_registry_uses_schema_2_with_a_default_storage_claim_everywhere(
    registry: Registry,
) -> None:
    assert registry.schema_version == 2
    for entry in registry.entries:
        assert () in storage_by_requires(entry), entry.id
        for claim in entry.storage:
            assert all(url.scheme == "https" for url in claim.sources), entry.id
            assert claim.last_checked <= date.today(), entry.id


def test_anthropic_keeps_data_at_rest_in_the_us(registry: Registry) -> None:
    for entry in registry.entries:
        if entry.provider == "anthropic":
            assert storage_by_requires(entry) == {(): ("countries", ["US"])}, entry.id


def test_openai_storage_location_is_not_fully_documented(registry: Registry) -> None:
    for entry in registry.entries:
        if entry.provider == "openai":
            assert storage_by_requires(entry) == {(): ("unknown", [])}, entry.id


def test_bedrock_london_stores_nothing_only_with_retention_mode_none(
    registry: Registry,
) -> None:
    for entry_id in [
        "bedrock-claude-haiku-5-5-eu-west-2",
        "bedrock-claude-sonnet-5-5-eu-west-2",
    ]:
        entry = next(e for e in registry.entries if e.id == entry_id)
        assert storage_by_requires(entry) == {
            (): ("unknown", []),
            ("bedrock-data-retention-none",): ("none", []),
        }
    assert [s.id for s in registry.account_settings] == ["bedrock-data-retention-none"]


def test_azure_storage_records_the_wider_of_two_conflicting_pages(
    registry: Registry,
) -> None:
    # The data privacy page says the resource's geography; the region
    # availability page says a continent-sized one. The wider claim wins.
    for entry in registry.entries:
        if entry.provider == "azure":
            [claim] = entry.storage
            assert (claim.scope, claim.requires) == ("geography", []), entry.id
            assert len(claim.sources) == 2, entry.id
