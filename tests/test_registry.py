"""Checks on the real, bundled registry data.

Logic tests use small fixture files instead (tests/test_loader.py). These tests
check that the shipped data is well formed and follows the source rules.
"""

from datetime import date

import pytest

from llm_residency import Registry, RegistryEntry, load_registry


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
    newest = max(entry.inference.last_checked for entry in registry.entries)
    version_date = date(*map(int, registry.registry_version.split(".")[:3]))
    assert version_date >= newest


def test_all_three_providers_are_covered(registry: Registry) -> None:
    assert {entry.provider for entry in registry.entries} == {
        "anthropic",
        "openai",
        "bedrock",
    }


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
