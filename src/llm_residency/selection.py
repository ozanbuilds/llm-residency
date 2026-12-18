"""Choosing a deployment that satisfies a policy.

Everything here is offline: the only file it reads is the registry bundled with
the package, and it never calls a provider.
"""

from collections.abc import Sequence
from datetime import date
from functools import cache

from llm_residency.models import (
    Policy,
    Registry,
    RegistryEntry,
    Rejection,
    RejectionReason,
    ReportedCheck,
    Rule,
    SelectionResult,
    Storage,
    _Location,
)
from llm_residency.registry import load_registry


class NoAllowedModel(Exception):
    """Raised by ``select()`` when no considered entry satisfies the policy.

    ``select()`` fails closed: it raises this rather than falling back to a
    regional or global deployment.

    Attributes:
        policy: The policy that was checked.
        rejected: Every entry that was considered, in the order considered,
            each with its reason.
        registry_version: The version of the registry that was checked.
    """

    def __init__(
        self, policy: Policy, rejected: list[Rejection], registry_version: str
    ) -> None:
        # Handing the same values to Exception keeps the error picklable, for
        # example when it crosses a process boundary.
        super().__init__(policy, rejected, registry_version)
        self.policy = policy
        self.rejected = rejected
        self.registry_version = registry_version

    def __str__(self) -> str:
        id_width = max((len(r.entry_id) for r in self.rejected), default=0)
        reason_width = max((len(r.reason) for r in self.rejected), default=0)
        header = (
            f"no deployment keeps {self.policy.describe()} "
            f"(registry {self.registry_version}). Every option was rejected:"
        )
        rows = [
            f"  {r.entry_id:<{id_width}}  {r.reason:<{reason_width}}  {r.detail}"
            for r in self.rejected
        ]
        return "\n".join([header, *rows])


def select(
    policy: Policy,
    prefer: Sequence[str] | None = None,
    *,
    registry: Registry | None = None,
    today: date | None = None,
) -> SelectionResult:
    """Choose a deployment that satisfies ``policy``, in the caller's order of preference.

    Args:
        policy: Where inference must happen.
        prefer: Model names, most preferred first, as they appear in the
            registry's ``model`` field (``"claude-sonnet-5-5"``, not a
            provider-specific ID). Only entries for these models are
            considered, so the result is always a model the caller listed.
            Leave it out to consider every entry in registry order.
        registry: The registry to check. Defaults to the one bundled with the
            package, which is loaded once and then reused.
        today: The date used to judge staleness. Defaults to today; tests pass
            a fixed date.

    Returns:
        The first allowed entry: earlier models in ``prefer`` win, and entries
        for the same model are tried in registry order. ``rejected`` lists every
        considered entry that failed, for any of the models. Entries that also
        passed but came later are not listed.

    Raises:
        NoAllowedModel: No considered entry satisfies the policy.
        ValueError: ``prefer`` is empty or names a model the registry doesn't have.
        TypeError: ``prefer`` is a single string rather than a list of names.
    """
    if registry is None:
        registry = _bundled_registry()
    if today is None:
        today = date.today()

    _check_account_settings(policy, registry)

    chosen: RegistryEntry | None = None
    rejected: list[Rejection] = []
    for entry in _candidates(registry, prefer):
        rejections = _check_entry(entry, policy, today)
        if rejections:
            rejected.extend(rejections)
        elif chosen is None:
            chosen = entry

    if chosen is None:
        raise NoAllowedModel(policy, rejected, registry.registry_version)
    storage = None
    if policy.storage_in is not None:
        claim = _storage_claim(chosen, set(policy.account_settings))
        storage = claim.model_copy(deep=True) if claim is not None else None
    return SelectionResult(
        entry_id=chosen.id,
        provider=chosen.provider,
        model=chosen.model,
        model_id=chosen.model_id,
        # The registry object is shared between calls (the bundled one is
        # cached), so the caller gets copies it can change safely.
        params=dict(chosen.params),
        inference=chosen.inference.model_copy(deep=True),
        storage=storage,
        rejected=rejected,
    )


def check_reported(
    policy: Policy,
    provider: str,
    reported: str | None,
    *,
    registry: Registry | None = None,
    today: date | None = None,
) -> ReportedCheck:
    """Check a location a provider reported after a call against ``policy``.

    This detects, it doesn't prevent: by the time a provider reports where
    inference ran, it has already happened. Use the result to log, alert or
    audit. The meaning of each reported value comes from the registry, under
    the same source rules as its entries.

    Args:
        policy: Where inference must happen.
        provider: A provider whose docs define a reported location: currently
            ``"anthropic"`` (``usage.inference_geo`` in the response) and
            ``"bedrock"`` (``inferenceRegion`` in the CloudTrail event).
        reported: The value the provider reported, exactly as given, or
            ``None`` if the response or event had none.
        registry: The registry to use. Defaults to the bundled one.
        today: The date used to judge staleness. Defaults to today.

    Returns:
        A ``ReportedCheck``. ``allowed`` is ``True`` only if the value is
        documented, means a place inside the policy, and the docs behind it
        aren't stale. A missing or undocumented value is ``unknown``. If
        ``complete`` is ``False``, the provider documents the value as one
        location among possibly several, so ``allowed`` means "no violation
        reported", not "the whole request stayed inside".

    Raises:
        ValueError: The registry defines no reported location for ``provider``,
            or ``policy`` has no ``inference_in`` (reported locations are about
            where inference ran).
    """
    if policy.inference_in is None:
        raise ValueError("check_reported() needs a policy with inference_in")
    if registry is None:
        registry = _bundled_registry()
    if today is None:
        today = date.today()

    mapping = next(
        (m for m in registry.reported_locations if m.provider == provider), None
    )
    if mapping is None:
        known = sorted(m.provider for m in registry.reported_locations)
        raise ValueError(
            f"{provider!r} has no documented reported location in registry "
            f"{registry.registry_version}. Providers with one: {known}"
        )

    def result(
        reason: RejectionReason | None, detail: str, countries: Sequence[str] = ()
    ) -> ReportedCheck:
        return ReportedCheck(
            provider=mapping.provider,
            reported=reported,
            allowed=reason is None,
            reason=reason,
            detail=detail,
            countries=list(countries),
            complete=mapping.complete,
            sources=list(mapping.sources),
            last_checked=mapping.last_checked,
        )

    if reported is None:
        return result(RejectionReason.UNKNOWN, f"{provider} reported no location")
    value = next((v for v in mapping.values if v.value == reported), None)
    if value is None:
        return result(
            RejectionReason.UNKNOWN,
            f"{provider} reported {reported!r}, which its docs don't define",
        )

    said = f"{provider} reported {reported!r}"
    if value.label and value.label != reported:
        said += f" ({value.label})"
    country = policy.inference_in
    verdict, outside = _judge(value, country)
    if verdict == "outside":
        return result(
            RejectionReason.OUTSIDE_POLICY,
            f"{said}: inference ran outside {country}: {', '.join(outside)}",
            value.countries,
        )
    if verdict == "geography":
        return result(
            RejectionReason.OUTSIDE_POLICY,
            f"{said}: inference ran in a multi-country area",
        )
    if verdict == "global":
        return result(
            RejectionReason.OUTSIDE_POLICY,
            f"{said}: inference may have run in any geography",
        )
    if verdict == "unknown":
        return result(
            RejectionReason.UNKNOWN, f"{said}: its docs don't say where that is"
        )

    age = (today - mapping.last_checked).days
    if age > policy.max_age_days:
        return result(
            RejectionReason.STALE,
            f"{said}, but the docs defining its values were last checked "
            f"{mapping.last_checked.isoformat()}, {age} days ago (limit {policy.max_age_days})",
            value.countries,
        )
    detail = f"{said}: inference ran in {', '.join(value.countries)}"
    if not mapping.complete:
        detail += f" ({provider}'s report may not name every location involved)"
    return result(None, detail, value.countries)


@cache
def _bundled_registry() -> Registry:
    return load_registry()


def _candidates(
    registry: Registry, prefer: Sequence[str] | None
) -> list[RegistryEntry]:
    """The entries to consider, in order: by position in ``prefer``, then registry order."""
    if prefer is None:
        return list(registry.entries)
    if isinstance(prefer, str):
        # A bare string is a Sequence of characters, so it would otherwise be
        # read as the model names "c", "l", "a"...
        raise TypeError(
            f"prefer must be a list of model names, not a string: use [{prefer!r}]"
        )

    models = list(dict.fromkeys(prefer))  # drops repeats, keeps order
    if not models:
        raise ValueError("prefer is empty: leave it out to consider every entry")
    known = {entry.model for entry in registry.entries}
    missing = [model for model in models if model not in known]
    if missing:
        # Fail loudly, so a typo can't silently skip the caller's first choice.
        raise ValueError(
            f"no registry entries for {missing} (registry {registry.registry_version}). "
            f"Known models: {sorted(known)}"
        )
    return [
        entry for model in models for entry in registry.entries if entry.model == model
    ]


def _judge(location: _Location, country: str) -> tuple[str, list[str]]:
    """How a described location relates to a one-country policy.

    Returns ``("inside", [])``, ``("outside", <countries outside>)``,
    ``("geography", [])``, ``("global", [])``, ``("unknown", [])`` or, for
    storage, ``("none", [])`` (nothing kept at rest, which satisfies a rule). This is
    the one place the matching rule lives: a location satisfies the policy only
    if every country it names is the policy's country. A list that includes the
    policy's country among others (an EU-wide profile that includes GB) is
    still outside, and so are named areas and "global".
    """
    if location.scope == "countries":
        outside = sorted(set(location.countries) - {country})
        return ("outside", outside) if outside else ("inside", [])
    return (location.scope, [])


def _check_account_settings(policy: Policy, registry: Registry) -> None:
    known = sorted(setting.id for setting in registry.account_settings)
    missing = [s for s in policy.account_settings if s not in known]
    if missing:
        # A typo here would silently drop the claims the setting unlocks.
        raise ValueError(
            f"unknown account settings {missing} (registry {registry.registry_version}). "
            f"Known settings: {known}"
        )


def _check_entry(entry: RegistryEntry, policy: Policy, today: date) -> list[Rejection]:
    """Return every way ``entry`` fails ``policy``: empty if the entry is allowed.

    Each rule the policy sets (inference, storage) is checked on its own, so an
    entry can fail both. Within a rule, location is checked first: ``stale`` is
    reported only if the location would otherwise satisfy the policy, so it
    always means "this would qualify if someone re-checked the docs".
    """
    rejections = []
    if policy.inference_in is not None:
        rejection = _check_inference(entry, policy, today)
        if rejection is not None:
            rejections.append(rejection)
    if policy.storage_in is not None:
        rejection = _check_storage(entry, policy, today)
        if rejection is not None:
            rejections.append(rejection)
    return rejections


def _check_inference(
    entry: RegistryEntry, policy: Policy, today: date
) -> Rejection | None:
    inference = entry.inference
    country = policy.inference_in
    assert country is not None

    verdict, outside = _judge(inference, country)
    if verdict == "outside":
        return _reject(
            entry,
            "inference",
            RejectionReason.OUTSIDE_POLICY,
            f"docs say inference may run outside {country}: {', '.join(outside)}",
        )
    if verdict == "geography":
        return _reject(
            entry,
            "inference",
            RejectionReason.OUTSIDE_POLICY,
            f"docs describe a multi-country area: {inference.label}",
        )
    if verdict == "global":
        return _reject(
            entry,
            "inference",
            RejectionReason.OUTSIDE_POLICY,
            "docs say inference may run in any geography",
        )
    if verdict == "unknown":
        return _reject(
            entry,
            "inference",
            RejectionReason.UNKNOWN,
            "docs don't say where inference runs",
        )

    age = (today - inference.last_checked).days
    if age > policy.max_age_days:
        return _reject(
            entry,
            "inference",
            RejectionReason.STALE,
            f"last checked {inference.last_checked.isoformat()}, {age} days ago "
            f"(limit {policy.max_age_days})",
        )
    return None


def _storage_claim(entry: RegistryEntry, declared: set[str]) -> Storage | None:
    """The storage claim that applies, given the account settings a policy declares.

    That's the claim with the most requirements among those whose requirements
    are all declared, which falls back to the default claim (no requirements).
    Ties go to the claim listed first. ``None`` if no claim applies.
    """
    applicable = [claim for claim in entry.storage if set(claim.requires) <= declared]
    if not applicable:
        return None
    return max(applicable, key=lambda claim: len(claim.requires))


def _check_storage(
    entry: RegistryEntry, policy: Policy, today: date
) -> Rejection | None:
    country = policy.storage_in
    assert country is not None
    declared = set(policy.account_settings)
    claim = _storage_claim(entry, declared)

    problem: tuple[RejectionReason, str] | None = None
    if claim is None:
        problem = (
            RejectionReason.UNKNOWN,
            "no storage claim is recorded for this deployment",
        )
    else:
        verdict, outside = _judge(claim, country)
        if verdict == "outside":
            problem = (
                RejectionReason.OUTSIDE_POLICY,
                f"docs say data at rest may be kept outside {country}: {', '.join(outside)}",
            )
        elif verdict == "geography":
            problem = (
                RejectionReason.OUTSIDE_POLICY,
                f"docs say data at rest may be kept in a multi-country area: {claim.label}",
            )
        elif verdict == "global":
            problem = (
                RejectionReason.OUTSIDE_POLICY,
                "docs say data at rest may be kept in any geography",
            )
        elif verdict == "unknown":
            problem = (
                RejectionReason.UNKNOWN,
                "docs don't say where all data at rest is kept",
            )

    if problem is not None:
        reason, detail = problem
        return _reject(
            entry, "storage", reason, detail + _storage_hint(entry, declared, country)
        )

    assert claim is not None
    age = (today - claim.last_checked).days
    if age > policy.max_age_days:
        return _reject(
            entry,
            "storage",
            RejectionReason.STALE,
            f"storage evidence last checked {claim.last_checked.isoformat()}, {age} days ago "
            f"(limit {policy.max_age_days})",
        )
    return None


def _storage_hint(entry: RegistryEntry, declared: set[str], country: str) -> str:
    """Name the undeclared account settings that would make storage pass, if any."""
    options = [
        sorted(set(claim.requires) - declared)
        for claim in entry.storage
        if not set(claim.requires) <= declared
        and _judge(claim, country)[0] in ("inside", "none")
    ]
    if not options:
        return ""
    missing = min(options, key=len)
    return f"; passes if you declare account setting {', '.join(missing)}"


def _reject(
    entry: RegistryEntry, rule: Rule, reason: RejectionReason, detail: str
) -> Rejection:
    return Rejection(
        entry_id=entry.id,
        provider=entry.provider,
        model=entry.model,
        rule=rule,
        reason=reason,
        detail=detail,
    )
