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
    SelectionResult,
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
            f"no deployment keeps inference in {self.policy.inference_in} "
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

    chosen: RegistryEntry | None = None
    rejected: list[Rejection] = []
    for entry in _candidates(registry, prefer):
        rejection = _check_entry(entry, policy, today)
        if rejection is not None:
            rejected.append(rejection)
        elif chosen is None:
            chosen = entry

    if chosen is None:
        raise NoAllowedModel(policy, rejected, registry.registry_version)
    return SelectionResult(
        entry_id=chosen.id,
        provider=chosen.provider,
        model=chosen.model,
        model_id=chosen.model_id,
        # The registry object is shared between calls (the bundled one is
        # cached), so the caller gets copies it can change safely.
        params=dict(chosen.params),
        inference=chosen.inference.model_copy(deep=True),
        rejected=rejected,
    )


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


def _check_entry(entry: RegistryEntry, policy: Policy, today: date) -> Rejection | None:
    """Return why ``entry`` fails ``policy``, or ``None`` if the entry is allowed.

    Location is checked first. An entry is reported as stale only if its location
    would otherwise satisfy the policy, so ``stale`` always means "this would
    qualify if someone re-checked the docs".
    """
    inference = entry.inference
    country = policy.inference_in

    if inference.scope == "countries":
        # Allowed only if the docs name this one country and nothing else. An
        # EU-wide profile that includes GB is still rejected for a GB policy.
        outside = sorted(set(inference.countries) - {country})
        if outside:
            return _reject(
                entry,
                RejectionReason.OUTSIDE_POLICY,
                f"docs say inference may run outside {country}: {', '.join(outside)}",
            )
    elif inference.scope == "geography":
        return _reject(
            entry,
            RejectionReason.OUTSIDE_POLICY,
            f"docs describe a multi-country area: {inference.label}",
        )
    elif inference.scope == "global":
        return _reject(
            entry,
            RejectionReason.OUTSIDE_POLICY,
            "docs say inference may run in any geography",
        )
    else:  # "unknown"
        return _reject(
            entry,
            RejectionReason.UNKNOWN,
            "docs don't say where inference runs",
        )

    age = (today - inference.last_checked).days
    if age > policy.max_age_days:
        return _reject(
            entry,
            RejectionReason.STALE,
            f"last checked {inference.last_checked.isoformat()}, {age} days ago "
            f"(limit {policy.max_age_days})",
        )
    return None


def _reject(entry: RegistryEntry, reason: RejectionReason, detail: str) -> Rejection:
    return Rejection(
        entry_id=entry.id,
        provider=entry.provider,
        model=entry.model,
        reason=reason,
        detail=detail,
    )
