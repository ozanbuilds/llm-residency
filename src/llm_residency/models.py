"""Data models for the registry, policies and selection results.

These classes only hold and validate data. They never touch the network or the
file system. Loading the bundled registry lives in ``registry.py``.
"""

import re
from datetime import date
from enum import StrEnum
from typing import Annotated, Literal, Self

from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    HttpUrl,
    model_validator,
)

# --- Country codes ----------------------------------------------------------

_TWO_LETTERS = re.compile(r"[A-Z]{2}")

# The two mistakes people are most likely to make. Both are ISO 3166-1
# "exceptionally reserved" codes, not country codes, so without this check a
# policy using them would silently match nothing.
_NOT_COUNTRY_CODES = {
    "UK": "'UK' is not an ISO 3166-1 country code: use 'GB' for the United Kingdom.",
    "EU": (
        "'EU' is a group of countries, and a country is not a region: "
        "use one ISO 3166-1 alpha-2 country code, such as 'DE'."
    ),
}


def _reject_yaml_boolean(value: object) -> object:
    # YAML 1.1 (which PyYAML follows) reads an unquoted NO as the boolean False.
    # Without this, Norway fails with Pydantic's unhelpful "valid string" error.
    if isinstance(value, bool):
        # ValueError, not TypeError: Pydantic only turns ValueError into a
        # validation error. A TypeError would escape as a crash.
        raise ValueError(  # noqa: TRY004
            f"got the boolean {value}, not a country code. YAML reads an unquoted NO "
            "(Norway) as false: put the code in quotes, as 'NO'."
        )
    return value


def _check_country_code(value: str) -> str:
    code = value.strip().upper()
    if code in _NOT_COUNTRY_CODES:
        raise ValueError(_NOT_COUNTRY_CODES[code])
    if not _TWO_LETTERS.fullmatch(code):
        raise ValueError(
            f"{value!r} is not an ISO 3166-1 alpha-2 country code (two letters, such as 'GB')."
        )
    return code


CountryCode = Annotated[
    str, BeforeValidator(_reject_yaml_boolean), AfterValidator(_check_country_code)
]
"""An ISO 3166-1 alpha-2 country code such as ``"GB"``, upper-cased on input."""


def _check_https(url: HttpUrl) -> HttpUrl:
    if url.scheme != "https":
        raise ValueError(f"sources must use https: {url}")
    return url


HttpsUrl = Annotated[HttpUrl, AfterValidator(_check_https)]

# --- Shared base ------------------------------------------------------------


class _Model(BaseModel):
    # frozen: fields can't be reassigned after creation.
    # extra="forbid": a misspelt key in the YAML is an error, not silently ignored.
    model_config = ConfigDict(frozen=True, extra="forbid")


# --- Registry ---------------------------------------------------------------

Provider = Literal["anthropic", "openai", "bedrock"]
"""The providers v0.1 knows about."""

Scope = Literal["countries", "geography", "global", "unknown"]
"""How precisely the docs describe where inference runs (see ``Inference``)."""

# Keys each provider's params must contain, and which one holds the model ID to send.
_REQUIRED_PARAMS: dict[str, frozenset[str]] = {
    "anthropic": frozenset({"model", "inference_geo"}),
    "openai": frozenset({"base_url", "model"}),
    "bedrock": frozenset({"region", "model_id"}),
}
_MODEL_ID_PARAM: dict[str, str] = {
    "anthropic": "model",
    "openai": "model",
    "bedrock": "model_id",
}


class _Location(_Model):
    # A place described the way providers describe it. The rules that keep
    # scope, countries and label consistent live here, so registry entries and
    # reported values follow exactly the same ones.
    scope: Scope
    countries: list[CountryCode] = []
    label: str | None = None

    @model_validator(mode="after")
    def _check_scope_fields(self) -> Self:
        if self.scope == "countries" and not self.countries:
            raise ValueError("scope 'countries' needs at least one country")
        if self.scope != "countries" and self.countries:
            raise ValueError(f"scope {self.scope!r} must not list countries")
        if self.scope == "geography" and not self.label:
            raise ValueError("scope 'geography' needs a label naming the area")
        if len(set(self.countries)) != len(self.countries):
            raise ValueError(f"countries contains duplicates: {self.countries}")
        return self


class Inference(_Location):
    """Where a deployment runs inference, according to the provider's documentation.

    This is evidence, not proof: it records what a docs page said on
    ``last_checked``.

    ``scope`` says how precise that statement is:

    - ``countries``: the docs name the places inference may run, and
      ``countries`` lists every one of them as an ISO code.
    - ``geography``: the docs name a multi-country area but not its countries,
      such as "Europe (EEA + Switzerland)". ``label`` holds that name.
    - ``global``: inference may run anywhere the provider operates.
    - ``unknown``: the docs don't say where inference runs. This includes
      entries marked ``TODO: verify``.

    ``label`` is the provider's own name for the area, such as "EU". It is for
    display only and is never used for matching, because the same label means
    different countries at different providers.
    """

    evidence: str = Field(min_length=1)
    sources: list[HttpsUrl] = Field(min_length=1)
    last_checked: date


class RegistryEntry(_Model):
    """One LLM deployment: a provider, a model, and the settings that decide where it runs.

    Attributes:
        id: Unique, readable identifier, such as ``bedrock-claude-haiku-5-5-eu-west-2``.
        provider: Which API the app calls.
        model: The model maker's name for the model, such as ``claude-haiku-5-5``.
            This is what ``prefer=`` matches. The exact ID to send can differ
            (see ``model_id``).
        params: The settings the app passes to the provider. Required keys:
            anthropic ``model`` and ``inference_geo``; openai ``base_url`` and
            ``model``; bedrock ``region`` and ``model_id``.
        inference: Where the docs say inference runs, with the evidence.
    """

    id: str = Field(pattern=r"^[a-z0-9]+([.-][a-z0-9]+)*$")
    provider: Provider
    model: str = Field(min_length=1)
    params: dict[str, str]
    inference: Inference

    @model_validator(mode="after")
    def _check_params(self) -> Self:
        missing = _REQUIRED_PARAMS[self.provider] - self.params.keys()
        if missing:
            raise ValueError(f"{self.provider} params are missing {sorted(missing)}")
        return self

    @property
    def model_id(self) -> str:
        """The exact model ID to send to the provider's API.

        On Bedrock this can include a cross-Region profile prefix, for example
        ``eu.anthropic.claude-haiku-5-5``.
        """
        return self.params[_MODEL_ID_PARAM[self.provider]]


class ReportedValue(_Location):
    """One value a provider can report after a call, and the place it means.

    For example Anthropic's ``usage.inference_geo`` value ``"us"`` means
    ``countries: [US]``, and Bedrock's ``inferenceRegion`` value
    ``"eu-west-2"`` means ``countries: [GB]`` with label ``Europe (London)``.
    """

    value: str = Field(min_length=1)


class ReportedLocation(_Model):
    """What a provider's documentation says about the location it reports after a call.

    Attributes:
        provider: The provider that reports it.
        field: Where the value appears, in words, such as
            ``usage.inference_geo in the Messages API response``.
        complete: Whether the docs present the value as the full record of
            where inference ran. ``False`` means it names one location that
            served the request, and others may have been involved.
        values: Every value the docs define, each with its meaning. A value
            not listed here is treated as unknown.
        evidence: A quote from the docs supporting the mapping.
        sources: The docs pages read.
        last_checked: When they were last read.
    """

    provider: Provider
    field: str = Field(min_length=1)
    complete: bool
    values: list[ReportedValue] = Field(min_length=1)
    evidence: str = Field(min_length=1)
    sources: list[HttpsUrl] = Field(min_length=1)
    last_checked: date

    @model_validator(mode="after")
    def _check_unique_values(self) -> Self:
        names = [v.value for v in self.values]
        duplicates = sorted({n for n in names if names.count(n) > 1})
        if duplicates:
            raise ValueError(f"duplicate reported values: {duplicates}")
        return self


class Registry(_Model):
    """The whole registry file: its version, its entries and the reported-location mappings.

    ``registry_version`` is a date (``YYYY.MM.DD``, with ``.1``, ``.2``… for a
    second change on the same day). It changes whenever the data changes,
    independently of the library version.
    """

    registry_version: str = Field(pattern=r"^\d{4}\.\d{2}\.\d{2}(\.\d+)?$")
    entries: list[RegistryEntry] = Field(min_length=1)
    reported_locations: list[ReportedLocation] = []

    @model_validator(mode="after")
    def _check_unique_ids(self) -> Self:
        ids = [entry.id for entry in self.entries]
        duplicates = sorted({i for i in ids if ids.count(i) > 1})
        if duplicates:
            raise ValueError(f"duplicate entry ids: {duplicates}")
        providers = [mapping.provider for mapping in self.reported_locations]
        repeated = sorted({p for p in providers if providers.count(p) > 1})
        if repeated:
            raise ValueError(
                f"more than one reported_locations mapping for: {repeated}"
            )
        return self


# --- Policy and results -----------------------------------------------------


class Policy(_Model):
    """A residency rule: where LLM inference must happen.

    Attributes:
        inference_in: The one country inference must stay in, as an ISO 3166-1
            alpha-2 code (``"GB"``, not ``"UK"``). Entries that may run in any
            other country, or anywhere in a wider region, don't satisfy it.
        max_age_days: Entries whose evidence was last checked longer ago than
            this are rejected as stale.
    """

    inference_in: CountryCode
    max_age_days: int = Field(default=90, gt=0)


class RejectionReason(StrEnum):
    """Why an entry didn't satisfy a policy. Members compare equal to their string values."""

    OUTSIDE_POLICY = "outside_policy"
    """The docs say inference may run somewhere the policy doesn't allow."""
    UNKNOWN = "unknown"
    """The docs don't say where inference runs."""
    STALE = "stale"
    """The evidence was last checked longer ago than the policy allows."""


class Rejection(_Model):
    """One registry entry that was not allowed, and why."""

    entry_id: str
    provider: Provider
    model: str
    reason: RejectionReason
    detail: str


class SelectionResult(_Model):
    """The deployment chosen for a policy, plus why every other entry was rejected.

    Attributes:
        entry_id: The registry entry that was chosen.
        provider: Which API to call.
        model: The model maker's name (what ``prefer=`` matched).
        model_id: The exact model ID to send to the API.
        params: The provider settings to pass, such as Region, base URL or
            ``inference_geo``.
        inference: Why this entry was allowed: what the docs say, the source
            URLs and the date they were last checked. Worth logging next to
            the call it justified.
        rejected: Every considered entry that failed the policy, with its reason.
    """

    entry_id: str
    provider: Provider
    model: str
    model_id: str
    params: dict[str, str]
    inference: Inference
    rejected: list[Rejection] = []


class ReportedCheck(_Model):
    """Whether a location a provider reported after a call satisfies a policy.

    Returned by ``check_reported()``. By the time a provider reports where
    inference ran, it has already happened: this detects, it doesn't prevent.

    Attributes:
        provider: The provider that reported the location.
        reported: The value it reported, or ``None`` if there was none.
        allowed: ``True`` if the reported value is documented, means a place
            inside the policy, and the docs behind it aren't stale.
        reason: Why not, when ``allowed`` is ``False``.
        detail: A sentence for logs and alerts.
        countries: The countries the reported value means. Empty when the
            value is unknown or means "anywhere".
        complete: Whether the provider documents the value as the full record
            of where inference ran. When ``False``, ``allowed`` means no
            location outside the policy was reported, not that every part of
            the request stayed inside it.
        sources: The docs pages that define the reported values.
        last_checked: When those pages were last read.
    """

    provider: Provider
    reported: str | None
    allowed: bool
    reason: RejectionReason | None = None
    detail: str
    countries: list[str] = []
    complete: bool
    sources: list[HttpsUrl]
    last_checked: date

    @model_validator(mode="after")
    def _check_reason(self) -> Self:
        if self.allowed != (self.reason is None):
            raise ValueError("a check has a reason exactly when it isn't allowed")
        return self
