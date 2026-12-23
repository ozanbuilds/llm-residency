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

Provider = Literal["anthropic", "openai", "bedrock", "azure"]
"""The providers the registry covers. ``azure`` means Foundry Models sold by Azure."""

Scope = Literal["countries", "geography", "global", "unknown"]
"""How precisely the docs describe where inference runs (see ``Inference``)."""

StorageScope = Literal["countries", "geography", "global", "unknown", "none"]
"""Like ``Scope``, plus ``none``: the docs say nothing is kept at rest (see ``Storage``)."""

Rule = Literal["inference", "storage"]
"""Which part of a policy a rejection is about."""

SCHEMA_VERSION = 2
"""The newest registry file format this version of the library understands."""

_SLUG = r"^[a-z0-9]+([.-][a-z0-9]+)*$"

# Keys each provider's params must contain, and which one holds the model ID to send.
_REQUIRED_PARAMS: dict[str, frozenset[str]] = {
    "anthropic": frozenset({"model", "inference_geo"}),
    "openai": frozenset({"base_url", "model"}),
    "bedrock": frozenset({"region", "model_id"}),
    # Azure fixes residency when the deployment is created, so its params are the
    # deployment's settings. Calls go to the app's own resource and deployment name.
    "azure": frozenset({"location", "sku", "model", "model_version"}),
}
_MODEL_ID_PARAM: dict[str, str] = {
    "anthropic": "model",
    "openai": "model",
    "bedrock": "model_id",
    "azure": "model",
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


class Storage(_Location):
    """Where a deployment keeps your data at rest, according to the provider's documentation.

    "At rest" means anything kept after or around a call: stored conversation
    state, files, batches, logs that contain prompts, and temporary storage
    during processing. A claim is only as good as its weakest documented part,
    so if the docs leave one of those without a location, ``scope`` is
    ``unknown``.

    ``scope`` works as for ``Inference``, plus ``none``: the docs say nothing is
    written to storage at all.

    ``requires`` lists the account settings this claim depends on, by id from
    the registry's ``account_settings``. The claim with an empty ``requires`` is
    the default. A claim with requirements applies only when a policy declares
    all of them, because the library can't see your account.
    """

    scope: StorageScope
    requires: list[str] = []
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
            ``model``; bedrock ``region`` and ``model_id``. On azure they are
            the settings to create the deployment with: ``location``, ``sku``
            (the deployment type's SKU code, such as ``Standard``), ``model``
            and ``model_version``.
        inference: Where the docs say inference runs, with the evidence.
        storage: Where the docs say data at rest is kept: at most one default
            claim, plus claims that depend on account settings. Empty means
            nothing is recorded, so a storage rule treats it as unknown.
    """

    id: str = Field(pattern=_SLUG)
    provider: Provider
    model: str = Field(min_length=1)
    params: dict[str, str]
    inference: Inference
    storage: list[Storage] = []

    @model_validator(mode="after")
    def _check_params(self) -> Self:
        missing = _REQUIRED_PARAMS[self.provider] - self.params.keys()
        if missing:
            raise ValueError(f"{self.provider} params are missing {sorted(missing)}")
        return self

    @model_validator(mode="after")
    def _check_storage_claims(self) -> Self:
        conditions = [frozenset(claim.requires) for claim in self.storage]
        if conditions.count(frozenset()) > 1:
            raise ValueError("storage has more than one default claim (empty requires)")
        if len(set(conditions)) != len(conditions):
            raise ValueError("storage has two claims with the same requires")
        return self

    @property
    def model_id(self) -> str:
        """The exact model ID to send to the provider's API.

        On Bedrock this can include a cross-Region profile prefix, for example
        ``eu.anthropic.claude-haiku-5-5``. On Azure it is the model to deploy:
        calls then name your deployment, not the model.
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


class AccountSetting(_Model):
    """A setting on a provider account that some storage claims depend on.

    The library can't see your account, so a policy declares the settings it
    has in place (``Policy.account_settings``). Each setting is documented, with
    sources, like everything else in the registry.

    Attributes:
        id: What policies and claims call it, such as
            ``bedrock-data-retention-none``.
        provider: The provider the setting belongs to.
        description: What has to be true of your account, in one sentence.
        evidence: A quote from the docs describing the setting's effect.
        sources: The docs pages read.
        last_checked: When they were last read.
    """

    id: str = Field(pattern=_SLUG)
    provider: Provider
    description: str = Field(min_length=1)
    evidence: str = Field(min_length=1)
    sources: list[HttpsUrl] = Field(min_length=1)
    last_checked: date


class Registry(_Model):
    """The whole registry file: its version, its entries and the reported-location mappings.

    ``registry_version`` is a date (``YYYY.MM.DD``, with ``.1``, ``.2``… for a
    second change on the same day). It changes whenever the data changes,
    independently of the library version.
    """

    schema_version: int = Field(default=1, ge=1)
    registry_version: str = Field(pattern=r"^\d{4}\.\d{2}\.\d{2}(\.\d+)?$")
    entries: list[RegistryEntry] = Field(min_length=1)
    reported_locations: list[ReportedLocation] = []
    account_settings: list[AccountSetting] = []

    @model_validator(mode="before")
    @classmethod
    def _check_schema_version(cls, data: object) -> object:
        # Checked before anything else, so a newer file fails with this message
        # rather than with errors about fields this version doesn't know.
        if isinstance(data, dict):
            version = data.get("schema_version", 1)
            if isinstance(version, int) and version > SCHEMA_VERSION:
                raise ValueError(
                    f"registry schema_version {version} is newer than this library "
                    f"understands ({SCHEMA_VERSION}): upgrade llm-residency"
                )
        return data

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

    @model_validator(mode="after")
    def _check_account_settings(self) -> Self:
        setting_ids = [setting.id for setting in self.account_settings]
        duplicates = sorted({i for i in setting_ids if setting_ids.count(i) > 1})
        if duplicates:
            raise ValueError(f"duplicate account_settings ids: {duplicates}")
        providers = {setting.id: setting.provider for setting in self.account_settings}
        for entry in self.entries:
            for claim in entry.storage:
                for setting_id in claim.requires:
                    if setting_id not in providers:
                        raise ValueError(
                            f"{entry.id}: storage requires unknown account setting {setting_id!r}"
                        )
                    if providers[setting_id] != entry.provider:
                        raise ValueError(
                            f"{entry.id}: account setting {setting_id!r} belongs to "
                            f"{providers[setting_id]}, not {entry.provider}"
                        )
        return self


# --- Policy and results -----------------------------------------------------


class Policy(_Model):
    """A residency policy: where inference must happen, where data at rest must stay, or both.

    Attributes:
        inference_in: The one country inference must stay in, as an ISO 3166-1
            alpha-2 code (``"GB"``, not ``"UK"``). Entries that may run in any
            other country, or anywhere in a wider region, don't satisfy it.
        storage_in: The one country data at rest must stay in. An entry whose
            docs say nothing is kept at rest also satisfies it.
        account_settings: Settings you have in place on your provider
            accounts, by id from the registry's ``account_settings``. Storage
            claims that depend on a setting count only if it's declared here.
        max_age_days: Evidence last checked longer ago than this is rejected
            as stale. At most 36500 (about 100 years).

    At least one of ``inference_in`` and ``storage_in`` must be set.
    """

    inference_in: CountryCode | None = None
    storage_in: CountryCode | None = None
    account_settings: list[str] = []
    # The upper limit keeps date arithmetic on it from overflowing.
    max_age_days: int = Field(default=90, gt=0, le=36500)

    @model_validator(mode="after")
    def _check_has_a_rule(self) -> Self:
        if self.inference_in is None and self.storage_in is None:
            raise ValueError("a policy needs inference_in, storage_in, or both")
        return self

    def describe(self) -> str:
        """The policy in words, such as ``inference in GB`` or ``inference and data at rest in GB``."""
        if self.inference_in and self.storage_in:
            if self.inference_in == self.storage_in:
                return f"inference and data at rest in {self.inference_in}"
            return f"inference in {self.inference_in} and data at rest in {self.storage_in}"
        if self.inference_in:
            return f"inference in {self.inference_in}"
        return f"data at rest in {self.storage_in}"


class RejectionReason(StrEnum):
    """Why an entry didn't satisfy a policy. Members compare equal to their string values."""

    OUTSIDE_POLICY = "outside_policy"
    """The docs say inference may run somewhere the policy doesn't allow."""
    UNKNOWN = "unknown"
    """The docs don't say where inference runs."""
    STALE = "stale"
    """The evidence was last checked longer ago than the policy allows."""


class Rejection(_Model):
    """One way a registry entry failed a policy: which rule, and why.

    An entry that fails both rules of a policy has two rejections.
    """

    entry_id: str
    provider: Provider
    model: str
    rule: Rule
    reason: RejectionReason
    detail: str


class SelectionResult(_Model):
    """The deployment chosen for a policy, plus why every other entry was rejected.

    Attributes:
        entry_id: The registry entry that was chosen.
        provider: Which API to call.
        model: The model maker's name (what ``prefer=`` matched).
        model_id: The exact model ID to send to the API (on Azure, the model
            to deploy).
        params: The provider settings to pass, such as Region, base URL or
            ``inference_geo``. On Azure, the settings to create the deployment
            with.
        inference: Why this entry was allowed: what the docs say, the source
            URLs and the date they were last checked. Worth logging next to
            the call it justified.
        storage: The storage claim that satisfied the policy's ``storage_in``,
            or ``None`` if the policy has no storage rule.
        rejected: Every considered entry that failed the policy, with its reason.
    """

    entry_id: str
    provider: Provider
    model: str
    model_id: str
    params: dict[str, str]
    inference: Inference
    storage: Storage | None = None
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
