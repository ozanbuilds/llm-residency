"""llm-residency: know where your LLM inference happens.

Checks a bundled registry of LLM deployments against a residency policy, using
only what providers publish in their documentation.
"""

from llm_residency.models import (
    Inference,
    Policy,
    Registry,
    RegistryEntry,
    Rejection,
    RejectionReason,
    ReportedLocation,
    ReportedValue,
    SelectionResult,
)
from llm_residency.registry import load_registry
from llm_residency.selection import NoAllowedModel, select

__all__ = [
    "Inference",
    "NoAllowedModel",
    "Policy",
    "Registry",
    "RegistryEntry",
    "Rejection",
    "RejectionReason",
    "ReportedLocation",
    "ReportedValue",
    "SelectionResult",
    "load_registry",
    "select",
]
