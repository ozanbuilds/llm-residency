"""Load and validate the registry of LLM deployments.

The registry YAML ships inside the package (``llm_residency/data/registry.yaml``),
so loading it needs no network access and no path to the source tree.
"""

from importlib.resources import files
from pathlib import Path

import yaml

from llm_residency.models import Registry


def load_registry(path: str | Path | None = None) -> Registry:
    """Load and validate a registry file.

    Args:
        path: A registry YAML file to load instead of the bundled one. Apps
            normally leave this out; tests and tooling use it.

    Returns:
        The validated registry.

    Raises:
        FileNotFoundError: If ``path`` doesn't exist.
        yaml.YAMLError: If the file isn't valid YAML.
        pydantic.ValidationError: If the data breaks a registry rule, such as
            an entry without a source.
    """
    if path is None:
        resource = files("llm_residency") / "data" / "registry.yaml"
        text = resource.read_text(encoding="utf-8")
    else:
        text = Path(path).read_text(encoding="utf-8")
    # safe_load builds only plain data (dicts, lists, strings, numbers, dates),
    # never arbitrary Python objects.
    return Registry.model_validate(yaml.safe_load(text))
