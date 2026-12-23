"""The ``llm-residency`` command-line tool, for CI.

``llm-residency check`` exits 0 when the pinned deployment satisfies the policy,
1 when it doesn't, and 2 when the check couldn't run (bad arguments, an
unreadable policy or registry file, or a name the registry doesn't have).
"""

import argparse
import difflib
import sys
from collections.abc import Sequence
from datetime import date, timedelta
from pathlib import Path

import yaml
from pydantic import ValidationError

from llm_residency.models import Policy, Registry, Rejection, SelectionResult, Storage
from llm_residency.registry import load_registry
from llm_residency.selection import NoAllowedModel, select

EXIT_ALLOWED = 0
EXIT_NOT_ALLOWED = 1
EXIT_ERROR = 2


class _CheckError(Exception):
    """The check couldn't run. The message is shown to the user as is."""


def main(argv: Sequence[str] | None = None, *, today: date | None = None) -> int:
    """Run the command-line tool and return its exit code.

    Args:
        argv: The arguments, without the program name. Defaults to ``sys.argv[1:]``.
        today: The date used to judge staleness. Defaults to today; tests pass
            a fixed date.

    Returns:
        ``0`` allowed, ``1`` not allowed, ``2`` the check couldn't run.
        Mistakes that argparse catches itself (an unknown flag, a missing
        ``--policy``) exit with ``2`` through ``SystemExit``.
    """
    args = _parser().parse_args(argv)
    today = today if today is not None else date.today()
    try:
        return _check(args, today)
    except _CheckError as error:
        print(f"llm-residency: error: {error}", file=sys.stderr)
        return EXIT_ERROR


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="llm-residency",
        description="Know where your LLM inference happens.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser(
        "check",
        help="check a deployment against a residency policy",
        description=(
            "Check a pinned deployment against a residency policy. "
            "Exit codes: 0 allowed, 1 not allowed, 2 the check couldn't run."
        ),
    )
    check.add_argument(
        "--policy",
        required=True,
        type=Path,
        metavar="FILE",
        help="YAML policy file, for example containing 'inference_in: GB'",
    )
    pin = check.add_mutually_exclusive_group(required=True)
    pin.add_argument(
        "--entry",
        metavar="ID",
        help="registry entry id of the exact deployment your app is configured to use",
    )
    pin.add_argument(
        "--model",
        action="append",
        metavar="NAME",
        help=(
            "model name your app passes to select(); repeat it in your prefer order. "
            "Passes if select() would find an allowed deployment"
        ),
    )
    check.add_argument(
        "--registry",
        type=Path,
        metavar="FILE",
        help="registry file to check against (default: the one bundled with this version)",
    )
    return parser


def _check(args: argparse.Namespace, today: date) -> int:
    policy = _load_policy(args.policy)
    registry = _load_registry(args.registry)

    if args.entry is not None:
        entries = {entry.id: entry for entry in registry.entries}
        if args.entry not in entries:
            raise _CheckError(_not_found("entry", args.entry, list(entries), registry))
        entry = entries[args.entry]
        # Checking a one-entry registry runs exactly the rules select() uses.
        # It keeps the account settings, so the policy's declared ones resolve.
        only_this = Registry(
            schema_version=registry.schema_version,
            registry_version=registry.registry_version,
            entries=[entry],
            account_settings=registry.account_settings,
        )
        try:
            result = select(policy, [entry.model], registry=only_this, today=today)
        except NoAllowedModel as error:
            print(
                f"not allowed: {entry.id} doesn't keep {policy.describe()} "
                f"(registry {registry.registry_version})"
            )
            reason_width = max(len(r.reason) for r in error.rejected)
            for rejection in error.rejected:
                print(f"  {rejection.reason:<{reason_width}}  {rejection.detail}")
            return EXIT_NOT_ALLOWED
        except ValueError as error:  # an account setting the registry doesn't define
            raise _CheckError(str(error)) from error
    else:
        models = sorted({entry.model for entry in registry.entries})
        for name in args.model:
            if name not in models:
                raise _CheckError(_not_found("model", name, models, registry))
        try:
            result = select(policy, args.model, registry=registry, today=today)
        except NoAllowedModel as error:
            print(error)
            return EXIT_NOT_ALLOWED
        except ValueError as error:  # an account setting the registry doesn't define
            raise _CheckError(str(error)) from error

    _print_allowed(result, policy, registry.registry_version, today)
    _print_rejected(result.rejected)
    return EXIT_ALLOWED


def _load_policy(path: Path) -> Policy:
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except OSError as error:
        raise _CheckError(f"can't read policy file {path}: {error.strerror}") from error
    except yaml.YAMLError as error:
        raise _CheckError(f"policy file {path} is not valid YAML: {error}") from error
    except ValueError as error:  # not UTF-8, or an impossible date such as 2026-13-45
        raise _CheckError(f"can't read policy file {path}: {error}") from error
    if not isinstance(data, dict):
        raise _CheckError(
            f"policy file {path} must be a mapping, such as 'inference_in: GB'"
        )
    try:
        return Policy.model_validate(data)
    except ValidationError as error:
        raise _CheckError(f"policy file {path}: {_errors(error)}") from error


def _load_registry(path: Path | None) -> Registry:
    if path is None:
        return load_registry()
    try:
        return load_registry(path)
    except OSError as error:
        raise _CheckError(
            f"can't read registry file {path}: {error.strerror}"
        ) from error
    except yaml.YAMLError as error:
        raise _CheckError(f"registry file {path} is not valid YAML: {error}") from error
    except ValidationError as error:
        raise _CheckError(f"registry file {path}: {_errors(error)}") from error
    except ValueError as error:  # not UTF-8, or an impossible date such as 2026-13-45
        raise _CheckError(f"can't read registry file {path}: {error}") from error


def _errors(error: ValidationError) -> str:
    """Pydantic's errors as one short line each, without its documentation links."""
    return "; ".join(
        f"{'.'.join(str(part) for part in err['loc'])}: "
        f"{err['msg'].removeprefix('Value error, ')}"
        for err in error.errors()
    )


def _not_found(kind: str, name: str, known: list[str], registry: Registry) -> str:
    message = f"no {kind} {name!r} in registry {registry.registry_version}."
    close = difflib.get_close_matches(name, known, n=3)
    if close:
        return f"{message} Did you mean: {', '.join(close)}?"
    return f"{message} Known {kind}s: {', '.join(known)}"


def _print_allowed(
    result: SelectionResult, policy: Policy, registry_version: str, today: date
) -> None:
    # The evidence that justified this result: one claim per rule in the policy.
    claims = []
    if policy.inference_in is not None:
        claims.append(result.inference)
    if result.storage is not None:
        claims.append(result.storage)
    last_checked = min(claim.last_checked for claim in claims)
    stale_after = last_checked + timedelta(days=policy.max_age_days)
    print(
        f"allowed: {result.entry_id} keeps {policy.describe()} (registry {registry_version})"
    )
    print(f"  model_id  {result.model_id}")
    print(
        f"  params    {' '.join(f'{key}={value}' for key, value in result.params.items())}"
    )
    if result.storage is not None:
        print(f"  storage   {_storage_words(result.storage)}")
    print(
        f"  evidence  last checked {last_checked.isoformat()}, goes stale after "
        f"{stale_after.isoformat()} (in {(stale_after - today).days} days)"
    )
    sources = dict.fromkeys(str(url) for claim in claims for url in claim.sources)
    for source in sources:
        print(f"  source    {source}")


def _storage_words(claim: Storage) -> str:
    where = (
        "nothing kept at rest"
        if claim.scope == "none"
        else f"kept in {', '.join(claim.countries)}"
    )
    if claim.requires:
        where += f" (requires {', '.join(claim.requires)})"
    return where


def _print_rejected(rejected: list[Rejection]) -> None:
    if not rejected:
        return
    print("other options considered:")
    id_width = max(len(r.entry_id) for r in rejected)
    reason_width = max(len(r.reason) for r in rejected)
    for r in rejected:
        print(f"  {r.entry_id:<{id_width}}  {r.reason:<{reason_width}}  {r.detail}")
