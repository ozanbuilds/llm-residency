"""Watch the provider docs pages the registry cites, and report changes.

This is a maintainer tool, not part of the installed package. The weekly
docs-watch workflow runs it, and so do people reviewing a change. It only uses
the standard library.

    uv run scripts/watch_docs.py check                  # report changed pages and due re-checks
    uv run scripts/watch_docs.py check --open-issues    # ...and open GitHub issues
    uv run scripts/watch_docs.py update URL [URL ...]   # record new hashes after review
    uv run scripts/watch_docs.py update                 # re-record every cited page

For each page it keeps the hash of the page's main text in
scripts/docs-hashes.json. A changed hash is a reason for a person to re-read
the page, not proof that anything relevant changed: see CONTRIBUTING.md.
"""

import argparse
import hashlib
import http.client
import json
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from html.parser import HTMLParser
from pathlib import Path

from llm_residency import Policy, Registry, load_registry

HASHES = Path(__file__).with_name("docs-hashes.json")
# A generic name: no personal details in requests to provider sites.
USER_AGENT = "llm-residency-docs-watcher"
REVIEW_DOC = "CONTRIBUTING.md"

# Entries go stale this many days after last_checked (the library's default)...
MAX_AGE_DAYS: int = Policy.model_fields["max_age_days"].default
# ...and a re-check issue opens this many days before that.
RECHECK_WARNING_DAYS = 30

# Text inside these elements is site chrome or code, not documentation.
# <aside> isn't here: platform.claude.com uses it for notes that limit what the
# surrounding text says, so a change inside one has to be noticed.
_SKIP = {
    "script",
    "style",
    "noscript",
    "template",
    "svg",
    "nav",
    "header",
    "footer",
}
# Element ids that hold a page's main text on sites without a <main> element.
_CONTENT_IDS = {"main-col-body"}  # docs.aws.amazon.com


class _MainText(HTMLParser):
    """Collects the text inside the page's content root, minus navigation and scripts."""

    def __init__(self) -> None:
        super().__init__()
        self.root_tag: str | None = None
        self.depth = 0  # how deep we are inside the root (same-name tags nest)
        self.finished = False
        self.skipping = 0
        self.parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if self.finished:
            return
        if self.root_tag is None and (
            tag == "main" or dict(attrs).get("id") in _CONTENT_IDS
        ):
            self.root_tag = tag
        if tag == self.root_tag:
            self.depth += 1
        if self.depth and tag in _SKIP:
            self.skipping += 1

    def handle_endtag(self, tag: str) -> None:
        if self.finished or not self.depth:
            return
        if tag in _SKIP and self.skipping:
            self.skipping -= 1
        if tag == self.root_tag:
            self.depth -= 1
            self.finished = self.depth == 0

    def handle_data(self, data: str) -> None:
        if self.depth and not self.skipping and not self.finished:
            self.parts.append(data)


def main_text(html: str) -> str | None:
    """The page's main text with whitespace collapsed, or ``None`` if there's no content root.

    The content root is the first ``<main>`` element, or the first element whose
    id is in ``_CONTENT_IDS``. Everything outside it (menus, footers, build ids,
    the AWS ``deployment_region`` meta tag) is ignored, so it can't cause false
    alarms.
    """
    parser = _MainText()
    parser.feed(html)
    parser.close()
    if parser.root_tag is None:
        return None
    return re.sub(r"\s+", " ", " ".join(parser.parts)).strip()


def fingerprint(text: str) -> str:
    """SHA-256 of the text, as hex."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class FetchError(Exception):
    """A page couldn't be downloaded."""


def fetch(url: str, attempts: int = 2, timeout: float = 30) -> str:
    """Download a page's HTML, trying again once after a short pause."""
    problem = "no attempt made"
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(1, attempts + 1):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                charset = response.headers.get_content_charset() or "utf-8"
                return response.read().decode(charset, errors="replace")
        except urllib.error.HTTPError as error:
            problem = f"HTTP {error.code} {error.reason}"
            if error.code < 500:  # 404 and friends won't fix themselves in 5 seconds
                break
        except (OSError, http.client.HTTPException) as error:
            # Not only URLError: a connection dropped while the response is being
            # read raises RemoteDisconnected or IncompleteRead directly.
            problem = f"{type(error).__name__}: {getattr(error, 'reason', error)}"
        if attempt < attempts:
            time.sleep(5)
    raise FetchError(problem)


# --- Comparing pages with the stored hashes --------------------------------


@dataclass(frozen=True)
class Finding:
    """Something in the registry or a cited page that a person should look at."""

    kind: str  # "changed", "unreachable", "no_content", "untracked" or "recheck_due"
    url: str | None  # the page, or None for registry-wide findings
    entries: tuple[str, ...]
    detail: str

    @property
    def title(self) -> str:
        """Issue title. It's stable, so an open issue for the same finding isn't duplicated."""
        if self.kind == "recheck_due":
            return "Re-check due: registry entries go stale soon"
        label = {
            "changed": "Docs page changed",
            "unreachable": "Docs page unreachable",
            "no_content": "Docs page has no main content",
            "untracked": "Docs page not tracked yet",
        }[self.kind]
        return f"{label}: {self.url}"


def evidence_items(registry: Registry) -> list[tuple[str, list[str], date]]:
    """Everything in the registry that carries evidence: (id, source URLs, last checked).

    That's every entry's inference claim (id: the entry id), its storage claims
    (``<entry id>:storage``), every reported-location mapping
    (``reported_locations:<provider>``) and every account setting
    (``account_settings:<id>``).
    """
    items = [
        (
            entry.id,
            [str(url) for url in entry.inference.sources],
            entry.inference.last_checked,
        )
        for entry in registry.entries
    ]
    items += [
        (f"{entry.id}:storage", [str(url) for url in claim.sources], claim.last_checked)
        for entry in registry.entries
        for claim in entry.storage
    ]
    items += [
        (
            f"reported_locations:{mapping.provider}",
            [str(url) for url in mapping.sources],
            mapping.last_checked,
        )
        for mapping in registry.reported_locations
    ]
    items += [
        (
            f"account_settings:{setting.id}",
            [str(url) for url in setting.sources],
            setting.last_checked,
        )
        for setting in registry.account_settings
    ]
    return items


def cited_pages(registry: Registry) -> dict[str, list[str]]:
    """Every source URL in the registry, with the ids of the items that cite it."""
    pages: dict[str, list[str]] = {}
    for item_id, sources, _ in evidence_items(registry):
        for url in sources:
            pages.setdefault(url, []).append(item_id)
    return dict(sorted(pages.items()))


def load_hashes(path: Path = HASHES) -> dict[str, dict]:
    """The stored hashes, keyed by URL. Missing file means nothing stored yet."""
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def save_hashes(hashes: dict[str, dict], path: Path = HASHES) -> None:
    path.write_text(
        json.dumps(hashes, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def check_pages(
    pages: dict[str, list[str]],
    stored: dict[str, dict],
    fetch: Callable[[str], str] = fetch,
) -> list[Finding]:
    """Fetch every cited page and compare its main text with the stored hash."""
    findings = []
    for url, entries in pages.items():
        cited_by = tuple(entries)
        if url not in stored:
            findings.append(
                Finding(
                    "untracked", url, cited_by, "No hash is stored for this page yet."
                )
            )
            continue
        try:
            text = main_text(fetch(url))
        except FetchError as error:
            findings.append(
                Finding("unreachable", url, cited_by, f"Fetching failed: {error}.")
            )
            continue
        if text is None:
            findings.append(
                Finding(
                    "no_content",
                    url,
                    cited_by,
                    "The page loaded, but its main content couldn't be found. "
                    "The site's layout may have changed.",
                )
            )
            continue
        before = stored[url]
        if fingerprint(text) != before["sha256"]:
            findings.append(
                Finding(
                    "changed",
                    url,
                    cited_by,
                    f"The main text changed since its hash was recorded on {before['recorded']} "
                    f"({before['chars']} → {len(text)} characters).",
                )
            )
    return findings


def record(
    urls: Sequence[str],
    stored: dict[str, dict],
    today: date,
    fetch: Callable[[str], str] = fetch,
) -> dict[str, dict]:
    """Fetch the pages and return ``stored`` updated with their current hashes."""
    updated = dict(stored)
    for url in urls:
        text = main_text(fetch(url))
        if text is None:
            raise FetchError(f"no main content found on {url}")
        updated[url] = {
            "sha256": fingerprint(text),
            "chars": len(text),
            "recorded": today.isoformat(),
        }
    return updated


# --- GitHub issues -----------------------------------------------------------


def recheck_due(
    registry: Registry,
    today: date,
    max_age_days: int = MAX_AGE_DAYS,
    warning_days: int = RECHECK_WARNING_DAYS,
) -> Finding | None:
    """Entries and mappings that go stale within ``warning_days``, or already have.

    An unchanged page never opens a "changed" issue, so without this nobody
    would be reminded to re-check its entries before they go stale.
    """
    due = []
    for item_id, _, last_checked in evidence_items(registry):
        stale_after = last_checked + timedelta(days=max_age_days)
        if (stale_after - today).days <= warning_days:
            due.append((item_id, last_checked, stale_after))
    if not due:
        return None
    lines = "\n".join(
        f"- `{entry_id}`: last checked {checked.isoformat()}, stale after {stale.isoformat()}"
        for entry_id, checked, stale in due
    )
    return Finding(
        "recheck_due",
        None,
        tuple(entry_id for entry_id, _, _ in due),
        f"These registry entries and mappings go stale within {warning_days} days, or already have:\n\n{lines}",
    )


def issue_body(finding: Finding) -> str:
    """The issue text: what was seen, which entries depend on it, and what to do."""
    if finding.kind == "recheck_due":
        return f"""{finding.detail}

Once stale, an entry is rejected by `select()` for everyone whose installed
version contains it, even if its docs never changed. Re-check and release
before then. Follow `{REVIEW_DOC}` in the repo:

- [ ] Re-read each entry's sources and compare them with its `evidence`
- [ ] Update the entries if needed, and set their `last_checked`
- [ ] Bump `registry_version` and release
- [ ] Run the tests, commit, and close this issue from the commit
"""
    cited = ", ".join(f"`{entry}`" for entry in finding.entries)
    return f"""{finding.detail}

**Page:** {finding.url}
**Cited by:** {cited}

A changed page is a reason to look, not proof that anything relevant changed.
Follow `{REVIEW_DOC}` in the repo:

- [ ] Re-read the page and compare it with each entry's `evidence`
- [ ] Update the entries, or mark them `TODO: verify`, and set their `last_checked`
- [ ] Bump `registry_version`
- [ ] Record the page's new hash: `uv run scripts/watch_docs.py update {finding.url}`
- [ ] Run the tests, commit, and close this issue from the commit
"""


Runner = Callable[[list[str]], str]


def gh(args: list[str]) -> str:
    """Run the GitHub CLI and return its output."""
    result = subprocess.run(["gh", *args], capture_output=True, text=True, check=False)
    if result.returncode != 0:
        # Show gh's own explanation (such as a missing permission) in the workflow log.
        raise RuntimeError(f"gh {' '.join(args[:2])} failed: {result.stderr.strip()}")
    return result.stdout


def open_issues(findings: Sequence[Finding], run: Runner = gh) -> list[str]:
    """Open one issue per finding, skipping findings that already have an open issue.

    Returns the titles of the issues it opened.
    """
    listed = json.loads(
        run(["issue", "list", "--state", "open", "--limit", "500", "--json", "title"])
    )
    already_open = {issue["title"] for issue in listed}
    opened = []
    for finding in findings:
        if finding.title in already_open:
            continue
        run(
            ["issue", "create", "--title", finding.title, "--body", issue_body(finding)]
        )
        opened.append(finding.title)
    return opened


# --- Command line ------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    """Run the watcher. Exit 0 when it ran, whatever it found; non-zero if it crashed."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser(
        "check", help="compare every cited page with its stored hash"
    )
    check.add_argument(
        "--open-issues", action="store_true", help="open a GitHub issue per finding"
    )
    update = commands.add_parser(
        "update", help="record the current hash of reviewed pages"
    )
    update.add_argument(
        "urls", nargs="*", metavar="URL", help="pages to record (default: all)"
    )
    args = parser.parse_args(argv)

    registry = load_registry()
    pages = cited_pages(registry)
    stored = load_hashes()

    if args.command == "update":
        unknown = [url for url in args.urls if url not in pages]
        if unknown:
            parser.error(f"not cited by any registry entry: {', '.join(unknown)}")
        urls = args.urls or list(pages)
        # Re-recording everything also drops pages no entry cites any more.
        kept = stored if args.urls else {}
        try:
            save_hashes(record(urls, kept, date.today()))
        except FetchError as error:
            print(f"error: {error} (nothing was recorded)", file=sys.stderr)
            return 1
        print(f"recorded {len(urls)} page(s) in {HASHES.name}")
        return 0

    findings = check_pages(pages, stored)
    due = recheck_due(registry, date.today())
    if due is not None:
        findings.append(due)
    for finding in findings:
        print(
            f"{finding.title}\n  {finding.detail}\n  entries: {', '.join(finding.entries)}"
        )
    print(f"{len(pages)} page(s) checked, {len(findings)} finding(s)")
    if args.open_issues and findings:
        for title in open_issues(findings):
            print(f"opened issue: {title}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
