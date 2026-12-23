"""The docs watcher (scripts/watch_docs.py), tested offline.

Pages are small HTML strings and "fetching" is a fake function, so these tests
never touch the network or GitHub.
"""

import http.client
import json
import urllib.request
from datetime import date
from pathlib import Path

import pytest
import watch_docs
from watch_docs import (
    FetchError,
    Finding,
    check_pages,
    cited_pages,
    fingerprint,
    issue_body,
    main_text,
    open_issues,
    recheck_due,
    record,
)

from llm_residency import load_registry

FIXTURE = Path(__file__).parent / "fixtures" / "registry.yaml"

PAGE = """<html><head><meta name="deployment_region" content="IAD"></head><body>
<header>Site header</header>
<nav>Menu: Home | Docs</nav>
<main>
  <h1>Data residency</h1>
  <nav>On this page</nav>
  <p>Inference runs only in
     US-based infrastructure.</p>
  <script>window.buildId = "abc123";</script>
</main>
<footer>Copyright</footer>
</body></html>"""


# --- Extracting the main text -----------------------------------------------


def test_main_text_keeps_the_content_and_drops_chrome_and_scripts() -> None:
    assert (
        main_text(PAGE)
        == "Data residency Inference runs only in US-based infrastructure."
    )


def test_changes_outside_the_main_content_dont_change_the_hash() -> None:
    other_region = PAGE.replace('content="IAD"', 'content="DUB"').replace(
        "Home", "Start"
    )
    assert fingerprint(main_text(other_region)) == fingerprint(main_text(PAGE))


def test_changes_inside_the_main_content_change_the_hash() -> None:
    edited = PAGE.replace("only in", "in")
    assert fingerprint(main_text(edited)) != fingerprint(main_text(PAGE))


def test_callouts_inside_the_main_content_are_part_of_it() -> None:
    # platform.claude.com puts notes that limit the text around them in <aside>.
    html = "<main><p>Pinned to the US.</p><aside>Not on Bedrock.</aside></main>"
    assert main_text(html) == "Pinned to the US. Not on Bedrock."


def test_aws_pages_use_the_main_col_body_div() -> None:
    html = """<body><div id="nav">Menu</div>
    <div id="main-col-body"><div class="table-contents"><p>eu-west-2 (London)</p></div>
    <p>In-Region only.</p></div>
    <div id="feedback">Did this page help you?</div></body>"""
    assert main_text(html) == "eu-west-2 (London) In-Region only."


def test_only_the_first_content_root_counts() -> None:
    assert main_text("<main>first</main><main>second</main>") == "first"


def test_page_without_a_content_root_gives_none() -> None:
    assert main_text("<body><div>No main here</div></body>") is None


# --- Fetching ----------------------------------------------------------------


@pytest.mark.parametrize(
    "error",
    [
        http.client.RemoteDisconnected("closed without response"),
        http.client.IncompleteRead(b"half a page"),
        ConnectionResetError("reset by peer"),
        TimeoutError("timed out"),
    ],
)
def test_dropped_connections_are_retried_then_reported(
    error: Exception, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Any other exception would end the whole run before it opens any issue.
    calls = []

    def drop(*args: object, **kwargs: object) -> None:
        calls.append(args)
        raise error

    monkeypatch.setattr(urllib.request, "urlopen", drop)
    monkeypatch.setattr(watch_docs.time, "sleep", lambda seconds: None)
    with pytest.raises(FetchError, match=type(error).__name__):
        watch_docs.fetch("https://example.com/docs/page")
    assert len(calls) == 2


# --- Comparing with stored hashes -------------------------------------------

URL = "https://example.com/docs/page"
PAGES = {URL: ["entry-a", "entry-b"]}


def stored_for(html: str) -> dict[str, dict]:
    text = main_text(html)
    assert text is not None
    return {
        URL: {"sha256": fingerprint(text), "chars": len(text), "recorded": "2026-12-17"}
    }


def test_unchanged_page_has_no_findings() -> None:
    assert check_pages(PAGES, stored_for(PAGE), fetch=lambda url: PAGE) == []


def test_changed_page_is_reported_with_the_entries_that_cite_it() -> None:
    edited = PAGE.replace("only in", "in")
    [finding] = check_pages(PAGES, stored_for(PAGE), fetch=lambda url: edited)
    assert finding.kind == "changed"
    assert finding.entries == ("entry-a", "entry-b")
    assert "recorded on 2026-12-17 (62 → 57 characters)" in finding.detail
    assert finding.title == f"Docs page changed: {URL}"


def test_unreachable_page_is_reported() -> None:
    def broken(url: str) -> str:
        raise FetchError("HTTP 404 Not Found")

    [finding] = check_pages(PAGES, stored_for(PAGE), fetch=broken)
    assert finding.kind == "unreachable"
    assert "HTTP 404 Not Found" in finding.detail


def test_page_whose_layout_changed_is_reported() -> None:
    [finding] = check_pages(
        PAGES, stored_for(PAGE), fetch=lambda url: "<div>redesign</div>"
    )
    assert finding.kind == "no_content"


def test_page_without_a_stored_hash_is_reported_without_fetching() -> None:
    def must_not_fetch(url: str) -> str:
        raise AssertionError("fetched")

    [finding] = check_pages(PAGES, {}, fetch=must_not_fetch)
    assert finding.kind == "untracked"


def test_record_stores_hash_size_and_date_without_changing_its_input() -> None:
    stored: dict[str, dict] = {}
    updated = record([URL], stored, date(2026, 12, 17), fetch=lambda url: PAGE)
    assert stored == {}
    assert updated == {
        URL: {
            "sha256": fingerprint(
                "Data residency Inference runs only in US-based infrastructure."
            ),
            "chars": 62,
            "recorded": "2026-12-17",
        }
    }


def test_cited_pages_lists_each_url_once_with_its_entries() -> None:
    pages = cited_pages(load_registry(FIXTURE))
    # The entry's storage claim cites the same page as its inference claim.
    assert pages["https://example.com/docs/eu-model"] == [
        "openai-eu-model-eu",
        "openai-eu-model-eu:storage",
    ]
    assert len(pages) == 12  # 9 entry pages + 2 mapping pages + 1 account setting page


def test_reported_location_mappings_are_watched_like_entries() -> None:
    pages = cited_pages(load_registry(FIXTURE))
    assert pages["https://example.com/docs/bedrock-reported"] == [
        "reported_locations:bedrock"
    ]


def test_recheck_due_includes_mappings() -> None:
    finding = recheck_due(load_registry(FIXTURE), date(2026, 6, 30))
    assert finding is not None
    assert "reported_locations:anthropic" in finding.entries


# --- Opening issues -----------------------------------------------------------


class FakeGitHub:
    """Stands in for the gh command: records calls instead of touching GitHub."""

    def __init__(self, open_titles: list[str]) -> None:
        self.open_titles = open_titles
        self.calls: list[list[str]] = []

    def __call__(self, args: list[str]) -> str:
        self.calls.append(args)
        if args[:2] == ["issue", "list"]:
            return json.dumps([{"title": title} for title in self.open_titles])
        return ""


def finding(url: str) -> Finding:
    return Finding("changed", url, ("entry-a",), "The main text changed.")


def test_opens_one_issue_per_finding() -> None:
    github = FakeGitHub(open_titles=[])
    opened = open_issues([finding(URL)], run=github)
    assert opened == [f"Docs page changed: {URL}"]
    create = github.calls[-1]
    assert create[:4] == ["issue", "create", "--title", f"Docs page changed: {URL}"]
    body = create[5]
    assert URL in body and "`entry-a`" in body
    assert f"uv run scripts/watch_docs.py update {URL}" in body
    assert "CONTRIBUTING.md" in body


def test_doesnt_duplicate_an_issue_that_is_still_open() -> None:
    other = "https://example.com/docs/other"
    github = FakeGitHub(open_titles=[f"Docs page changed: {URL}"])
    assert open_issues([finding(URL), finding(other)], run=github) == [
        f"Docs page changed: {other}"
    ]


# --- The real data ------------------------------------------------------------


def test_every_cited_page_has_a_stored_hash_and_nothing_else() -> None:
    # Adding an entry with a new source means recording its hash in the same commit.
    cited = set(cited_pages(load_registry()))
    stored = set(watch_docs.load_hashes())
    assert cited - stored == set(), "run: uv run scripts/watch_docs.py update <url>"
    assert stored - cited == set(), "run: uv run scripts/watch_docs.py update"


@pytest.mark.parametrize("record_", watch_docs.load_hashes().values())
def test_stored_hashes_are_well_formed(record_: dict) -> None:
    assert len(record_["sha256"]) == 64
    assert record_["chars"] > 0
    date.fromisoformat(record_["recorded"])


# --- Re-check due -------------------------------------------------------------
# Fixture dates: most entries were checked 2026-05-01, so they go stale after
# 2026-07-30 and are due from 2026-06-30. The stale-model entry was checked
# 2026-01-15 and went stale after 2026-04-15.


def test_recheck_is_due_30_days_before_entries_go_stale() -> None:
    registry = load_registry(FIXTURE)
    finding = recheck_due(registry, date(2026, 6, 30))
    assert finding is not None
    # Everything carrying evidence was checked 2026-05-01 or earlier, so all of it is due.
    assert len(finding.entries) == len(watch_docs.evidence_items(registry))
    assert (
        "- `bedrock-uk-model-eu-west-2`: last checked 2026-05-01, stale after 2026-07-30"
        in (finding.detail)
    )


def test_one_day_earlier_only_the_already_stale_entry_is_due() -> None:
    finding = recheck_due(load_registry(FIXTURE), date(2026, 6, 29))
    assert finding is not None
    assert finding.entries == ("bedrock-stale-model-eu-west-2",)


def test_nothing_due_gives_none() -> None:
    assert recheck_due(load_registry(FIXTURE), date(2026, 1, 1)) is None


def test_recheck_issue_has_a_stable_title_and_its_own_checklist() -> None:
    finding = recheck_due(load_registry(FIXTURE), date(2026, 6, 30))
    assert finding is not None
    assert finding.title == "Re-check due: registry entries go stale soon"
    body = issue_body(finding)
    assert "Bump `registry_version` and release" in body
    assert "watch_docs.py update" not in body  # no page hash to record


def test_recheck_warning_uses_the_library_default_age_limit() -> None:
    assert watch_docs.MAX_AGE_DAYS == 90


def test_storage_claims_and_account_settings_are_watched() -> None:
    pages = cited_pages(load_registry(FIXTURE))
    assert pages["https://example.com/docs/retention"] == [
        "account_settings:example-retention-none"
    ]
    assert (
        "bedrock-uk-model-eu-west-2:storage"
        in pages["https://example.com/docs/uk-model"]
    )
