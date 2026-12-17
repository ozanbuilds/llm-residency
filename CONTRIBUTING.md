# Contributing

## Reviewing a docs-watch issue

The weekly docs-watch workflow (`.github/workflows/docs-watch.yml`) opens an issue when something needs a person's eyes. This section is what to do next. The watcher never changes the registry itself: a changed page is a reason to look, not proof that anything changed.

### The rules for every registry change

- **Only facts from an official provider docs page you have read**, recorded with its URL in `sources` and the date in `last_checked`. Never fill in values from memory.
- **Quote the docs in `evidence`**, so the next reviewer can compare without guessing what you saw.
- **If the docs don't settle it**, set `scope: unknown` and write `TODO: verify` in the evidence. `select()` then rejects the entry as `unknown`, which is the safe default.
- **Never call an entry "verified".** It records what the docs said on a date, nothing more.
- **Never rename an entry `id`.** Users pin ids in CI with `llm-residency check --entry`, so a rename breaks their check. If a deployment no longer exists, remove its entry: pinned checks then fail with a clear "no entry" error, which is what should happen.

### Docs page changed

1. Open the page from the issue. For each entry the issue lists, compare the page with the entry's `evidence`, `inference` (`scope`, `countries`, `label`) and `params`.
2. If something relevant changed, update those fields and replace the quote in `evidence`. If the page no longer supports the entry, mark it `unknown` with `TODO: verify`.
3. Set `last_checked` to today **only on entries whose sources you have now re-read in full**. Some entries cite several pages, and re-reading one of them doesn't re-check the others.
4. Bump `registry_version` to today's date (`YYYY.MM.DD`, adding `.1` for a second change on the same day). Do this for any change to the registry file, including a date-only one.
5. Record the page's new hash: `uv run scripts/watch_docs.py update <url>`.
6. Run the checks: `uv run ruff check && uv run ruff format --check && uv run pytest`.
7. Commit with a message such as `Registry: re-check Bedrock Sonnet 5.5 model card`, and put `Closes #<issue>` in the body.

If the change turned out to be cosmetic, still do steps 5–7. Do 3–4 as well if you re-read every source of an entry, so its staleness clock restarts.

### Docs page unreachable

A 404 usually means the page moved, which is exactly what the registry has to keep up with.

1. Find the new location, for example from the provider's docs search or a redirect notice.
2. If it moved, change the URL in every entry's `sources`, re-read the page, and follow "Docs page changed" from step 2. Then run `uv run scripts/watch_docs.py update` with no arguments. That records every cited page and drops the old URL.
3. If it's gone and nothing replaces it, mark the entries that relied on it `unknown` with `TODO: verify`.
4. If it was a temporary outage (for example a 503 that's gone now), close the issue with a comment.

### Docs page has no main content

The page loaded, but the watcher couldn't find its `<main>` element (or AWS's `main-col-body`), so the site's layout probably changed. Update `_CONTENT_IDS` or the extraction in `scripts/watch_docs.py`, add a test for the new layout to `tests/test_watch_docs.py`, then re-record the page's hash.

### Docs page not tracked yet

An entry cites a URL with no stored hash. Run `uv run scripts/watch_docs.py update <url>` and commit `scripts/docs-hashes.json`. The test suite also catches this before merge.

### Re-check due

Entries go stale 90 days after `last_checked`. A stale entry is rejected for everyone whose installed version contains it, even if its docs never changed. So entries have to be re-checked, and the new data released, before then.

1. For each entry in the issue, re-read **all** its sources and compare them with its `evidence`.
2. Update anything that changed, and set `last_checked` on every entry you re-read in full.
3. Bump `registry_version`, run the checks, commit, and close the issue.
4. Release a new version, so users get the fresh dates. This is the Milestone 4 publishing workflow.
