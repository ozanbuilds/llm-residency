# Contributing

Thanks for helping. Most contributions are registry fixes: a provider changed its docs, or a deployment is missing. For a new feature, please open an issue first: v0.1 deliberately covers one rule (where inference runs) and three providers.

## Set up

You need [uv](https://docs.astral.sh/uv/).

```console
git clone https://github.com/ozanbuilds/llm-residency
cd llm-residency
uv sync
```

Before every commit, run:

```console
uv run ruff check && uv run ruff format --check && uv run pytest
```

## The source rule

Every fact in the registry must come from an official provider docs page that you have read yourself.

- Put the page's URL in `sources` and the date you read it in `last_checked`.
- Quote the sentences that support the entry in `evidence`, so the next reviewer can compare without guessing what you saw.
- Never fill in a value from memory, a blog post, a forum answer or another tool's output.
- If the docs don't settle where inference runs, set `scope: unknown` and write `TODO: verify` in the evidence. `select()` rejects such entries as `unknown`, which is the safe default.
- If two official pages of the same provider disagree, record the wider claim and quote both pages. Choosing the narrower one would be your judgment, not the provider's documentation.
- Never describe an entry as "verified". It records what the docs said on a date, nothing more.

## Adding a registry entry

Entries live in [`src/llm_residency/data/registry.yaml`](src/llm_residency/data/registry.yaml). Here is a real one, annotated:

```yaml
- id: bedrock-claude-haiku-5-5-eu-west-2 # lowercase and hyphens; never renamed once released
  provider: bedrock # anthropic, openai, bedrock or azure
  model: claude-haiku-5-5 # the model maker's name: what prefer= and --model match
  params: # exactly what the app passes to the provider
    region: eu-west-2
    model_id: anthropic.claude-haiku-5-5
  inference:
    scope: countries # countries, geography, global or unknown (see below)
    countries: [GB] # ISO 3166-1 alpha-2 codes; GB, not UK
    label: eu-west-2 (London) # the provider's own name; shown to people, never matched
    evidence: >-
      Model card: "In-Region inference with the bare model ID is available in
      eu-west-2 (London) only." Model ID anthropic.claude-haiku-5-5, endpoint
      https://bedrock-runtime.eu-west-2.amazonaws.com. Regional availability
      page, In-Region: "Your requests never leave the AWS Region you specify."
    sources:
      - https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-anthropic-claude-haiku-5-5.html
      - https://docs.aws.amazon.com/bedrock/latest/userguide/models-region-compatibility.html
    last_checked: 2026-12-17
```

**Choosing a `scope`:**

- `countries`: the docs name every place inference may run. List them all. For cloud Regions, use the city the docs name beside the Region, for example `eu-west-2 (London)` → `GB`, and copy the raw Region list into `evidence` so reviewers can check your mapping.
- `geography`: the docs name a multi-country area without listing its countries, such as OpenAI's "Europe (EEA + Switzerland)". Put that name in `label`.
- `global`: inference may run anywhere the provider operates.
- `unknown`: the docs don't say. This includes regions that store data locally but don't say where they process it.

**Required `params`:**

- anthropic: `model` and `inference_geo`. Always set `inference_geo`, because a workspace can have its own default.
- openai: `base_url` and `model`.
- bedrock: `region` and `model_id`. Called from a different Region, the same cross-Region profile can route to different places, so an entry is only valid for its `region`.
- azure: `location`, `sku`, `model` and `model_version`. These are the settings to create the deployment with: the resource's region, the deployment type's SKU code (such as `Standard` or `GlobalStandard`), and the model and version. Azure decides where inference runs when the deployment is created, and apps then call their own resource and deployment name, which the registry can't know.

**Then:**

1. Bump `registry_version` to today's date (`YYYY.MM.DD`, adding `.1` for a second change on the same day).
2. Record the hash of any new source page: `uv run scripts/watch_docs.py update <url>`.
3. Run the checks. The registry tests check sources, dates and the hash file.
4. Open a pull request that links the docs pages you read.

## Storage claims and account settings

Each entry's `storage` lists where the docs say data at rest is kept. The same source rule applies, with three extra points:

- **Every kind of data at rest counts:** stored conversation state, files and batches, logs that can hold prompts or responses, and temporary storage during processing. If the docs leave any of them without a location, the claim is `unknown`.
- **`scope: none`** means the docs say nothing is written to storage. Quote the sentence that says so.
- **`requires`** names the account settings a claim depends on, such as a retention mode. Define each setting once under `account_settings` at the end of the registry, with its own evidence and sources. Keep exactly one claim with no `requires` as the default. A policy that hasn't declared a setting gets the default claim.

## Adding or correcting a reported-location mapping

`check_reported()` relies on the `reported_locations` section at the end of the registry. Each provider has one mapping, and the same source rule applies:

- `field`: where the provider reports the value, in words (for example, `usage.inference_geo in the Messages API response`).
- `complete`: `true` only if the docs present the value as the full record of where inference ran. If they say it may name one location among several, as AWS does for CloudTrail's `inferenceRegion`, use `false`.
- `values`: only the values the docs define, each with its `scope` and `countries`. A value that isn't listed is treated as `unknown`, which is the safe default. Map a cloud Region to its country through the provider's own statement of where it is, such as the Geography column on AWS's Regions page.
- `evidence`, `sources`, `last_checked`: as for entries. Then bump `registry_version` and record the hash of any new source page.

## Correcting an entry

Update the fields and replace the quote in `evidence`. Set `last_checked` only if you re-read every one of the entry's sources, then bump `registry_version`.

Never rename an entry's `id`: users pin ids in CI with `llm-residency check --entry`. If a deployment no longer exists, remove its entry. Pinned checks then fail with a clear "no entry" error, which is what should happen.

## Pull request checklist

- [ ] Every changed fact has a source URL I read and a `last_checked` date
- [ ] `evidence` quotes the docs
- [ ] `registry_version` is bumped (registry changes only)
- [ ] New source pages are recorded with `scripts/watch_docs.py update`
- [ ] `ruff check`, `ruff format --check` and `pytest` pass

## Reviewing a docs-watch issue

The weekly docs-watch workflow (`.github/workflows/docs-watch.yml`) opens an issue when something needs a person's eyes. This section is what to do next. The watcher never changes the registry itself: a changed page is a reason to look, not proof that anything changed. Every edit follows [the source rule](#the-source-rule), and entry ids are never renamed.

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
4. Release a new version (the Release workflow in `.github/workflows/release.yml`), so users get the fresh dates.
