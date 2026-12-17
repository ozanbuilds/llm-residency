# llm-residency

**Know where your LLM inference happens.**

Some apps must keep data in one country: a UK app's data may have to stay in the UK. You pick an LLM deployment that meets that rule, but providers change things. A model moves to a multi-region profile, a default switches to "global", an endpoint moves. Your app keeps working, and inference quietly happens somewhere else.

llm-residency checks LLM deployments against a residency policy, using what providers publish in their documentation. It tells your app exactly which deployment to call, or fails loudly, in code and in CI.

> **Not legal advice.** llm-residency reports what provider documentation says. It doesn't guarantee compliance with any law or contract.

## Install

```console
pip install llm-residency
```

It needs Python 3.11 or later, and depends only on Pydantic and PyYAML. It works offline, because the registry of deployments ships inside the package.

## Example: keep inference in the UK

```python
from llm_residency import NoAllowedModel, Policy, select

policy = Policy(inference_in="GB")

try:
    result = select(policy, prefer=["claude-sonnet-5-5", "gpt-6-luna"])
except NoAllowedModel as error:
    print(error)  # every option considered, and why it was rejected
else:
    print(result.provider, result.model_id, result.params)
    for rejection in result.rejected:
        print(rejection.entry_id, rejection.reason, rejection.detail)
```

With registry version 2026.12.17, only Claude Sonnet 5.5 on Amazon Bedrock in London qualifies:

```text
bedrock anthropic.claude-sonnet-5-5 {'region': 'eu-west-2', 'model_id': 'anthropic.claude-sonnet-5-5'}
anthropic-claude-sonnet-5-5-global outside_policy docs say inference may run in any geography
anthropic-claude-sonnet-5-5-us outside_policy docs say inference may run outside GB: US
openai-gpt-6-luna-eu outside_policy docs describe a multi-country area: Europe (EEA + Switzerland)
openai-gpt-6-luna-gb unknown docs don't say where inference runs
openai-gpt-6-luna-us outside_policy docs say inference may run outside GB: US
openai-gpt-6-luna-au outside_policy docs say inference may run outside GB: AU
```

Your app passes `result.params` to the provider's SDK. llm-residency never calls the model itself. `result.inference` holds the docs quote, source URLs and last-checked date that justified the choice, which is worth logging.

## Check in CI

`llm-residency check` exits 1 when a deployment no longer qualifies, so the CI job fails:

```console
$ llm-residency check --policy policy.yaml --entry anthropic-claude-sonnet-5-5-global
not allowed: anthropic-claude-sonnet-5-5-global doesn't keep inference in GB (registry 2026.12.17)
  outside_policy  docs say inference may run in any geography
```

Choose how to pin:

- `--entry <id>`: your app is configured with one deployment's settings. This passes only if that exact deployment still qualifies.
- `--model <name>`, repeatable in your `prefer` order: your app calls `select()` at runtime. This passes if `select()` would find a deployment.

Exit codes: `0` allowed, `1` not allowed, `2` the check couldn't run. To set it up, copy the [example workflow](https://github.com/ozanbuilds/llm-residency/blob/main/examples/github-actions/llm-residency.yml) and [example policy](https://github.com/ozanbuilds/llm-residency/blob/main/examples/policy.yaml) into your repo.

## How it decides

- **A country is not a region.** Policies use ISO country codes (`GB`, not `UK`). A GB policy never matches an EU-wide or global deployment, even one whose list of locations includes London.
- **Fail closed.** If nothing qualifies, `select()` raises `NoAllowedModel` with a reason for every option (`outside_policy`, `unknown` or `stale`). It never falls back to a wider deployment.
- **Evidence, not proof.** Every [registry entry](https://github.com/ozanbuilds/llm-residency/blob/main/src/llm_residency/data/registry.yaml) quotes the provider's docs and records the source URL and the date it was last checked. A weekly job flags docs pages that change, so a person can re-check them.
- **Evidence expires.** An entry not re-checked for 90 days is rejected as `stale` (change the limit with `Policy(max_age_days=...)`). Fresh data ships in new releases, so upgrade at least every couple of months. `llm-residency check` tells you when an entry is about to go stale.

## What v0.1 covers

- **Providers:** the Anthropic API, the OpenAI API and Amazon Bedrock.
- **One rule:** where inference runs. Storage location, logs, retention and subprocessors aren't covered yet.

## What it doesn't do

- **It never calls an LLM API.** Your app makes the call; llm-residency only says which call is allowed.
- **It isn't a proxy or gateway.** Tools such as LiteLLM, OpenRouter and Bifrost already do routing.
- **It doesn't guarantee legal compliance.** It checks published documentation, which can be incomplete or wrong.

## Contributing

Corrections and new entries are welcome. Every fact must come from an official provider docs page, with its URL and the date you read it. See [CONTRIBUTING.md](https://github.com/ozanbuilds/llm-residency/blob/main/CONTRIBUTING.md).

## License

[MIT](https://github.com/ozanbuilds/llm-residency/blob/main/LICENSE)
