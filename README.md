# llm-residency

**Know where your LLM inference happens.**

Some apps must keep data in one country: a UK app's data may have to stay in the UK. You pick an LLM deployment that meets that rule, but providers change things. A model moves to a multi-region profile, a default switches to "global", an endpoint moves. Your app keeps working, and inference quietly happens somewhere else.

llm-residency checks LLM deployments against a residency policy: where inference runs, and where data is kept at rest. It uses what providers publish in their documentation, and tells your app exactly which deployment to call, or fails loudly, in code and in CI.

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

With registry version 2026.12.18.5, only Claude Sonnet 5.5 on Amazon Bedrock in London qualifies:

```text
bedrock anthropic.claude-sonnet-5-5 {'region': 'eu-west-2', 'model_id': 'anthropic.claude-sonnet-5-5'}
anthropic-claude-sonnet-5-5-global outside_policy docs say inference may run in any geography
anthropic-claude-sonnet-5-5-us outside_policy docs say inference may run outside GB: US
openai-gpt-6-luna-eu outside_policy docs describe a multi-country area: Europe (EEA + Switzerland)
openai-gpt-6-luna-gb unknown docs don't say where inference runs
openai-gpt-6-luna-us outside_policy docs say inference may run outside GB: US
openai-gpt-6-luna-au outside_policy docs say inference may run outside GB: AU
azure-gpt-6-luna-2026-09-22-globalstandard-uksouth outside_policy docs say inference may run in any geography
azure-gpt-6-luna-2026-09-22-datazonestandard-swedencentral outside_policy docs describe a multi-country area: EU Data Zone (Azure EU Data Boundary)
```

Your app passes `result.params` to the provider's SDK. llm-residency never calls the model itself. `result.inference` holds the docs quote, source URLs and last-checked date that justified the choice, which is worth logging.

## Check in CI

`llm-residency check` exits 1 when a deployment no longer qualifies, so the CI job fails:

```console
$ llm-residency check --policy policy.yaml --entry anthropic-claude-sonnet-5-5-global
not allowed: anthropic-claude-sonnet-5-5-global doesn't keep inference in GB (registry 2026.12.18.5)
  outside_policy  docs say inference may run in any geography
```

Choose how to pin:

- `--entry <id>`: your app is configured with one deployment's settings. This passes only if that exact deployment still qualifies.
- `--model <name>`, repeatable in your `prefer` order: your app calls `select()` at runtime. This passes if `select()` would find a deployment.

Exit codes: `0` allowed, `1` not allowed, `2` the check couldn't run.

The policy file takes the same fields as `Policy`: `inference_in`, `storage_in`, `account_settings` and `max_age_days`. To set it up, copy the [example workflow](https://github.com/ozanbuilds/llm-residency/blob/main/examples/github-actions/llm-residency.yml) and [example policy](https://github.com/ozanbuilds/llm-residency/blob/main/examples/policy.yaml) into your repo.

## After the call: check where it ran

*Added in 0.2.0.*

Some providers report where a request ran. `check_reported()` judges that report against your policy, using the meaning the provider's docs give each value. It detects rather than prevents, because by then inference has already happened. Use it for logs, alerts and audits.

```python
from llm_residency import Policy, check_reported

# Anthropic: the response says where inference ran.
# response = client.messages.create(..., inference_geo="us")
reported = "us"  # response.usage.inference_geo
check = check_reported(Policy(inference_in="US"), "anthropic", reported)
print(check.allowed, check.detail)

# Bedrock: CloudTrail records a Region that served each request.
reported = "eu-central-1"  # the inferenceRegion in the CloudTrail event
check = check_reported(Policy(inference_in="GB"), "bedrock", reported)
print(check.allowed, check.reason, check.detail)
```

```text
True anthropic reported 'us': inference ran in US
False outside_policy bedrock reported 'eu-central-1' (Europe (Frankfurt)): inference ran outside GB: DE
```

- **Anthropic** reports `usage.inference_geo` in each response: `us` or `global`.
- **Amazon Bedrock** records `inferenceRegion` in CloudTrail events (see [AWS's CloudTrail page](https://docs.aws.amazon.com/bedrock/latest/userguide/logging-using-cloudtrail.html) for where it appears). AWS says it names one Region that served the request, not necessarily every Region involved, so `check.complete` is `False`. A Region outside your policy is a violation. A Region inside it means none was reported, not proof that the whole request stayed in.
- **OpenAI** and **Azure** don't document a reported location, so there's nothing to check.

A missing or undocumented value is never treated as allowed: it comes back as `unknown`.

## Storage: where data at rest is kept

*Added in 0.3.0.*

Inference is where the model computes on your prompt. Storage is where your data is kept at rest: stored conversation state, files, batches, logs that hold prompts, and temporary storage during processing. Providers treat the two separately, so a deployment can pass one rule and fail the other. Add `storage_in` to a policy, on its own or next to `inference_in`:

```python
from llm_residency import NoAllowedModel, Policy, select

policy = Policy(inference_in="GB", storage_in="GB")
try:
    select(policy, prefer=["claude-sonnet-5-5"])
except NoAllowedModel as error:
    for rejection in error.rejected:
        if rejection.provider == "bedrock":
            print(rejection.rule, rejection.reason, rejection.detail)

# Declare the account setting you have in place, and the claim that depends on it counts:
policy = Policy(
    inference_in="GB", storage_in="GB", account_settings=["bedrock-data-retention-none"]
)
result = select(policy, prefer=["claude-sonnet-5-5"])
print(result.entry_id, result.storage.scope)
```

```text
storage unknown docs don't say where all data at rest is kept; passes if you declare account setting bedrock-data-retention-none
bedrock-claude-sonnet-5-5-eu-west-2 none
```

Where data is kept at rest often depends on how *your account* is set up, which the library can't see. So you declare settings you have in place in `account_settings`, and storage claims that depend on them count only then. A claim of `none` means the docs say nothing is kept at rest, which satisfies any storage rule. What the docs say today (registry 2026.12.18.5):

| Provider | Data at rest |
|---|---|
| Anthropic | In the US: "workspace geo" controls where data is stored at rest, and `us` is its only value. |
| OpenAI | Unknown: persistent content stays in the project's region, but the docs don't say where abuse-monitoring logs (which can hold prompts and responses for 30 days) are kept, and regions without regional processing may store content temporarily elsewhere. |
| Amazon Bedrock (London) | Unknown by default. Nothing is kept at rest when your data retention mode is `none` in that Region for the `bedrock-runtime` endpoint (`bedrock-mantle` has a separate setting): declare `bedrock-data-retention-none`. |
| Azure | Europe-wide, per one page. Microsoft's data privacy page says data at rest stays in the resource's geography (the United Kingdom for London), but its region availability page names "the designated Azure geography (Americas, Europe, Asia Pacific, and Middle East and Africa)". When official pages disagree, the registry records the wider claim. |

## Azure: settings for the deployment, not the call

*Added in 0.4.0.*

On Azure, where inference runs is fixed when you create a deployment: the resource's region plus the deployment type. Your app then calls its own resource and deployment name, which the library can't know. So for Azure, `result.params` are the settings to create the deployment with:

```python
from llm_residency import Policy, select

result = select(Policy(inference_in="GB"), prefer=["gpt-4o"])
print(result.entry_id, result.params)
```

```text
azure-gpt-4o-2024-11-20-standard-uksouth {'location': 'uksouth', 'sku': 'Standard', 'model': 'gpt-4o', 'model_version': '2024-11-20'}
```

What Microsoft's docs say today (registry 2026.12.18.5):

- **Global** deployment types "May be processed in any Azure region". This is the type new models launch with.
- **Data Zone** types stay in a zone (US, EU or APAC), but the EU zone "can include" Norway and Switzerland, and "Microsoft can add regions to either data zone without prior notice". There's no UK zone.
- **Standard** (regional) deployments stay "within the customer-specified Azure geography". For London that's the United Kingdom. Azure's "Europe" geography is West Europe (Netherlands) plus North Europe (Ireland), so a regional deployment there can run in either country.
- **In London, regional options are running out.** The only pay-per-token text model new customers can deploy regionally there is `gpt-4o` (2024-11-20), which Microsoft lists as Legacy, retiring on 14 April 2027.

## How it decides

- **A country is not a region.** Policies use ISO country codes (`GB`, not `UK`). A GB policy never matches an EU-wide or global deployment, even one whose list of locations includes London.
- **Each rule stands alone.** Inference and storage are checked separately, and every rejection names the rule it failed.
- **Fail closed.** If nothing qualifies, `select()` raises `NoAllowedModel` with a reason for every option (`outside_policy`, `unknown` or `stale`). It never falls back to a wider deployment.
- **Evidence, not proof.** Every [registry entry](https://github.com/ozanbuilds/llm-residency/blob/main/src/llm_residency/data/registry.yaml) quotes the provider's docs and records the source URL and the date it was last checked. A weekly job flags docs pages that change, so a person can re-check them.
- **Evidence expires.** An entry not re-checked for 90 days is rejected as `stale` (change the limit with `Policy(max_age_days=...)`). Fresh data ships in new releases, so upgrade at least every couple of months. `llm-residency check` tells you when an entry is about to go stale.

## What it covers

- **Providers:** the Anthropic API, the OpenAI API, Amazon Bedrock and (from 0.4.0) Azure: Foundry Models sold by Azure, including Azure OpenAI.
- **Rules:** where inference runs, and (from 0.3.0) where data at rest is kept. How long data is retained, and subprocessors, aren't covered yet.

## What it doesn't do

- **It never calls an LLM API.** Your app makes the call; llm-residency only says which call is allowed.
- **It isn't a proxy or gateway.** Tools such as LiteLLM, OpenRouter and Bifrost already do routing.
- **It doesn't guarantee legal compliance.** It checks published documentation, which can be incomplete or wrong.

## Contributing

Corrections and new entries are welcome. Every fact must come from an official provider docs page, with its URL and the date you read it. See [CONTRIBUTING.md](https://github.com/ozanbuilds/llm-residency/blob/main/CONTRIBUTING.md).

## License

[MIT](https://github.com/ozanbuilds/llm-residency/blob/main/LICENSE)
