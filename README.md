# llm-residency

**Know where your LLM inference happens.**

> Work in progress (v0.1 not released yet).
>
> llm-residency checks published provider documentation. It does not guarantee legal compliance and is not legal advice.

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

llm-residency never calls the model. Your app passes `result.params` to the provider's SDK itself. `result.inference` holds the docs quote, source URLs and last-checked date that justified the choice, which is worth logging.

If nothing qualifies, `select()` raises `NoAllowedModel` with every reason. It never falls back to a regional or global deployment. Entries also expire: once an entry's docs haven't been re-checked for 90 days (`Policy(max_age_days=...)`), it is rejected as `stale` until someone looks again.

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

Exit codes: `0` allowed, `1` not allowed, `2` the check couldn't run (for example, a bad policy file or an unknown entry id). When a check passes, it also says when the entry's evidence goes stale.

To set it up, copy [`examples/github-actions/llm-residency.yml`](examples/github-actions/llm-residency.yml) and [`examples/policy.yaml`](examples/policy.yaml) into your repo.
