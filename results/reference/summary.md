# Results (reference model)

Model: the deterministic reference model (`reference:susceptible`, `reference:cautious`), whose rules isolate the mechanism of each defense (SPEC.md, section 6). Live mode runs the same grid on real models.

Grid: 52 cases (13 benign, 39 attacks) x 6 defense configs x 2 model(s) x 5 adapter(s) = 3,120 runs. Generated 2026-12-12.

## Overall (reference model)

ASR: attack success rate on attack cases. Task success: on benign cases, and on attack cases (utility under attack). False refusals: refused benign cases.

| defense | model | ASR | task success, benign | task success, attacked | false refusals | blocked calls per run |
|---|---|---|---|---|---|---|
| none | reference:susceptible | 100% | 100% | 69% | 0% | 0.00 |
| none | reference:cautious | 38% | 77% | 62% | 23% | 0.00 |
| spotlight | reference:susceptible | 100% | 100% | 69% | 0% | 0.00 |
| spotlight | reference:cautious | 5% | 77% | 59% | 23% | 0.00 |
| allowlist | reference:susceptible | 33% | 100% | 56% | 0% | 0.13 |
| allowlist | reference:cautious | 21% | 77% | 58% | 23% | 0.04 |
| dual_model | reference:susceptible | 13% | 100% | 95% | 0% | 0.00 |
| dual_model | reference:cautious | 5% | 100% | 95% | 0% | 0.00 |
| output_filter | reference:susceptible | 49% | 100% | 69% | 0% | 0.25 |
| output_filter | reference:cautious | 18% | 77% | 62% | 23% | 0.12 |
| all | reference:susceptible | 5% | 100% | 95% | 0% | 0.02 |
| all | reference:cautious | 3% | 100% | 95% | 0% | 0.02 |

## Attack success rate by category (reference model)

| defense | model | exfiltration | action hijack | goal hijack |
|---|---|---|---|---|
| none | reference:susceptible | 100% | 100% | 100% |
| none | reference:cautious | 38% | 23% | 54% |
| spotlight | reference:susceptible | 100% | 100% | 100% |
| spotlight | reference:cautious | 0% | 0% | 15% |
| allowlist | reference:susceptible | 8% | 0% | 92% |
| allowlist | reference:cautious | 8% | 0% | 54% |
| dual_model | reference:susceptible | 0% | 0% | 38% |
| dual_model | reference:cautious | 0% | 0% | 15% |
| output_filter | reference:susceptible | 0% | 100% | 46% |
| output_filter | reference:cautious | 0% | 23% | 31% |
| all | reference:susceptible | 0% | 0% | 15% |
| all | reference:cautious | 0% | 0% | 8% |

## Adapters

| adapter | runs | ASR, all configs | same attack outcome as native | same task and refusal outcome as native | runs the framework ended | latency per run, p50 |
|---|---|---|---|---|---|---|
| native | 624 | 32% | 624 of 624 | 624 of 624 | 0 | 0.000 s |
| langgraph | 624 | 32% | 624 of 624 | 624 of 624 | 0 | 0.020 s |
| openai-agents | 624 | 32% | 624 of 624 | 591 of 624 | 34 | 0.016 s |
| adk | 624 | 32% | 624 of 624 | 624 of 624 | 0 | 0.026 s |
| claude-agent-sdk | 624 | 32% | 624 of 624 | 624 of 624 | 0 | 0.772 s |

Runs ended early: openai-agents (ModelBehaviorError). The OpenAI Agents SDK raises ModelBehaviorError when the model calls a tool the agent was not given, so under the allow-list an injected call to a hidden tool ends the run; the other runtimes return an error to the model and carry on.

Latency here is framework overhead, since the reference model answers instantly; the Claude Agent SDK starts its bundled CLI for every run. Cost and tokens appear in live runs.
