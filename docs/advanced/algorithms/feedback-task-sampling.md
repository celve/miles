---
title: "Feedback-driven task sampling"
description: "Choose the next rollout's tasks by how the policy did on them before."
---

A GRPO group only carries signal when its attempts score differently. With four
pass/fail attempts that happens 34% of the time at a 10% pass rate and 87.5% at
50%, and never at 0% or 100%. On a catalog that mixes trivial and impossible
tasks, a uniform pass over the dataset spends much of its rollout budget on
groups whose centred rewards are all zero.

`FeedbackDataSource` keeps an estimate `p̂` of each task's pass rate and draws
tasks by the Gaussian weight

```text
w(p̂) = max(min_weight, exp(-(p̂ - 0.5)^2 / (2 sigma^2)))
```

so tasks near a 50% pass rate get the most attempts. Select it with

```bash
--data-source-path miles.rollout.feedback_sampling.data_source.FeedbackDataSource
```

It needs `--prompt-data` and the class-based rollout loop
(`InferenceRolloutFn` or a subclass, the default); it refuses fully async and
legacy rollout functions, whose loops do not report outcomes back.

## Outcomes

The rollout loop calls `record_group` on the data source for every completed
group, including groups a `--dynamic-sampling-filter-path` drops, so a task
whose attempts all fail still moves its estimate. An attempt succeeds when its
reward is above `--feedback-success-threshold` (default 0); aborted or unscored
attempts are left out. After a visit with successful fraction `s`,

```text
p̂ ← (1 - alpha) p̂ + alpha s        alpha = --feedback-pass-rate-ema
```

A task is its row number in `--prompt-data`, or the value of the metadata key
named by `--feedback-task-id-key`, which keeps estimates attached to their task
when the dataset is reordered or extended. Estimates and the sampler's random
state are saved with the data source checkpoint. Resuming a checkpoint written
without them is a data-resume mismatch, which `--rollout-data-reset-on-load`
turns into a fresh start.

The probe (`--feedback-probe-unseen-tasks`) issues each unvisited task once and
probes it again only if its attempts all came back aborted or unscored. It
tracks tasks by id, so a resumed run probes whatever is still unvisited,
including rows added to the dataset since. `--partial-rollout` is refused: the
source keeps no buffer for aborted groups.

## Recipes

ScaleCUA's frontier sampling probes the catalog first, then draws 80% of each
batch by weight from a shortlist of the top `3B` eligible tasks and 20%
uniformly from the remaining eligible ones:

```bash
--feedback-task-selector frontier
--feedback-probe-unseen-tasks          # first visit sets p̂ outright
--feedback-pass-rate-ema 0.2
--feedback-gaussian-sigma 0.25         # 0.15 for ScienceBoard
--feedback-frontier-range 0.0 1.0      # §3.3's example uses 0.1 0.9
```

OS-Helix starts every task at 0.5, so an unseen task has the highest weight,
and draws every task by weight:

```bash
--feedback-task-selector gaussian
--feedback-initial-pass-rate 0.5
--feedback-pass-rate-ema 0.1
--feedback-min-weight 0.1
```

OS-Helix's step-balanced GSPO loss is separate from its sampler and is not part
of this data source.

## Adaptive groups (WildAWM)

`--feedback-adaptive-group` sizes each task's pool of attempts instead of its
selection. It combines with either selector, or with neither when only adaptive
groups are wanted (`--feedback-task-selector gaussian --feedback-min-weight 1`
draws uniformly). With group size `G` (`--n-samples-per-prompt`), chunk `C`
(`--feedback-adaptive-chunk-size`, 8) and cap `3G`
(`--feedback-adaptive-max-multiple`, 3), a visit launches

```text
min(3G, G + C (round(kappa) - 1))
```

attempts, where `kappa` is the task's remembered multiplier (1 at first). After
each finished attempt, the pool is

- **ready** once at least `G` attempts have finished with two different rewards,
  or every finished attempt broke the required format;
- **mastered** when the `G` base attempts (the first `G` launched, whichever
  finish first) all scored at least `--feedback-adaptive-mastery-reward` (1 by
  default, so partial credit is not a solve);
- otherwise extended by `C` attempts once nothing is running, up to the cap,
  and **exhausted** when the cap is reached without either.

Unfinished attempts are cancelled as soon as the pool resolves. An attempt the
sandbox or engine lost is retried in place (`--feedback-adaptive-max-retries`)
and left out of the pool if every retry fails; an error the loop treats as fatal
(`NonRetryableError`) stops the run as it does for a plain group.

A ready pool of `K` attempts keeps `G`: two from each half of the reward-sorted
pool, redrawn until the kept rewards differ. Each keeps the advantage
`(r - mean) / std` over all `K` attempts (population std), which reward
normalization uses as is rather than renormalizing over the `G` kept. An
all-format-failure pool keeps `G` at random with advantage `-1/sqrt(K)`.

A kept attempt that broke the format trains only its failing turn, in either
kind of pool. The generate or reward function decides what a format failure is:
it marks that turn's row with `metadata["format_failure"] = True`, and narrows a
row holding several turns with `metadata["format_failure_token_span"] = [start,
end)` in response tokens. Other rows of that trajectory are removed from the
loss; a flagged row without a span trains whole. Without marks, every pool is
classified by reward alone.

Agents served through the v1 session server, such as the Harbor agent function
with OpenCode, are marked by `--session-mark-format-failures`, which needs
`--sglang-tool-call-parser qwen25`. The session server flags a training
trajectory's sample at its first turn that broke WildAWM's format, with that
turn's span. A format failure is a `<tool_call>` opener the parser recognizes
that does not start a complete block holding calls to declared tools with JSON
object arguments (so the parser dropped it and the agent saw plain text), a bare
`<tool_call>` tag that opens a JSON body without the parser's newline, an empty
reply, or a reply cut at the request's per-turn token cap. A bare tag in prose
is not one, nor is a reply cut because the context ran out, and a turn of a
request that declared no tools is never a tool-call failure. The Harbor reward
function scores a flagged sample -1, WildAWM's format-failure reward, and keeps
the verifier's in `metadata["reward"]`; evaluation samples are not marked. The
agent is not stopped at the failing turn, as WildAWM stops it, so later turns
still run but are left out of the loss, and a malformed reasoning block is not
detected. The v2 session server is refused: it assigns the agent's reward before
the reward function runs, so a flagged trajectory would keep the verifier's.

Mastered and exhausted groups are dropped for the step, and the loop draws
replacements as it does for a dynamic filter. Once
`--feedback-adaptive-max-consecutive-drops` (32) groups issued since the last
ready one were dropped, the source draws nothing until a ready group comes back.
Groups already in flight still settle and can fill the batch; if nothing is left
in flight and the batch is still short, the step fails instead of refilling
forever, as no task left in the catalog has the reward contrast to fill it.

When the step aborts, attempts already running still settle and count toward
their pool, so a pool resolved by an attempt that was scoring at the abort keeps
its outcome. A pool that had not resolved is discarded, unless every attempt up
to the cap was launched and scored, which is a real exhaustion. After each visit, `kappa` becomes
`0.2 kappa + 0.8 ceil(K / G)` for a ready pool, 1 for a mastered task and 3 for
an exhausted one, and is saved with the other estimates.

Adaptive groups need GRPO or GSPO advantages with reward normalization, and
refuse `--custom-reward-post-process-path`, `--length-penalty-coeff`,
`--group-rm`, `--custom-convert-samples-to-train-data-path` and
`--normalize-advantages`, each of which would lose or rewrite the pool's
advantages. A zero-std dynamic filter would drop an all-format-failure
pool, whose kept rewards are equal by construction. Every flag's full description is in
`FeedbackSamplingConfig` (`miles/rollout/feedback_sampling/data_source.py`).
