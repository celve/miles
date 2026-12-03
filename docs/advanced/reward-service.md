---
title: Reward Service for Pools and VLM Judges
description: Score images and clips through one call, by name, on a small model in a reward pool or on a frozen VLM judge the run serves, with one failure rule for both.
---
A reward function can score an image or a video clip against a text, such as
the request it was generated for, through one call. It names a scorer from
`--reward-service-config`. A scorer is either a small model in a
[reward pool](/advanced/prompt-enhancement#reward-pools), such as HPSv3, or a
frozen VLM judge served as one more model in `--sglang-config`. Both follow the
same failure rule.

## Calling it

The reward function receives the service as its `reward_service` keyword
argument, in training and in eval, beside any `<name>_pool` ones:

```python
from miles.rollout.rm_hub.reward_service import ClipMedia, ImageMedia


async def reward(args, samples, *, reward_service, **kwargs):
    images = [ImageMedia(data=png) for png in pngs]
    image_rewards = await reward_service.score("hpsv3", images, prompts)
    clip_rewards = await reward_service.score("judge", [ClipMedia(path=p) for p in clips], prompts)
```

`score(name, media, texts)` returns one `float | None` per item, in order. An
`ImageMedia` holds encoded bytes, such as a PNG. A `ClipMedia` holds a path in
a directory every judge engine's node mounts. A name the config doesn't list
raises `KeyError`, and a medium the scorer doesn't take raises `ValueError`
before any call.

## Config

`--reward-service-config` is a YAML list of scorers:

```yaml
- name: hpsv3
  pool: hpsv3                 # a pool in --reward-pool-config
  zero_on_failure: false
  timeout_secs: 120
  max_retries: 2
- name: judge
  model: judge                # a detached text model in --sglang-config
  image_rubric_path: my_recipe.rubrics.IMAGE_RUBRIC
  clip_rubric_path: my_recipe.rubrics.CLIP_RUBRIC
  zero_on_failure: false
  timeout_secs: 300
  max_concurrency: 32
```

- `name` is what a reward function passes. Names are unique across the list.
- A pool scorer takes images, sent as bytes to the pool's `score_batch`.
- A judge scorer names a later model with `update_weights: false` and
  `detached: true`. It takes the media it has a rubric for: a `JudgeRubric` at
  `image_rubric_path` or `clip_rubric_path`, which sets the instructions, the
  numbers the answer must hold and their weights. The reward is their weighted
  sum. `max_concurrency` caps the requests in flight from one rollout's service.
  An eval on its own engines (`--eval-num-gpus`) builds another service, so an
  eval that overlaps training can add as many again.
- `zero_on_failure` and `timeout_secs` have no default. `max_retries` is 3 and
  `retry_initial_delay_secs` 1.0 unless set.

Startup refuses a repeated name, an entry naming both or neither of `pool` and
`model`, a pool or model the run doesn't have, a judge model that isn't a
detached frozen text model, a missing or wrong rubric, and a run whose rollout
functions don't pass the service on: the v1 rollout, or plain rollout
functions.

## Failure rule

Each attempt has `timeout_secs`. A pool scores the whole list in one attempt,
and a judge each item in its own. An attempt fails when it times out, when it
gets a server error (a judge's 5xx or lost connection, or a pool worker's error
after the pool's own restarts), or when its result is malformed (an answer the
rubric rejects or one cut off, or a pool reply that isn't a list or tuple of
one number or None per item, with a bool refused, or that holds a non-finite
number). A failed attempt
is retried up to `max_retries` times. An item every attempt failed on gets 0.0
with `zero_on_failure`, else None, which drops the sample's group. So does an
item the scorer itself can't score, such as an image HPSv3 can't decode,
without a retry.

A judge's 400, such as for media the engine can't read, raises
`NonRetryableError` and stops the rollout. So does any other error calling the
judge that isn't the judge's own, such as a clip path that isn't absolute.

## Limits

- Pools take images only, so there's no small video scorer yet.
- `score` returns rewards only, not a judge's per-field scores or its answer.
- A pool batch that timed out keeps running on its worker while the retry runs.
