---
title: Service Pools
description: Host scorers and tools on the run's non-trainer GPUs, with typed calls and workers of several GPUs.
---
A service pool is a set of Ray workers that each load one Python object, a
scorer or a tool, on GPUs of the run's placement group after the rollout and
eval GPUs, or on the CPU. Frozen SGLang models, such as a
[diffusion engine](/advanced/prompt-enhancement), keep their own servers and
routers; a pool is for everything else. Pools are declared with
`--reward-pool-config`, as in
[prompt enhancement](/advanced/prompt-enhancement#reward-pools), and this page
covers what a pool serves besides scores, workers of several GPUs, and its
limits.

## What a pool's object serves

A worker builds `scorer_path` as `Object(device=..., **scorer_kwargs)`. The
object implements one or both of:

- `score_batch(outputs, prompts) -> list[float | None]`, which a reward
  function reaches in process as `await <name>_pool.score(outputs, prompts)`.
- `call_batch(payloads) -> list`, a typed call: each payload is a JSON object
  and each answer is JSON. A reward function reaches it as
  `await <name>_pool.call(payload)`.

Media go in a payload as paths in a directory every node mounts, never as file
contents. `HPSv3Scorer` serves both: `call_batch` takes
`{"image_path", "prompt"}` and answers `{"score"}`.

Calls of each kind are batched separately, up to `batch_size` payloads per
worker call, with concurrent calls sharing a batch when `max_wait_ms` is above
0. A batch succeeds or fails as a whole: if `call_batch` raises, every call in
that batch gets the error, including other agents' calls. An object that
should not fail its neighbours for one bad payload answers that payload with
an error of its own, as `HPSv3Scorer` does, or the pool sets `batch_size: 1`.
A call cancelled while it waits for a batch is left out of it; one cancelled
after its batch was sent may still run on the worker.

A worker that dies is restarted, and its batch is sent again, so **a call can
run more than once**. A tool with side effects must be safe to repeat.

## Workers with more than one GPU

`num_gpus_per_worker` (default 1) gives each worker of a GPU pool that many
consecutive GPUs of the placement group, on one node:

```yaml
- name: depth
  scorer_path: my_tools.depth.DepthTool
  num_workers: 1
  uses_gpu: true
  num_gpus_per_worker: 2
  batch_size: 4
```

The object then gets `devices=[...]`, all its GPUs in order, beside `device=`,
the first. A worker with one GPU gets only `device=`. A worker whose GPUs would
span two nodes is refused when it launches.

## Limits

- A call can run more than once, as above.
- Tools that run as their own server process, such as VACE, and pools under
  `--colocate` are not supported.
