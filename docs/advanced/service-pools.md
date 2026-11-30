---
title: Service Pools
description: Host scorers and tools on the run's non-trainer GPUs, and call them from reward functions in process or from agent functions over HTTP by name.
---
A service pool is a set of Ray workers that each load one Python object, a
scorer or a tool, on GPUs of the run's placement group after the rollout and
eval GPUs, or on the CPU. Frozen SGLang models, such as a
[diffusion engine](/advanced/prompt-enhancement), keep their own servers and
routers; a pool is for everything else. Pools are declared with
`--reward-pool-config`, as in
[prompt enhancement](/advanced/prompt-enhancement#reward-pools), and this page
covers what a pool serves besides scores, how agent functions reach it, and its
limits.

## What a pool's object serves

A worker builds `scorer_path` as `Object(device=..., **scorer_kwargs)`. The
object implements one or both of:

- `score_batch(outputs, prompts) -> list[float | None]`, which a reward
  function reaches in process as `await <name>_pool.score(outputs, prompts)`.
- `call_batch(payloads) -> list`, a typed call: each payload is a JSON object
  and each answer is JSON. A reward function reaches it as
  `await <name>_pool.call(payload)`, and anything else over HTTP.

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

## Calling a pool over HTTP

When a run has pools, the rollout executor serves them over HTTP, on its own
event loop and through the same clients reward functions use:

| Route | Body | Answer |
|---|---|---|
| `GET /pools` | | `{"pools": {name: url}, "external_pools": {name: url}}` |
| `POST /pools/<name>/call` | a payload, a JSON object | `{"result": ...}` |

An unknown pool answers 404; a pool whose object has no `call_batch` answers
501 and is not retried; a worker still unreachable after the pool's restarts
answers 503; any other error from the object answers 500 with its text. When
the rollout executor shuts down, calls still running get 10 seconds, then are
cancelled, with the effect on their batches described above, and answer 500.

A pool's URL is found by name, as a frozen model's router is with
`model_router_url`:

```python
from miles.rollout.generate_utils.service_pools import service_pool_url

url = service_pool_url("depth")  # in an agent function, also in a child process
url = service_pool_url("depth", args=args)  # where the run's args are at hand
response = await client.post(f"{url}/call", json={"image_path": path})
```

With `args`, it reads `args.service_pool_urls`; without, it reads
`MILES_SERVICE_POOLS`, a JSON object of name to URL that the rollout executor
sets in its environment before it builds the rollout functions, so every agent
process it starts inherits it. An unknown name raises `NonRetryableError`.

A process on another host gets that mapping from whoever starts it, for
example from the agent function that hands it work, or reads it from
`GET /pools` at the front's address.

The front binds `--service-pool-ip` on `--service-pool-port`, as the session
servers' `--session-server-ip` and `--session-server-port` do for agents
outside the cluster and for network rules. By default it binds the executor's
node address on a port the OS picks. The URLs in `pools`, `args` and
`MILES_SERVICE_POOLS` are always at an address the front listens on: the bound
one (for a hostname, the IPv4 address it resolved to: a hostname binds IPv4
only, so IPv6 needs an address), or the node address for a wildcard. `::` also listens on IPv4 where the system allows it; a wildcard that
cannot answer on the node address, such as `0.0.0.0` on an IPv6 node, is
refused at start. A loopback bind such as `127.0.0.1` answers only on its own
host.

When the node sets `MILES_NODE_EXTERNAL_IP`, `GET /pools` also lists
`external_pools`, the same pools at that address, for callers off the cluster.
Miles does not check that address: the deployment must route it to the bound
address and port, for example by binding a wildcard when it is another
interface of the node. A loopback bind is not reachable from another host
without such forwarding.

## Limits

- **No authentication.** Anyone who can reach the front's port can call every
  pool. Binding `0.0.0.0` lets more machines reach it.
- **No cap on concurrent HTTP calls** beyond each pool's batching; a flood of
  calls queues on the workers and slows the reward calls that share them.
- A call can run more than once, as above.
- A child process cannot yet find a frozen SGLang model's router by name:
  `model_router_url` needs the run's `args`, which an agent function does not
  get, so the code that starts the agent hands it the router's URL.
- Tools that run as their own server process, such as VACE, and pools under
  `--colocate` are not supported.
