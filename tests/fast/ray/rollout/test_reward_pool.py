from __future__ import annotations

import asyncio

import pytest
from tests.fast.fixtures.capability_fixtures import FakeBackendCapability

from miles.ray.rollout.reward_pool import RewardPoolClient
from miles.utils.args.configs.reward_pool import RewardPoolConfig
from miles.utils.workers.naming import parse_worker_name
from miles.utils.workers.worker_handle import WorkerUnreachableError


def _config(*, num_workers: int = 2, batch_size: int = 2, max_wait_ms: float = 0.0) -> RewardPoolConfig:
    return RewardPoolConfig(
        name="pickscore",
        scorer_path="unused.Scorer",
        num_workers=num_workers,
        uses_gpu=True,
        batch_size=batch_size,
        max_wait_ms=max_wait_ms,
        num_gpus_per_node=8,
    )


class _Handle:
    def __init__(self, cluster: _Cluster, cell_index: int, generation: int) -> None:
        self.cluster, self.cell_index, self.generation = cluster, cell_index, generation

    async def score_batch(self, outputs, prompts):
        await asyncio.sleep(0)
        if self.generation != self.cluster.generation[self.cell_index]:
            raise WorkerUnreachableError("stale actor")
        if self.cell_index in self.cluster.dead:
            raise WorkerUnreachableError("actor died")
        self.cluster.calls.append((self.cell_index, list(prompts)))
        await self.cluster.gate.wait()
        if prompts == ["short", "short"]:
            return [1.0]
        if "malformed" in prompts:
            return ["not a number" if prompt == "malformed" else len(prompt) for prompt in prompts]
        return [None if prompt == "unscorable" else len(prompt) for prompt in prompts]

    async def call_batch(self, payloads):
        await asyncio.sleep(0)
        if self.generation != self.cluster.generation[self.cell_index]:
            raise WorkerUnreachableError("stale actor")
        if self.cell_index in self.cluster.dead:
            raise WorkerUnreachableError("actor died")
        self.cluster.calls.append((self.cell_index, list(payloads)))
        if any(payload.get("bad") for payload in payloads):
            raise ValueError("the tool cannot read this payload")
        if any(payload.get("short") for payload in payloads):
            return []
        return [{"length": len(payload["text"])} for payload in payloads]

    async def wait_ready(self, *, timeout):
        pass


class _Cluster:
    """Stands in for the worker manager: handles per cell generation, suspend/resume bump the generation."""

    def __init__(self, num_workers: int) -> None:
        self.generation = [0] * num_workers
        self.dead: set[int] = set()
        self.torn_down: set[int] = set()
        self.calls: list[tuple[int, list[str]]] = []
        self.operations: list[tuple[str, str]] = []
        # Score batches wait on it once recorded, so a test can act while one is with a worker.
        self.gate = asyncio.Event()
        self.gate.set()

    def get_worker_infos(self, *, cell_ids: list[str]) -> list[list[str]]:
        """A cell the manager's liveness scan tore down lists no worker, as RayWorkerManager.get_worker_infos does."""
        return [
            [] if int(cell_id.rsplit("-", 1)[1]) in self.torn_down else [f"{cell_id}-00000"] for cell_id in cell_ids
        ]

    def get_handles_of_worker_infos(self, infos: list[str]) -> dict[str, _Handle]:
        handles = {}
        for name in infos:
            _, cell_index, _ = parse_worker_name(name)
            handles[name] = _Handle(self, cell_index, self.generation[cell_index])
        return handles

    async def suspend(self, *, cell_id: str) -> None:
        self.operations.append(("suspend", cell_id))

    async def resume(self, *, cell_id: str) -> None:
        self.operations.append(("resume", cell_id))
        cell_index = int(cell_id.rsplit("-", 1)[1])
        self.generation[cell_index] += 1
        self.dead.discard(cell_index)
        self.torn_down.discard(cell_index)


def _client(cluster: _Cluster, config: RewardPoolConfig, **kwargs) -> RewardPoolClient:
    capability = FakeBackendCapability(static_provider=cluster, cell_operations=cluster)
    return RewardPoolClient(config=config, capability=capability, **kwargs)


async def test_batches_go_round_robin_across_calls_and_scores_keep_input_order():
    """Same dealing as the actor pool it replaces: chunks of batch_size, one counter that runs across calls."""
    cluster = _Cluster(num_workers=2)
    client = _client(cluster, _config())

    first = await client.score([None] * 3, ["a", "bb", "ccc"])
    second = await client.score([None] * 2, ["dddd", "e"])

    assert first == [1.0, 2.0, 3.0] and second == [4.0, 1.0]
    assert sorted(cluster.calls) == [(0, ["a", "bb"]), (0, ["dddd", "e"]), (1, ["ccc"])]


async def test_a_scorer_none_stays_none_so_the_missing_reward_filter_can_drop_it():
    client = _client(_Cluster(num_workers=1), _config(num_workers=1))

    assert await client.score([None] * 3, ["a", "unscorable", "ccc"]) == [1.0, None, 3.0]


async def test_a_worker_that_died_is_restarted_and_scores_the_same_batch():
    cluster = _Cluster(num_workers=2)
    client = _client(cluster, _config())
    await client.score([None] * 2, ["a", "bb"])
    cluster.dead.add(1)

    scores = await client.score([None] * 2, ["xyz", "q"])

    assert scores == [3.0, 1.0]
    assert cluster.operations == [("suspend", "reward-pickscore-00001"), ("resume", "reward-pickscore-00001")]
    assert cluster.calls[-1] == (1, ["xyz", "q"])


async def test_two_batches_that_find_the_same_worker_dead_restart_it_once():
    cluster = _Cluster(num_workers=1)
    client = _client(cluster, _config(num_workers=1, batch_size=1))
    await client.score([None], ["a"])
    cluster.dead.add(0)

    scores = await client.score([None] * 2, ["bb", "ccc"])

    assert scores == [2.0, 3.0]
    assert [op for op, _ in cluster.operations] == ["suspend", "resume"]


async def test_a_worker_that_keeps_dying_fails_the_call_after_the_restart_budget():
    cluster = _Cluster(num_workers=1)
    client = _client(cluster, _config(num_workers=1), max_restarts_per_call=2)

    async def always_dead(*, cell_id):
        cluster.operations.append(("resume", cell_id))

    cluster.resume = always_dead
    cluster.dead.add(0)

    with pytest.raises(WorkerUnreachableError):
        await client.score([None], ["a"])
    assert [op for op, _ in cluster.operations].count("resume") == 2


async def test_concurrent_single_image_calls_share_a_batch_once_it_fills():
    cluster = _Cluster(num_workers=1)
    client = _client(cluster, _config(num_workers=1, batch_size=3, max_wait_ms=60_000))

    scores = await asyncio.gather(*(client.score([None], [prompt]) for prompt in ["a", "bb", "ccc"]))

    assert scores == [[1.0], [2.0], [3.0]]
    assert cluster.calls == [(0, ["a", "bb", "ccc"])]


async def test_a_partial_batch_is_sent_after_max_wait_ms():
    cluster = _Cluster(num_workers=1)
    client = _client(cluster, _config(num_workers=1, batch_size=8, max_wait_ms=20))

    scores = await asyncio.wait_for(asyncio.gather(client.score([None], ["a"]), client.score([None], ["bb"])), 5)

    assert scores == [[1.0], [2.0]]
    assert cluster.calls == [(0, ["a", "bb"])]


async def test_without_max_wait_ms_each_call_is_sent_on_its_own():
    cluster = _Cluster(num_workers=1)
    client = _client(cluster, _config(num_workers=1, batch_size=8))

    await asyncio.gather(client.score([None], ["a"]), client.score([None], ["bb"]))

    assert sorted(cluster.calls) == [(0, ["a"]), (0, ["bb"])]


async def test_coalesced_scores_go_back_to_their_own_calls_in_order_across_batches():
    """A call larger than a batch fills one and starts the next; batches go round robin."""
    cluster = _Cluster(num_workers=2)
    client = _client(cluster, _config(batch_size=2, max_wait_ms=20))

    first, second = await asyncio.gather(
        client.score([None] * 3, ["a", "bb", "ccc"]), client.score([None] * 2, ["dddd", "unscorable"])
    )

    assert first == [1.0, 2.0, 3.0] and second == [4.0, None]
    assert cluster.calls == [(0, ["a", "bb"]), (1, ["ccc", "dddd"]), (0, ["unscorable"])]


async def test_a_coalesced_batch_whose_worker_keeps_dying_fails_every_call_in_it():
    cluster = _Cluster(num_workers=1)
    client = _client(cluster, _config(num_workers=1, max_wait_ms=20), max_restarts_per_call=1)

    async def always_dead(*, cell_id):
        cluster.operations.append(("resume", cell_id))

    cluster.resume = always_dead
    cluster.dead.add(0)

    results = await asyncio.gather(client.score([None], ["a"]), client.score([None], ["b"]), return_exceptions=True)

    assert all(isinstance(result, WorkerUnreachableError) for result in results)


async def test_a_coalesced_batch_whose_worker_died_is_restarted_and_resent():
    cluster = _Cluster(num_workers=1)
    client = _client(cluster, _config(num_workers=1, max_wait_ms=20))
    await client.score([None], ["warm"])
    cluster.dead.add(0)

    scores = await asyncio.gather(client.score([None], ["a"]), client.score([None], ["bb"]))

    assert scores == [[1.0], [2.0]]
    assert cluster.calls[-1] == (0, ["a", "bb"])
    assert [op for op, _ in cluster.operations] == ["suspend", "resume"]


async def test_a_scorer_that_returns_the_wrong_number_of_scores_fails_the_call():
    client = _client(_Cluster(num_workers=1), _config(num_workers=1))

    with pytest.raises(ValueError, match="returned 1 scores for 2 outputs"):
        await client.score([None] * 2, ["short", "short"])


async def test_a_score_that_is_not_a_number_fails_every_call_sharing_its_batch():
    cluster = _Cluster(num_workers=1)
    client = _client(cluster, _config(num_workers=1, batch_size=2, max_wait_ms=60_000))

    results = await asyncio.gather(
        client.score([None], ["malformed"]), client.score([None], ["bb"]), return_exceptions=True
    )

    assert all(isinstance(result, ValueError) for result in results)
    assert cluster.calls == [(0, ["malformed", "bb"])]


async def test_a_caller_cancelled_while_its_batch_waits_is_left_out_of_it():
    cluster = _Cluster(num_workers=1)
    client = _client(cluster, _config(num_workers=1, batch_size=8, max_wait_ms=20))
    first = asyncio.create_task(client.score([None] * 2, ["a", "bb"]))
    cancelled = asyncio.create_task(client.score([None], ["zzz"]))
    await asyncio.sleep(0)
    cancelled.cancel()

    third = await asyncio.wait_for(client.score([None], ["cccc"]), 5)

    assert await first == [1.0, 2.0] and third == [4.0]
    assert cluster.calls == [(0, ["a", "bb", "cccc"])]


async def test_a_caller_cancelled_after_its_batch_was_sent_leaves_the_others_answers_alone():
    cluster = _Cluster(num_workers=1)
    cluster.gate.clear()
    client = _client(cluster, _config(num_workers=1, batch_size=2, max_wait_ms=60_000))
    cancelled = asyncio.create_task(client.score([None], ["a"]))
    other = asyncio.create_task(client.score([None], ["bb"]))
    while not cluster.calls:
        await asyncio.sleep(0)
    cancelled.cancel()
    cluster.gate.set()

    assert await asyncio.wait_for(other, 5) == [2.0]
    assert cancelled.cancelled() and cluster.calls == [(0, ["a", "bb"])]


async def test_a_batch_whose_only_caller_was_cancelled_is_not_sent():
    cluster = _Cluster(num_workers=1)
    client = _client(cluster, _config(num_workers=1, batch_size=8, max_wait_ms=20))
    cancelled = asyncio.create_task(client.call({"text": "a"}))
    await asyncio.sleep(0)
    cancelled.cancel()

    await asyncio.sleep(0.1)

    assert cluster.calls == []


async def test_typed_calls_share_a_batch_apart_from_concurrent_scores_and_keep_their_own_answers():
    cluster = _Cluster(num_workers=1)
    client = _client(cluster, _config(num_workers=1, batch_size=2, max_wait_ms=60_000))

    results = await asyncio.gather(
        client.call({"text": "a"}),
        client.score([None], ["xyz"]),
        client.call({"text": "bb"}),
        client.score([None], ["q"]),
    )

    assert results == [{"length": 1}, [3.0], {"length": 2}, [1.0]]
    assert sorted(cluster.calls, key=str) == sorted([(0, [{"text": "a"}, {"text": "bb"}]), (0, ["xyz", "q"])], key=str)


async def test_a_typed_call_whose_worker_died_is_restarted_and_sent_again():
    cluster = _Cluster(num_workers=1)
    client = _client(cluster, _config(num_workers=1, max_wait_ms=20))
    await client.call({"text": "warm"})
    cluster.dead.add(0)

    results = await asyncio.gather(client.call({"text": "a"}), client.score([None], ["bb"]))

    assert results == [{"length": 1}, [2.0]]
    assert [op for op, _ in cluster.operations] == ["suspend", "resume"]


async def test_a_batch_that_raises_fails_every_typed_call_in_it_but_no_other_batch():
    """The object answers a batch as a whole, so one bad payload fails the calls batched with it."""
    cluster = _Cluster(num_workers=1)
    client = _client(cluster, _config(num_workers=1, batch_size=2, max_wait_ms=60_000))

    results = await asyncio.gather(
        client.call({"text": "a", "bad": True}),
        client.call({"text": "bb"}),
        client.call({"text": "ccc"}),
        client.call({"text": "dddd"}),
        return_exceptions=True,
    )

    assert [type(result) for result in results[:2]] == [ValueError, ValueError]
    assert results[2:] == [{"length": 3}, {"length": 4}]


async def test_an_object_that_answers_the_wrong_number_of_typed_calls_fails_them():
    client = _client(_Cluster(num_workers=1), _config(num_workers=1))

    with pytest.raises(ValueError, match="returned 0 results for 1 payloads"):
        await client.call({"text": "a", "short": True})


async def test_a_typed_call_takes_a_json_object():
    client = _client(_Cluster(num_workers=1), _config(num_workers=1))

    with pytest.raises(TypeError, match="takes a JSON object, not list"):
        await client.call(["a"])
