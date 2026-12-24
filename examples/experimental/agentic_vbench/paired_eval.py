"""Record fixed evaluation slots separately from aborted Harbor attempts."""

import json
from dataclasses import replace
from pathlib import Path

from agent_function import _INFRA_EXCEPTIONS

_RETRYABLE = _INFRA_EXCEPTIONS | {
    "AgentSetupFailed",
    "CollectFailed",
    "ModelCallFailed",
    "SandboxUnavailable",
    "ServerUnreachable",
    "TrialCreateFailed",
    "VerifierMissing",
}


async def generate(input):
    # Load the GPU-dependent generator only on rollout workers.
    from miles.rollout.generate_hub.agentic_tool_call import generate as generate_episode
    from miles.utils.types import Sample

    return await run_slot(input, generate_episode, Sample.Status.ABORTED)


async def run_slot(request, generate_episode, aborted_status):
    task = request.sample.metadata["instance_id"]
    seed = request.sampling_params["sampling_seed"]
    directory = Path(request.args.dump_details) / "slots"
    directory.mkdir(parents=True, exist_ok=True)
    for attempt in range(3):
        result = await generate_episode(request)
        # A rewritten history splits an episode into samples that share its verdict; the longest holds its end.
        sample = max(result.samples, key=lambda part: len(part.tokens))
        metadata = sample.metadata
        aborted = sample.status == aborted_status
        status = metadata["exit_status"]
        row = {
            "task": task,
            "seed": seed,
            "attempt": attempt,
            "exit_status": status,
            "aborted": aborted,
            "reward": None if aborted else metadata["reward"],
            "trial_dir": metadata.get("trial_dir"),
            "session_id": metadata.get("session_id"),
            "samples": len(result.samples),
        }
        with (directory / f"{task}-{seed}-{attempt}.json").open("x") as out:
            json.dump(row, out, allow_nan=False)
        if not aborted:
            return replace(result, samples=[sample])
        if status not in _RETRYABLE:
            raise RuntimeError(f"Non-infrastructure abort for {task} seed {seed}: {status}")
    raise RuntimeError(f"Retries exhausted for {task} seed {seed}: {status}")


def _add_arguments(parser):
    from miles.rollout.generate_hub.agentic_tool_call import generate as generate_episode

    generate_episode.add_arguments(parser)


generate.add_arguments = _add_arguments
generate.reads_sample_agent_fields = True
