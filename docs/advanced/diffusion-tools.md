---
title: Image and Video Generation as Tools
description: Give an agent's policy image and video generation as tools whose replies show the media and give its path in the shared media directory.
---
An agent function can give its policy two tools, `generate_image` and
`generate_video`, served by frozen diffusion models in the run. A reply shows
the policy the image or clip and gives its path, so a later call can use an
image as a reference. The models are declared in `--sglang-config` as for
[prompt enhancement](/advanced/prompt-enhancement); video jobs are routed as
[Video Clips from a Frozen Diffusion Model](/advanced/video-generation)
describes, and the tools call the same image and video clients.

The tools work in agent functions, run by
`miles.rollout.generate_hub.agentic_tool_call.generate`. `multi_turn.generate`
takes only text tool results.

## Setup

- Declare each frozen diffusion model in `--sglang-config`.
- Set `--shared-media-dir` to a directory every engine and every trainer rank
  mounts. Images are written there, named by content hash, and engines write
  clips there.
- The rollout executor puts the run's router URLs (`MILES_MODEL_ROUTERS`) and
  the shared media directory (`MILES_SHARED_MEDIA_DIR`) in its environment, so
  an agent function finds a model by name in its own process, without `args`.
  An agent on another host is not started by the executor and must be handed
  both.

## In an agent function

```python
import secrets

from miles.rollout.agentic.diffusion_tools import DiffusionTools, ImageToolConfig, VideoToolConfig
from miles.utils.http_utils import post


def h3_fields(seconds, reference_images):
    # MiniMax-H3 reads the length only from target.
    return {"task": "ref2va", "target": {"short_edge": 768, "aspect_ratio": "16:9", "duration_seconds": float(seconds)}}


IMAGE = ImageToolConfig(model="z-image", width=768, height=768, max_concurrent_jobs=8)
VIDEO = VideoToolConfig(
    model="h3", min_seconds=4, max_seconds=8, min_references=1, max_concurrent_jobs=4, request_fields=h3_fields
)


async def agent(base_url, prompt, request_kwargs, metadata, **kwargs):
    tools = DiffusionTools(seed=secrets.randbits(32), image=IMAGE, video=VIDEO)
    messages = [{"role": "user", "content": prompt}]
    for _ in range(8):
        reply = await post(f"{base_url}/v1/chat/completions", {"messages": messages, "tools": tools.specs, **request_kwargs})
        message = reply["choices"][0]["message"]
        messages.append(message)
        if not message.get("tool_calls"):
            break
        for call in message["tool_calls"]:
            messages.append(await tools.call(call))
    return {"generated_media": [media.path for media in tools.media]}
```

- **Schemas.** `tools.specs` lists an OpenAI function for each tool configured:
  `generate_image(prompt, negative_prompt?)` and
  `generate_video(prompt, seconds?, reference_images?)`. The schema carries the
  config's `min_seconds`, `max_seconds`, `min_references` and `max_references`,
  and requires `reference_images` when `min_references` is at least 1; what the
  run fixes, such as the image size and the steps, is in the config.
- **Model fields.** `request_fields(seconds, reference_images)` returns a video
  model's own request fields for each call, from the length and references
  already checked against the config. The H3 example above is for the `ref2va`
  checkpoint that [Video Clips from a Frozen Diffusion Model](/advanced/video-generation)
  launches: 4 to 15 seconds, taken only from `target.duration_seconds`, and at
  least one reference image, which an earlier `generate_image` reply can
  supply. Prompt-only clips (`t2va`) are served by H3's `fl2va` checkpoint, a
  model of its own. Define the function at module level, so the config can be
  handed to an agent process.
- **Replies.** A successful call returns a `tool` message whose content is an
  `image_url` or `video_url` part holding the file's absolute path, then a text
  part giving that path.
- **Seeds.** The policy never picks a seed. The n-th request the episode sends
  to an engine, counting from 0, uses `(seed + n) % 2**32`, and a retry resends
  the same seed. Give each episode its own seed, as `secrets.randbits(32)` does:
  the samples of a group share a prompt, so a seed derived from it would give
  them the same media.
- **Record.** `tools.media` lists each file the episode made, with its kind,
  seed and tool call id, for the agent to hand to its reward function.
  `tools.errors` lists each call answered with an error, below.

## Errors

- **The policy reads it, and the episode goes on:** an unknown tool, arguments
  that are not a JSON object, a missing, unexpected or invalid argument, a
  reference image that is not a file in the shared media directory, and a
  request the engine refuses (a 4xx). The reply is a text `tool` message
  starting with `Error:`, and `tools.errors` gets a `ToolError` with the tool,
  the cause (`arguments`, or `refused` by the engine) and the message.
- **A refusal may be the run's, not the policy's.** The engine refuses a
  setting the run fixes, such as the image size or a `request_fields` value,
  the same way it refuses a bad prompt, and every call then fails. Each
  refusal is logged as a warning with the engine's answer; count
  `tools.errors` in the agent's metadata or reward to see it in a run.
- **The episode ends:** when an engine stays unavailable through its retries or
  deadline, or answers with something that is not the media asked for, the call
  raises `InfraAbort` with exit status `DiffusionUnavailable`. Let it propagate:
  the generate function discards the episode's sample and the group is dropped,
  unscored by `--group-rm`. An ordinary exception an agent function raises
  still trains what it collected; any `InfraAbort` discards it.

## Limits

- `max_concurrent_jobs` bounds the jobs in flight for each model across all of
  a rollout's agent processes on one host, holding a slot for a whole call,
  retries included.
- A turn that waits for a clip can take minutes; session and rollout timeouts
  must allow it.
