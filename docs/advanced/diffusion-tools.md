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
from miles.rollout.agentic.diffusion_tools import DiffusionTools, ImageToolConfig, VideoToolConfig
from miles.utils.http_utils import post

IMAGE = ImageToolConfig(model="z-image", width=768, height=768, max_concurrent_jobs=8)
VIDEO = VideoToolConfig(model="h3", max_seconds=5, max_concurrent_jobs=4, fields={"task": "ref2va"})


async def agent(base_url, prompt, request_kwargs, metadata, **kwargs):
    tools = DiffusionTools(seed=metadata["seed"], image=IMAGE, video=VIDEO)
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
  `generate_video(prompt, seconds?, reference_images?)`. What the run fixes,
  such as the image size, the steps and H3's `task`, is in the config.
- **Replies.** A successful call returns a `tool` message whose content is an
  `image_url` or `video_url` part holding the file's absolute path, then a text
  part giving that path.
- **Seeds.** The policy never picks a seed. The n-th request the episode sends
  to an engine, counting from 0, uses `(seed + n) % 2**32`, and a retry resends
  the same seed.
- **Record.** `tools.media` lists each file the episode made, with its kind,
  seed and tool call id, for the agent to hand to its reward function.

## Errors

- **The policy reads it, and the episode goes on:** an unknown tool, arguments
  that are not a JSON object, a missing, unexpected or invalid argument, a
  reference image that is not a file in the shared media directory, and a
  request the engine refuses (a 4xx). The reply is a text `tool` message
  starting with `Error:`.
- **The episode ends:** when an engine stays unavailable through its retries or
  deadline, or answers with something that is not the media asked for, the call
  raises `InfraAbort` with exit status `DiffusionUnavailable`. Let it propagate:
  the generate function discards the episode's sample and the group is dropped.
  Any other error an agent function raises still trains what it collected.

## Limits

- `max_concurrent_jobs` bounds the jobs in flight for each model across all of
  a rollout's agent processes on one host, holding a slot for a whole call,
  retries included.
- A turn that waits for a clip can take minutes; session and rollout timeouts
  must allow it.
