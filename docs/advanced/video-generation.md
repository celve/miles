---
title: Video Clips from a Frozen Diffusion Model
description: Ask a frozen SGLang Diffusion video model in the run for a clip, through the Miles router's video job routes, and get back its path in a shared directory.
---
An agent or reward function can ask a frozen video model in the run for a clip
and get back the clip's file path. The model is a diffusion model in
`--sglang-config`, declared as for
[prompt enhancement](/advanced/prompt-enhancement),
and served by `sglang.multimodal_gen`. This page covers how its jobs are
routed, the client, and its limits.

## Jobs stay on the engine that took them

SGLang serves video as asynchronous jobs on `/v1/videos`: a submission answers
at once with a job id, and the job is then polled, downloaded and deleted by
that id. A job exists only in the memory of the engine that took it, so the
Miles router (`--router miles`) handles these routes itself:

- A submission goes to the engine with the fewest active requests, and an
  accepted job counts as one of them until a poll shows it `completed` or
  `failed`, it is deleted, or nobody has polled it for ten minutes.
- A poll, a download (`/v1/videos/{id}/content`) or a delete goes to the engine
  that took the job. An id the router does not know answers 404 without
  reaching any engine.
- When that engine is dead, deregistered or unreachable, the router answers 503.
  Removing an engine forgets its jobs, which then answer 404.
- A submission whose engine refuses the connection goes to the next engine,
  since no job was made.

`GET /video_jobs` on the router lists, per engine, its open jobs, the jobs it
tracks and the jobs it has accepted since the router started.

## Asking for a clip

```python
from miles.rollout.generate_utils.video_generation import VideoRequest, video_generation_client

client = video_generation_client(args, "h3", clip_dir="/shared/clips", deadline_secs=1800)
path = await client.generate_video(
    VideoRequest(
        prompt=prompt,
        seed=seed,
        seconds=5,
        reference_images=("/shared/refs/cat.png",),
        num_inference_steps=30,
        fields={"task": "ref2va", "target": {"short_edge": 768, "aspect_ratio": "16:9", "duration_seconds": 5.0}},
    )
)
```

The client submits the job through the model's router with `output_path` set
to `clip_dir`, polls it every `poll_interval_secs`, deletes it, and returns the
clip's path, checked to lie in `clip_dir`. `clip_dir` must be a directory that
every node mounts, since only paths travel.

- **Media.** Reference images and the first and last frames go as SGLang's
  `conditions` list, the form its MiniMax-H3 pipeline reads (keyframes at
  frame 0 and -1, then references); a control video goes as SGLang's
  `video_path`. Paths must be absolute.
- **Model fields.** `fields` carries the model's own request fields, such as
  H3's `task`, `target` and `reference_resize_mode`; it may not set what the
  client sets itself.
- **Seeds.** The seed must be in `[0, 2**32)`. Every retry resubmits the same
  body, seed included.
- **Errors.** A 4xx at submission raises `VideoGenerationRefused`, a
  `NonRetryableError`, and is not retried. A 5xx, a broken connection, a
  timeout, a `failed` job, a job the router no longer knows, or more than
  `max_poll_failures` failed polls in a row fails the attempt; after
  `max_retries` retries, or once `deadline_secs` has passed since the call
  began, the client raises `VideoGenerationUnavailable`, which a reward
  function can turn into a `None` reward. An unknown model name raises
  `NonRetryableError`, never falling back to the policy's router.

## Known limits

- In SGLang builds whose delete does not cancel the job, a job deleted before
  it finishes (a client past its deadline) keeps running on its engine, while
  the router no longer counts it.
- A submission that times out may have made a job nobody polls; the router
  stops counting it after ten minutes.
- The client does not map a model's own prompt conventions, such as H3's
  `<Subject k>` reference lines; the caller writes the prompt.
