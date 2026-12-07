"""GenEval of an image (PromptRL's training reward), as a reward pool scorer: a CPU worker that sends each batch of PNG
bytes to GenEval servers (`examples/experimental/promptrl/geneval_server.py`, in GenEval's own venv) and returns their partial-credit
`score`.

A scorer's text is the image's GenEval spec as JSON: the metadata record of GenEval's prompt files (`tag`, `include`,
optionally `exclude` and `prompt`), which `miles.rollout.rm_hub.promptrl.scorer_text` builds.
"""

import base64
import itertools
import json
import logging

import httpx

logger = logging.getLogger(__name__)


class GenEvalScorer:
    def __init__(self, *, device, urls: list[str], timeout_secs: float = 600.0) -> None:
        assert urls, "GenEvalScorer needs at least one server URL"
        self._urls = list(urls)
        self._next_url = itertools.count()
        self._client = httpx.Client(timeout=timeout_secs)

    def score_batch(self, images: list[bytes], specs: list[str]) -> list[float | None]:
        """Each image's score against its spec; None for a spec that is not a GenEval record or an image the server
        cannot decode. A server error raises, which fails the whole batch."""
        parsed = [_parse_spec(spec) for spec in specs]
        valid = [i for i, spec in enumerate(parsed) if spec is not None]
        scores: list[float | None] = [None] * len(images)
        if valid:
            results = self._post([images[i] for i in valid], [parsed[i] for i in valid])
            for index, result in zip(valid, results, strict=True):
                scores[index] = None if result is None else float(result["score"])
        return scores

    def _post(self, images: list[bytes], specs: list[dict]) -> list[dict | None]:
        url = self._urls[next(self._next_url) % len(self._urls)]
        body = {"images": [base64.b64encode(image).decode() for image in images], "specs": specs}
        response = self._client.post(f"{url}/score", json=body)
        response.raise_for_status()
        results = response.json()["results"]
        if len(results) != len(images):
            raise ValueError(f"GenEval server {url} answered {len(results)} results for {len(images)} images")
        return results


def _parse_spec(text: str) -> dict | None:
    try:
        spec = json.loads(text)
    except json.JSONDecodeError:
        spec = None
    if isinstance(spec, dict) and isinstance(spec.get("tag"), str) and isinstance(spec.get("include"), list):
        return spec
    logger.warning(f"GenEval got a text that is not a GenEval spec: {text!r:.200}")
    return None
