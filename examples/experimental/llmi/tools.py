"""LLM-I's four image tools: code, search, diffusion and edit, each returning a PIL image or ``None``.

Ported from LLM-I (https://github.com/ByteDance-BandAI/LLM-I at a20e409, Apache-2.0):

- code: ``imageutils/code_exec.py`` verbatim — the model's code between LLM-I's header and footer, in a plain
  subprocess (unsandboxed) with a 10 s timeout, the image read from what it writes to stdout.
- search: ``imageutils/search_client.py`` — SerpAPI ``google_images``, the top 15 results, the first one whose image
  downloads (2 s timeouts) at 400x400 pixels of area or more, three tries for an empty result. The released client
  cannot run: it calls ``.ok()`` on the parsed JSON, reads ``.result`` off a list and a ``"url"`` key SerpAPI does not
  return. Here the response is checked with ``is_success`` and each result's full-size ``"original"`` URL is used.
- diffusion and edit: LLM-I's Qwen-Image and Qwen-Image-Edit servers (``examples/qwen_image_deployment``) ask
  diffusers for 1024x1024 at 25 steps, and edits at 50 steps, with no negative prompt and so no CFG, one attempt with a
  120 s timeout and a fresh random seed. Here the same models run as the job's frozen SGLang Diffusion engines, which
  need CFG turned off (``guidance_scale=1``) and a seed sent, since they default to CFG with a blank negative prompt
  and to seed 42.
"""

import asyncio
import codecs
import io
import logging
import random
import re
from dataclasses import dataclass

import httpx
from PIL import Image

from miles.rollout.generate_utils.image_generation import ImageEditRequest, ImageGenerationClient, ImageRequest

logger = logging.getLogger(__name__)

CODE_TIMEOUT_SECS = 10.0
_CODE_HEAD = (
    "import sys\nimport io\nimport matplotlib.pyplot as plt\nimport pandas as pd\nimport seaborn as sns\nimport numpy "
    "as np\nplt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'SimHei', 'Arial Unicode MS']\n"
    "plt.rcParams['axes.unicode_minus'] = False\n\n"
)
_CODE_FOOTER = """\n\n
try:
    buffer = io.BytesIO()
    plt.savefig(buffer, format='png', bbox_inches='tight')
    plt.close('all')
    image_bytes = buffer.getvalue()
    sys.stdout.buffer.write(image_bytes)
    sys.stdout.flush()

except Exception as e:
    sys.stderr.write(f"fail: {e}")
    sys.stderr.flush()
    sys.exit(1)
    """

SERPAPI_URL = "https://serpapi.com/search"
_SEARCH_TOPK = 15
_SEARCH_TRIES = 3
_SEARCH_DOWNLOAD_TIMEOUT_SECS = 2.0
# The released client sets no timeout on the SerpAPI call itself; this one only keeps a stalled call from hanging.
_SEARCH_API_TIMEOUT_SECS = 60.0
_MIN_RESOLUTION = 400 * 400
_MAX_RESOLUTION = 1024 * 1024 * 5 * 5

DIFFUSION_SIZE = 1024
DIFFUSION_STEPS = 25
EDIT_STEPS = 50
ENGINE_TIMEOUT_SECS = 120.0
_NO_CFG = 1.0


def sanitize_code(code: str) -> str:
    code = re.sub(r"^```(?:python)?", "", code.strip(), flags=re.IGNORECASE)
    code = re.sub(r"```$", "", code.strip())
    try:
        code = codecs.decode(code, "unicode_escape")
    except Exception as e:
        logger.debug(f"code sanitize failed: {e!r}")
        code = code.replace("\\n", "\n").replace("\\t", "\t").replace('\\"', '"').replace("\\'", "'")
    return code


async def run_code(code: str, *, python: str, timeout_secs: float = CODE_TIMEOUT_SECS) -> Image.Image | None:
    """Run the model's plotting code and return the figure it leaves, or ``None`` on any failure."""
    try:
        process = await asyncio.create_subprocess_exec(
            python,
            "-c",
            _CODE_HEAD + sanitize_code(code) + _CODE_FOOTER,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
    except Exception as e:
        logger.debug(f"code did not start: {e!r}")
        return None
    try:
        stdout, stderr = await asyncio.wait_for(process.communicate(), timeout=timeout_secs)
    except (TimeoutError, asyncio.TimeoutError):
        process.kill()
        await process.wait()
        return None
    if process.returncode != 0 or not stdout:
        logger.debug(f"code failed ({process.returncode}): {stderr[-500:]!r}")
        return None
    try:
        return Image.open(io.BytesIO(stdout))
    except Exception as e:
        logger.debug(f"code wrote no image: {e!r}")
        return None


class SerpApiImageSearch:
    def __init__(self, api_key: str | None, *, url: str = SERPAPI_URL) -> None:
        self._api_key = api_key
        self._url = url

    @property
    def has_key(self) -> bool:
        return bool(self._api_key)

    async def get_image(self, query: str) -> Image.Image | None:
        if not self._api_key:
            # SerpAPI answers a keyless call with an error, so the released client's search fails the same way.
            return None
        async with httpx.AsyncClient(follow_redirects=True) as client:
            try:
                urls = []
                for _ in range(_SEARCH_TRIES):
                    urls = await self._search(client, query)
                    if urls:
                        break
            except Exception as e:
                logger.warning(f"search for {query!r} failed: {e!r}")
                return None
            if not urls:
                return None
            downloads = [asyncio.create_task(_download_image(client, url)) for url in urls]
            try:
                for download in downloads:
                    if (image := await download) is not None:
                        return image
            finally:
                for download in downloads:
                    download.cancel()
                await asyncio.gather(*downloads, return_exceptions=True)
        return None

    async def _search(self, client: httpx.AsyncClient, query: str) -> list[str]:
        params = {"q": query, "engine": "google_images", "api_key": self._api_key}
        response = await client.get(self._url, params=params, timeout=_SEARCH_API_TIMEOUT_SECS)
        body = response.json()
        if not response.is_success or "error" in body:
            return []
        return [item["original"] for item in body.get("images_results", [])[:_SEARCH_TOPK] if "original" in item]


async def _download_image(client: httpx.AsyncClient, url: str) -> Image.Image | None:
    try:
        response = await client.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=_SEARCH_DOWNLOAD_TIMEOUT_SECS)
        response.raise_for_status()
        with Image.open(io.BytesIO(response.content)) as image:
            image.verify()
        with Image.open(io.BytesIO(response.content)) as image:
            image = image.copy()
    except Exception:
        return None
    width, height = image.size
    return image if _MIN_RESOLUTION <= width * height <= _MAX_RESOLUTION else None


@dataclass
class LlmiTools:
    """The tools as `interleaved_generation` calls them; ``diffusion_client`` and ``edit_client`` reach the frozen
    Qwen-Image and Qwen-Image-Edit engines and are built with no retries and a 120 s timeout."""

    diffusion_client: ImageGenerationClient
    edit_client: ImageGenerationClient
    searcher: SerpApiImageSearch
    python: str

    async def diffusion(self, prompt: str) -> Image.Image | None:
        request = ImageRequest(
            prompt=prompt,
            seed=_fresh_seed(),
            width=DIFFUSION_SIZE,
            height=DIFFUSION_SIZE,
            num_inference_steps=DIFFUSION_STEPS,
            guidance_scale=_NO_CFG,
        )
        return Image.open(io.BytesIO(await self.diffusion_client.generate_image(request)))

    async def search(self, query: str) -> Image.Image | None:
        return await self.searcher.get_image(query)

    async def code(self, code: str) -> Image.Image | None:
        return await run_code(code, python=self.python)

    async def edit(self, image: Image.Image, prompt: str) -> Image.Image | None:
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        request = ImageEditRequest(
            prompt=prompt,
            seed=_fresh_seed(),
            image=buffer.getvalue(),
            num_inference_steps=EDIT_STEPS,
            guidance_scale=_NO_CFG,
        )
        return Image.open(io.BytesIO(await self.edit_client.edit_image(request)))


def _fresh_seed() -> int:
    return random.randrange(2**31)
