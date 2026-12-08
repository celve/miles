import os

import imageio_ffmpeg
import numpy as np
import pytest
from tests.fast.rollout.generate_utils.test_video_generation import make_env  # noqa: F401

from miles.rollout.agentic import diffusion_tools
from miles.utils.test_utils.mock_image_engine import MockImageEngine

H3_DEFAULTS = {"task": "ref2va", "target": {"short_edge": 480, "aspect_ratio": "16:9"}}


def model(name: str, url: str, **settings) -> dict:
    """One entry of an agent function's ``models``, as ``agentic_tool_call`` hands it over."""
    defaults = {"request_defaults": {}, "request_timeout_secs": 30.0, "max_concurrent_requests": None}
    return {"name": name, "url": url, **defaults, **settings}


def mp4(path, *, frames: int = 8) -> bytes:
    writer = imageio_ffmpeg.write_frames(str(path), (32, 16), fps=8, macro_block_size=1)
    writer.send(None)
    for i in range(frames):
        writer.send(np.full((16, 32, 3), 25 * i, dtype=np.uint8).tobytes())
    writer.close()
    return path.read_bytes()


@pytest.fixture(autouse=True)
def ffmpeg_on_path(tmp_path_factory, monkeypatch):
    """REEL's media helpers run ``ffmpeg`` from PATH (and fall back to it for ``ffprobe``)."""
    bin_dir = tmp_path_factory.mktemp("bin")
    os.symlink(imageio_ffmpeg.get_ffmpeg_exe(), bin_dir / "ffmpeg")
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")


@pytest.fixture(autouse=True)
def no_retries(monkeypatch):
    monkeypatch.setattr(diffusion_tools, "_MAX_RETRIES", 0)


@pytest.fixture
def engines(tmp_path, make_env):  # noqa: F811
    """Z-Image and H3 stand-ins and the ``models`` an agent gets for them; H3 answers with a real 1 s clip."""
    image = MockImageEngine()
    video = make_env(clip_bytes=mp4(tmp_path / "fixture.mp4"))

    class _Engines:
        image_engine = image
        video_engine = video.engines[0]
        models = {
            "zimage": model("zimage", image.url, request_defaults={"width": 64, "height": 36}),
            "h3": model("h3", video.server.url, request_defaults=H3_DEFAULTS),
        }

    yield _Engines
    image.close()
