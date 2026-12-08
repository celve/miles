"""PromptRL's refiner step through Miles' own group reward and train-data conversion, with the launcher's parsed args, a
stand-in SGLang Diffusion engine behind the FLUX router entry, and stand-in format and OCR scorers."""

import asyncio
import base64
import io
import json
import shlex
import statistics
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from examples.experimental.promptrl import refiner
from PIL import Image
from scripts import run_promptrl_refiner_qwen25_vl_3b_flux1_dev as recipe
from tests.fast.fixtures.args_fixtures import parse_fsdp_test_config
from transformers import Qwen2_5_VLConfig

from miles.ray.rollout import train_data_conversion
from miles.rollout.rm_hub import batched_async_rm
from miles.rollout.rm_hub.promptrl import format_reward
from miles.utils.args.trainer_utils import compute_trainer_config
from miles.utils.function_registry import load_function
from miles.utils.retry_utils import NonRetryableError
from miles.utils.types import Sample

ORIGINALS = ['a shop sign that says "OPEN"', 'a mug that says "TEA"']
NUM_GROUPS = 2
REWRITES = recipe.REWRITES_PER_PROMPT


class _ImageEngine:
    """SGLang Diffusion's image route: a PNG whose red channel encodes the request's seed."""

    def __init__(self) -> None:
        self.requests: list[dict] = []
        engine = self

        class _Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                engine.requests.append(body)
                image = Image.new("RGB", (body["width"], body["height"]), (body["seed"] % 256, 0, 0))
                buffer = io.BytesIO()
                image.save(buffer, format="PNG")
                payload = json.dumps({"data": [{"b64_json": base64.b64encode(buffer.getvalue()).decode()}]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *args) -> None:
                pass

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.host, self.port = self._server.server_address
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()


class _Scorer:
    def __init__(self, score) -> None:
        self._score = score

    async def score(self, media, texts):
        return [self._score(item.data, text) for item, text in zip(media, texts, strict=True)]


def _ocr(png: bytes, text: str) -> float:
    assert text in ORIGINALS, "the generation reward reads the original prompt, never the rewrite"
    return Image.open(io.BytesIO(png)).getpixel((0, 0))[0] / 255


SCORERS = {"format": _Scorer(lambda png, text: format_reward(text)), "ocr": _Scorer(_ocr)}


def _parse(tmp_path, **script_args):
    Qwen2_5_VLConfig().save_pretrained(tmp_path / "Qwen2.5-VL-3B-Instruct")
    args = recipe.ScriptArgs(model_dir=str(tmp_path), output_dir=str(tmp_path / "out"), **script_args)
    return parse_fsdp_test_config(*shlex.split(recipe._train_args(args)))


@pytest.fixture
def engine():
    server = _ImageEngine()
    yield server
    server.close()


@pytest.fixture
def config(tmp_path, engine, monkeypatch):
    monkeypatch.setattr(refiner, "_clients", {})
    parsed = _parse(tmp_path, dump_train_data=True)
    routers = {recipe.REFINER_ID: ("127.0.0.1", 1), recipe.FLUX_ID: (engine.host, engine.port)}
    return parsed.model_copy(update=dict(sglang_model_routers=routers))


def _groups() -> list[list[Sample]]:
    """Two prompts' rewrites as the refiner's engine returns them; position 1 forgets its answer tags."""
    groups = []
    for g in range(NUM_GROUPS):
        group = []
        for p in range(REWRITES):
            response = f"a sign {g}{p}" if p == 1 else f"<answer>a sign {g}{p}</answer>"
            sample = Sample(
                group_index=g,
                index=g * REWRITES + p,
                prompt="<chat>",
                tokens=[7, 8, 9, 10, 11],
                response=response,
                response_length=3,
                status=Sample.Status.COMPLETED,
                metadata=dict(reward_tag="ocr", original_prompt=ORIGINALS[g]),
            )
            group.append(sample)
        groups.append(group)
    return groups


def _rollout(config) -> list[list[Sample]]:
    """Each group's reward as the rollout's group-rm path computes it."""
    groups = _groups()

    async def score_all():
        for group in groups:
            await batched_async_rm(config, group, inplace_set_reward_field=True, **SCORERS)

    asyncio.run(score_all())
    return groups


def test_a_step_renders_two_original_and_six_rewritten_images_per_prompt_each_with_its_own_seed(config, engine):
    groups = _rollout(config)

    assert len(engine.requests) == NUM_GROUPS * 8
    for g, original in enumerate(ORIGINALS):
        prompts = [r["prompt"] for r in engine.requests if r["prompt"] == original or r["prompt"].startswith(f"a sign {g}")]
        assert sorted(prompts) == sorted([f"a sign {g}{p}" for p in range(REWRITES)] + [original] * 2)
    assert len({r["seed"] for r in engine.requests}) == NUM_GROUPS * 8
    for request in engine.requests:
        assert {k: request[k] for k in recipe.FLUX_REQUEST} == recipe.FLUX_REQUEST
        assert "negative_prompt" not in request
    retained = [image for group in groups for image in group[0].metadata[refiner.PROMPTRL_KEY]["retained"]]
    assert [(image["position"], image["refined"]) for image in retained] == [(6, False), (7, False)] * NUM_GROUPS


def test_each_rewrite_takes_its_image_s_advantage_over_the_group_of_eight(config):
    for group in _rollout(config):
        images = [s.metadata[refiner.PROMPTRL_KEY]["image"] for s in group]
        images += group[0].metadata[refiner.PROMPTRL_KEY]["retained"]
        formats = [image["format"] for image in images]
        assert formats == [1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 5 / 6, 5 / 6]
        totals = [image["format"] + image["generation"] for image in images]
        assert [image["reward"] for image in images] == pytest.approx(totals)
        mean, std = statistics.fmean(totals), statistics.pstdev(totals)
        assert [image["advantage"] for image in images] == pytest.approx([(t - mean) / (std + 1e-4) for t in totals])
        assert [s.reward["advantage"] for s in group] == [image["advantage"] for image in images[:REWRITES]]
        assert [s.reward["reward"] for s in group] == [image["reward"] for image in images[:REWRITES]]
        assert images[1]["image_prompt"] == group[1].response


def test_the_loss_reads_the_six_rewrites_of_each_prompt_with_their_image_s_advantage(config):
    """Through the conversion the rollout executor calls, with the launcher's custom functions and its dump."""
    samples = [sample for group in _rollout(config) for sample in group]

    data = train_data_conversion.convert_samples_to_train_data(
        config,
        samples,
        metadata={},
        custom_convert_samples_to_train_data_func=load_function(config.custom_convert_samples_to_train_data_path),
        custom_reward_post_process_func=load_function(config.custom_reward_post_process_path),
    )

    assert len(data["tokens"]) == NUM_GROUPS * REWRITES
    assert data["loss_masks"] == [[1] * 3] * (NUM_GROUPS * REWRITES)
    assert data["rewards"] == [s.reward["advantage"] for s in samples]
    assert data["raw_reward"] == [s.reward["reward"] for s in samples]
    (dump,) = Path(config.custom_convert_samples_to_train_data_path.config.promptrl_dump_dir).glob("*.json")
    rows = json.loads(dump.read_text())
    assert [(r["group_index"], r["position"], r["loss_tokens"]) for r in rows["rewrites"]] == [
        (g, p, 3) for g in range(NUM_GROUPS) for p in range(REWRITES)
    ]
    assert all(r["train_advantage"] == r["advantage"] for r in rows["rewrites"])
    assert [(r["group_index"], r["position"]) for r in rows["retained"]] == [
        (g, p) for g in range(NUM_GROUPS) for p in (6, 7)
    ]


def test_miles_own_normalization_would_split_the_group_of_eight(config):
    """Without the custom post-process, Miles normalizes over the 6 rewrites alone and loses the retained images."""
    samples = [sample for group in _rollout(config) for sample in group]
    config = config.model_copy(update=dict(custom_reward_post_process_path=None))

    data = train_data_conversion.convert_samples_to_train_data(
        config, samples, metadata={}, custom_convert_samples_to_train_data_func=None, custom_reward_post_process_func=None
    )

    assert data["rewards"] != pytest.approx([s.reward["advantage"] for s in samples])


def test_the_step_logs_the_generation_reward_over_every_image(config, monkeypatch):
    logged = []
    monkeypatch.setattr(refiner.tracking, "log", lambda args, metrics, step_key: logged.append(metrics))
    groups = _rollout(config)

    refiner.log_rollout_data(4, config, [s for group in groups for s in group], None, 1.0)

    images = [s.metadata[refiner.PROMPTRL_KEY]["image"] for group in groups for s in group]
    retained = [image for group in groups for image in group[0].metadata[refiner.PROMPTRL_KEY]["retained"]]
    (metrics,) = logged
    assert metrics["rollout/promptrl/num_images"] == NUM_GROUPS * 8
    assert metrics["rollout/promptrl/generation_mean"] == pytest.approx(
        statistics.fmean(i["generation"] for i in images + retained)
    )
    assert metrics["rollout/promptrl/generation_original_mean"] == pytest.approx(
        statistics.fmean(i["generation"] for i in retained)
    )
    assert metrics["rollout/promptrl/format_mean"] == pytest.approx(5 / 6)


def test_an_unscored_image_stops_the_run(config):
    scorers = SCORERS | {"ocr": _Scorer(lambda png, text: None)}

    with pytest.raises(NonRetryableError, match="unscored"):
        asyncio.run(batched_async_rm(config, _groups()[0], **scorers))


def test_rewrites_are_rendered_only_from_text_without_special_tokens(config):
    with pytest.raises(NonRetryableError, match="skip-special-tokens"):
        asyncio.run(
            batched_async_rm(config.model_copy(update=dict(rollout_skip_special_tokens=False)), _groups()[0], **SCORERS)
        )


def test_advantages_are_clamped_and_a_uniform_group_has_none():
    assert refiner.group_advantages([0.5] * 8) == [0.0] * 8
    assert max(refiner.group_advantages([0.0] * 29 + [1.0])) == refiner.ADVANTAGE_CLAMP


@pytest.mark.parametrize("task, decay_iters", [("ocr", 12_285), ("geneval", 31_250)])
def test_the_launch_trains_the_refiner_on_its_rewrites_at_the_paper_s_settings(tmp_path, task, decay_iters):
    parsed = _parse(tmp_path, task=task)

    assert (parsed.n_samples_per_prompt, parsed.rollout_batch_size, parsed.global_batch_size) == (6, 8, 48)
    assert (parsed.rollout_temperature, parsed.rollout_top_k, parsed.rollout_max_response_len) == (1.0, 50, 512)
    assert (parsed.use_sampling_support_replay, parsed.rollout_skip_special_tokens, parsed.group_rm) == (
        False,
        True,
        True,
    )
    assert (parsed.use_kl_loss, parsed.kl_loss_type, parsed.kl_loss_coef) == (True, "k3", 0.01)
    (trainer,) = [compute_trainer_config(parsed, t) for t in parsed.raw_megatron.trainers]
    assert (trainer.backend.lr, trainer.backend.lr_decay_style, trainer.backend.lr_decay_iters) == (
        1e-6,
        "linear",
        decay_iters,
    )
    assert (parsed.colocate, parsed.train_backend, parsed.actor_num_gpus_per_node, parsed.rollout_num_gpus) == (
        False,
        "fsdp",
        1,
        7,
    )
    assert (parsed.use_dynamic_batch_size, parsed.max_tokens_per_gpu) == (True, 16384)
    flux = next(model for model in parsed.sglang.models if model.name == recipe.FLUX_ID)
    assert (flux.update_weights, flux.request_defaults) == (False, recipe.FLUX_REQUEST)
    assert [group.overrides["output_path"] for group in flux.server_groups] == [None]
