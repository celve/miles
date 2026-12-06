"""SFT on recorded agent episodes, in the tokens the session server builds for them in RL.

Each row is an episode's ``messages``, media as shared paths (``miles.utils.media_refs``), with its ``tools`` under
``--tool-key``; ``sft_row_from_session`` makes one from a session's records. The episode is rendered with the run's
TITO tokenizer (``--tito-model``) the way the session server tokenizes a trajectory turn by turn, and every image and
clip is expanded as the session server's counted check expects the engines to expand it, under the run's
``--sglang-mm-process-config``.

An assistant message may carry three SFT keys, which the template never sees: ``completion_token_ids``, the tokens the
policy sampled for it (else it is trained as the template writes it); ``template_args``, the template arguments its
turn was rendered with (else the launch's, as the session server resolves a new trajectory's); and ``step_loss_mask``
0, which leaves it untrained. Untrained and without its tokens, it is prompt, as the session server renders an
assistant message the client wrote. Every other token is untrained.

An episode longer than ``--max-seq-len`` is cut as RL truncates a session's trajectory: inside the trained reply the
limit falls in, or else at the end of the last trained reply before it, dropping later turns and their media.
"""

import logging
from collections.abc import Mapping, Sequence
from typing import Any

from miles.backends.training_utils.data.token_space_media_process import RolloutEngineProcessorArgs
from miles.rollout.base_types import BaseRolloutFn, RolloutFnConstructorInput, RolloutFnInput, RolloutFnTrainOutput
from miles.rollout.session.image_expansion import (
    COUNTED_MEDIA,
    COUNTED_TITO_MODELS,
    ImageTokenCounter,
    expand_input_ids,
    media_token_counter,
)
from miles.utils.chat_template_utils import TITOTokenizer, get_tito_tokenizer
from miles.utils.chat_template_utils.tito_tokenizer import extract_template_args
from miles.utils.media_refs import collect_media_refs
from miles.utils.processing_utils import load_tokenizer
from miles.utils.rollout_data_config import lower_limit
from miles.utils.types import Sample

__all__ = [
    "COMPLETION_TOKEN_IDS",
    "TEMPLATE_ARGS",
    "MultimodalSftRollout",
    "expand_media",
    "render_episode",
    "sft_row_from_session",
]

logger = logging.getLogger(__name__)

COMPLETION_TOKEN_IDS = "completion_token_ids"
STEP_LOSS_MASK = "step_loss_mask"
TEMPLATE_ARGS = "template_args"
_SFT_KEYS = (COMPLETION_TOKEN_IDS, STEP_LOSS_MASK, TEMPLATE_ARGS)


def sft_row_from_session(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """An SFT row from a session's records as ``GET /sessions/{id}`` returns them (its latest path): each turn's new
    messages and its reply, as the engine returned it, with the tokens it sampled and the template arguments the turn
    was rendered with; the row's tools are the first turn's.

    The session keeps its own copy of every earlier message, whatever spelling the client replays, so only the messages
    a request adds count. An assistant message the client wrote is prompt to the session, so it stays untrained here.
    """
    messages: list[dict[str, Any]] = []
    for turn, record in enumerate(records):
        sent, choice = record["request"]["messages"], record["response"]["choices"][0]
        if len(sent) < len(messages):
            raise ValueError(f"turn {turn} does not extend the turns before it")
        if choice.get("finish_reason") == "length" and turn < len(records) - 1:
            raise ValueError(
                f"turn {turn} was cut by the length limit and continued; the session closed it with tokens no "
                "message holds"
            )
        messages += [
            {**message, STEP_LOSS_MASK: 0} if message["role"] == "assistant" else message
            for message in sent[len(messages) :]
        ]
        # SGLang's entries are (logprob, token id, token text).
        output_ids = [entry[1] for entry in choice["meta_info"]["output_token_logprobs"]]
        messages.append(
            {
                **choice["message"],
                COMPLETION_TOKEN_IDS: output_ids,
                TEMPLATE_ARGS: extract_template_args(record["request"]),
            }
        )
    tools = records[0]["request"].get("tools")
    return {"messages": messages, **({"tools": tools} if tools else {})}


def render_episode(
    tito: TITOTokenizer, messages: Sequence[dict[str, Any]], *, template_args: dict[str, Any]
) -> tuple[list[int], list[int]]:
    """The tokens of ``messages`` through their last turn, one placeholder per media, and their loss mask.

    The first prompt is the template's render; each later one extends the tokens before it with ``merge_tokens``, as
    the session server extends a checkpoint. A turn renders with its own ``template_args``, else ``template_args``.
    """
    rendered = [{key: value for key, value in message.items() if key not in _SFT_KEYS} for message in messages]
    tokens: list[int] = []
    mask: list[int] = []
    committed = 0
    for turn, message in enumerate(messages):
        if not _is_turn(message):
            continue
        args = message.get(TEMPLATE_ARGS)
        if args is None:
            args = template_args
        if committed == 0:
            prompt = tito.apply_chat_template(
                rendered[:turn], add_generation_prompt=True, tokenize=True, template_args=args
            )
        else:
            prompt = tito.merge_tokens(rendered[:committed], rendered[:turn], tokens, template_args=args)
        if prompt[: len(tokens)] != tokens:
            raise ValueError(f"the prompt of message {turn} rewrites the tokens before it")
        completion = message.get(COMPLETION_TOKEN_IDS)
        if completion is None:
            completion = _template_completion_ids(tito, rendered[: turn + 1], template_args=args)
        trained = int(message.get(STEP_LOSS_MASK, 1) == 1)
        mask += [0] * (len(prompt) - len(tokens)) + [trained] * len(completion)
        tokens = prompt + list(completion)
        committed = turn + 1
    return tokens, mask


def _template_completion_ids(
    tito: TITOTokenizer, messages: Sequence[dict[str, Any]], *, template_args: dict[str, Any]
) -> list[int]:
    """The last message's tokens as the template writes them: its render after the generation prompt, without the
    tokens the template writes after the policy's stop token."""
    prompt = tito.apply_chat_template(messages[:-1], add_generation_prompt=True, template_args=template_args)
    turn = tito.apply_chat_template(messages, add_generation_prompt=False, template_args=template_args)
    if not turn.startswith(prompt):
        raise ValueError(f"the template renders message {len(messages) - 1} under another prompt than it generates")
    ids = tito.tokenizer.encode(turn[len(prompt) :], add_special_tokens=False)
    while ids and ids[-1] in tito.trailing_token_ids:
        ids.pop()
    return ids


async def expand_media(
    counter: ImageTokenCounter, tokens: list[int], mask: list[int], media: Mapping[str, list[str]]
) -> tuple[list[int], list[int]]:
    """Each media placeholder replaced by the media's tokens, as the engines expand it, untrained."""
    expanded_tokens, expanded_mask, _ = await _expand_media(counter, tokens, mask, media)
    return expanded_tokens, expanded_mask


async def _expand_media(
    counter: ImageTokenCounter, tokens: list[int], mask: list[int], media: Mapping[str, list[str]]
) -> tuple[list[int], list[int], dict[str, list[int]]]:
    """``expand_media``'s tokens and mask, and where each media's tokens end, by kind, in order."""
    kinds = {counter.placeholder_id: "images", counter.video_placeholder_id: "videos"}
    expansions = {
        counter.placeholder_id: await counter.expand_images(media.get("images", [])),
        counter.video_placeholder_id: await counter.expand_videos(media.get("videos", [])),
    }
    expanded_tokens = expand_input_ids(tokens, expansions)
    expanded_mask: list[int] = []
    ends: dict[str, list[int]] = {kind: [] for kind in kinds.values()}
    for token_id, trained in zip(tokens, mask, strict=True):
        if token_id not in expansions:
            expanded_mask.append(trained)
            continue
        if trained:
            raise ValueError("a media placeholder sits in a trained assistant turn")
        ends_of_kind = ends[kinds[token_id]]
        expanded_mask += [0] * len(expansions[token_id][len(ends_of_kind)])
        ends_of_kind.append(len(expanded_mask))
    return expanded_tokens, expanded_mask, ends


def _cut_to_length(
    tokens: list[int],
    mask: list[int],
    media: dict[str, list[str]] | None,
    media_ends: Mapping[str, list[int]],
    max_seq_len: int,
) -> tuple[list[int], list[int], dict[str, list[str]] | None]:
    """The episode within ``max_seq_len`` tokens: cut inside the trained reply the limit falls in, else through the last
    trained reply before it, as ``truncate_samples_by_total_tokens`` strips a turn's output or drops the turn; the media
    whose tokens the cut keeps stay."""
    if max_seq_len < 1:
        raise ValueError(f"--max-seq-len must be positive, got {max_seq_len}")
    if len(tokens) <= max_seq_len:
        return tokens, mask, media
    end = next((i + 1 for i in range(max_seq_len - 1, -1, -1) if mask[i]), 0)
    if end == 0:
        raise ValueError(f"the episode's first trained reply starts past --max-seq-len {max_seq_len}")
    if mask[max_seq_len - 1]:
        end = max_seq_len
    if media:
        kept = {kind: paths[: sum(e <= end for e in media_ends[kind])] for kind, paths in media.items()}
        media = {kind: paths for kind, paths in kept.items() if paths} or None
    return tokens[:end], mask[:end], media


def _is_turn(message: Mapping[str, Any]) -> bool:
    """An assistant message the policy wrote: trained, or carrying the tokens it sampled."""
    trained = message.get(STEP_LOSS_MASK, 1) == 1
    return message["role"] == "assistant" and (trained or message.get(COMPLETION_TOKEN_IDS) is not None)


def _through_last_turn(messages: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    if any(message["role"] == "assistant" and collect_media_refs([message], None) for message in messages):
        raise ValueError("an assistant message carries media, which a policy never writes")
    last = max((i for i, message in enumerate(messages) if _is_turn(message)), default=None)
    if last is None:
        raise ValueError("an SFT episode needs an assistant turn that is trained or carries its sampled tokens")
    return list(messages[: last + 1])


class MultimodalSftRollout(BaseRolloutFn):
    """``--rollout-function-path`` for an SFT run on recorded episodes; async, as the processor is."""

    def __init__(self, input: RolloutFnConstructorInput) -> None:
        super().__init__(input)
        args = input.args
        self.args, self.data_source = args, input.data_source
        tokenizer = load_tokenizer(
            args.hf_checkpoint, chat_template_path=args.chat_template_path, trust_remote_code=True
        )
        # The session server's tokenizer and counter, built from the same launch args.
        self.tito = get_tito_tokenizer(
            tokenizer, tokenizer_type=args.tito_model, chat_template_kwargs=args.apply_chat_template_kwargs
        )
        processor_args = (
            RolloutEngineProcessorArgs.from_sglang_config(args.sglang, hf_checkpoint=args.hf_checkpoint)
            if args.multimodal_token_space_processing
            else None
        )
        self.counter = media_token_counter(
            hf_checkpoint=args.hf_checkpoint,
            processor_args=processor_args,
            tito_model=args.tito_model,
            tokenizer=tokenizer,
        )

    async def __call__(self, input: RolloutFnInput) -> RolloutFnTrainOutput:
        assert not input.evaluation, "an SFT run on recorded episodes has no evaluation"
        groups = self.data_source.get_samples(self.args.rollout_batch_size)
        for group in groups:
            for sample in group:
                await self._fill(sample)
        if input.rollout_id == 0 and groups:
            sample = groups[0][0]
            logger.info(
                f"multimodal SFT: {len(groups)} episodes; the first has {len(sample.tokens)} tokens, "
                f"{sum(sample.loss_mask)} trained, media {sample.multimodal_inputs}"
            )
        return RolloutFnTrainOutput(samples=groups)

    async def _fill(self, sample: Sample) -> None:
        messages = _through_last_turn(sample.prompt)
        # Resolved as the session server resolves a new trajectory's first request.
        request = self.tito.resolve_request_args({"tools": (sample.metadata or {}).get("tools")}, turn_args=None)
        tokens, mask = render_episode(self.tito, messages, template_args=extract_template_args(request))
        media = collect_media_refs(messages, None)
        media_ends: dict[str, list[int]] = {}
        if media:
            tokens, mask, media_ends = await _expand_media(self._counter_for(media), tokens, mask, media)
        max_seq_len = lower_limit(self.args.max_seq_len, sample.max_seq_len)
        if max_seq_len is not None:
            tokens, mask, media = _cut_to_length(tokens, mask, media, media_ends, max_seq_len)
        trained_from = mask.index(1) if 1 in mask else len(mask) - 1
        sample.tokens = tokens
        sample.response_length = len(tokens) - trained_from
        sample.loss_mask = mask[trained_from:]
        sample.multimodal_inputs = media
        sample.reward = 0

    def _counter_for(self, media: Mapping[str, list[str]]) -> ImageTokenCounter:
        if self.counter is None:
            raise ValueError(
                "an episode with media needs --multimodal-token-space-processing and a --tito-model whose turns the "
                f"session server counts ({', '.join(sorted(COUNTED_TITO_MODELS))})"
            )
        if other := set(media) - COUNTED_MEDIA:
            raise ValueError(f"multimodal SFT takes images and clips only, not {sorted(other)}")
        return self.counter
