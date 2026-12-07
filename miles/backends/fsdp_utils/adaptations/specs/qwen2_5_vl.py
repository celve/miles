"""Qwen2.5-VL runs on the stock HF path with its packed boundaries, kept out of the vision tower, as Qwen3-VL does."""

from miles.backends.fsdp_utils.adaptations.arch_adapter import ArchAdapter
from miles.backends.fsdp_utils.adaptations.packing import keep_packing_kwargs_out_of_vision

# SGLang's Qwen2.5-VL `load_weights` resolves only the checkpoint's names; transformers 5's `model.visual.*` and
# `model.language_model.*` raise KeyError or are skipped silently.
_CHECKPOINT_PREFIXES = {"model.visual.": "visual.", "model.language_model.": "model."}


def _to_checkpoint_name(name, full, model):
    prefix = next(p for p in _CHECKPOINT_PREFIXES if name.startswith(p))
    yield _CHECKPOINT_PREFIXES[prefix] + name.removeprefix(prefix), full


class Qwen25VLAdapter(ArchAdapter):
    model_types = frozenset({"qwen2_5_vl"})
    verified = True
    passes_attention_packing_kwargs = True

    def patch_model(self, model, args):
        keep_packing_kwargs_out_of_vision(model)

    def param_transform(self, name, param):
        return _to_checkpoint_name if name.startswith(tuple(_CHECKPOINT_PREFIXES)) else None
