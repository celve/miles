"""LLM-I's ``<imgen>`` tags: the pattern that finds them, and the parser and validator its reward runs on each one.

Ported line for line from LLM-I (https://github.com/ByteDance-BandAI/LLM-I at a20e409, Apache-2.0):
``verl/utils/reward_score/llmi_rm.py`` (``parse_image_tag``, ``is_image_valid``) and ``imageutils/interleaved_gen.py``
(the tag pattern).
"""

import ast
import re
from typing import Any

IMGEN_PATTERN = re.compile(r"<imgen>({.*?})</imgen>", flags=re.DOTALL)
# A code tag is matched by pattern before ast, so code holding quotes or backslashes that ast would reject still parses.
_CODE_TAG = re.compile(r"^\s*{'source': 'code', 'description': '([^']*)', 'params': {'code': '(.*)'}}\s*$", re.DOTALL)
TOOLS = ("diffusion", "search", "code", "edit")


def parse_image_tag(dict_string: str) -> dict[str, Any] | None:
    if "'source': 'code'" in dict_string:
        match = _CODE_TAG.search(dict_string)
        if match:
            description, code = match.groups()
            return {"source": "code", "description": description, "params": {"code": code}}
    try:
        parsed = ast.literal_eval(dict_string)
    except Exception:
        return None
    return parsed if isinstance(parsed, dict) else None


def is_image_valid(content: str, tag_len: int, input_image_num: int = 0) -> bool:
    data = parse_image_tag(content)
    if not data or not isinstance(data, dict):
        return False
    if set(data.keys()) != {"source", "description", "params"}:
        return False
    if not isinstance(data.get("description"), str) or not isinstance(data.get("params"), dict):
        return False
    source = data.get("source")
    params = data.get("params")
    if source == "diffusion":
        return isinstance(params.get("prompt"), str) and set(params.keys()) == {"prompt"}
    if source == "search":
        return isinstance(params.get("query"), str) and set(params.keys()) == {"query"}
    if source == "code":
        return isinstance(params.get("code"), str) and set(params.keys()) == {"code"}
    if source == "edit":
        return (
            isinstance(params.get("img_index"), int)
            and params.get("img_index") >= 0
            and params.get("img_index") < input_image_num + tag_len
            and isinstance(params.get("prompt"), str)
            and set(params.keys()) == {"img_index", "prompt"}
        )
    return False
