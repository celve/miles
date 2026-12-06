"""Fixture inputs that `make_golden.py` runs through LLM-I's code and `test_golden.py` through the port, and the fake
tools both sides use. It imports only PIL, so LLM-I's environment can load it."""

from PIL import Image


def _tag(body: str) -> str:
    return f"<imgen>{body}</imgen>"


DIFFUSION = "{'source': 'diffusion', 'description': 'a cat', 'params': {'prompt': 'a cat on a mat'}}"
SEARCH = '{"source": "search", "description": "Eiffel", "params": {"query": "Eiffel Tower at night"}}'
CODE = "{'source': 'code', 'description': 'sine', 'params': {'code': 'plt.title('sin')\nplt.plot([1, 2])'}}"


def edit(index, prompt: str = "make it blue") -> str:
    return f"{{'source': 'edit', 'description': 'blue', 'params': {{'img_index': {index!r}, 'prompt': '{prompt}'}}}}"


def diffusion(prompt: str) -> str:
    return f"{{'source': 'diffusion', 'description': 'd', 'params': {{'prompt': '{prompt}'}}}}"


TAG_CASES = [
    DIFFUSION,
    SEARCH,
    CODE,
    "{'source': 'code', 'description': 'it's', 'params': {'code': 'x = 1'}}",
    "{'source': 'code' , 'description': 'x', 'params': {'code': 'pass'}}",
    "  {'source': 'code', 'description': 'd', 'params': {'code': 'a = {1: 2}'}}  ",
    "{'source': 'code', 'description': 'd', 'params': {'code': 'print(\"\\\\n\")'}}",
    "['a', 'b']",
    "{'source': 'diffusion', 'description': }",
    "{}",
    "{'source': {'a'}}",
    edit(0),
]

VALIDITY_CASES = [(tag, 1, 0) for tag in TAG_CASES] + [
    (edit(0), 1, 0),
    (edit(1), 1, 0),
    (edit(1), 2, 0),
    (edit(-1), 2, 0),
    (edit(True), 1, 0),
    (edit("0"), 1, 0),
    (edit(2.0), 3, 0),
    (edit(2), 1, 2),
    (edit(3), 1, 2),
    ("{'source': 'edit', 'description': 'd', 'params': {'img_index': 0, 'prompt': 'p', 'extra': 1}}", 1, 0),
    ("{'source': 'diffusion', 'description': 'd', 'params': {'prompt': 'p', 'size': 512}}", 1, 0),
    ("{'source': 'diffusion', 'description': 'd', 'params': {'prompt': 3}}", 1, 0),
    ("{'source': 'diffusion', 'params': {'prompt': 'p'}}", 1, 0),
    ("{'source': 'diffusion', 'description': 1, 'params': {'prompt': 'p'}}", 1, 0),
    ("{'source': 'diffusion', 'description': 'd', 'params': {'prompt': 'p'}, 'size': 1}", 1, 0),
    ("{'source': 'video', 'description': 'd', 'params': {'prompt': 'p'}}", 1, 0),
    ("{'source': 'search', 'description': 'd', 'params': {'prompt': 'p'}}", 1, 0),
    ("{'source': 'search', 'description': 'd', 'params': 'p'}", 1, 0),
]

IMAGE_NUM_CASES = [(count, num) for num in (-1, 0, 99, 1, 2, 3, 4, 6, 7) for count in range(13)]

R_TOOL_CASES = [
    ([], [], []),
    ([], ["code"], ["code"]),
    (["code"], [], []),
    (["code"], ["code"], []),
    (["code"], ["code"], ["code"]),
    (["code", "search"], ["search"], ["search"]),
    (["diffusion", "edit"], ["diffusion", "edit", "code"], ["diffusion"]),
    (["search", "diffusion", "code", "edit"], ["search", "diffusion", "code", "edit"], ["search", "code"]),
    (["video"], [], []),
    (["video"], ["code"], []),
    (["search"], ["diffusion"], ["diffusion"]),
]

# Judge answers; None makes the call fail.
JUDGE_CASES = [
    "Text: 4\nImage: 3",
    "Image Quality: 5\nTask Relevance: 4\nText-Image Relevance: 3",
    "<think>Text: 1 Image Quality: 1</think>Text: 5\nImage: 2\nImage Quality: 4\nTask Relevance: 4\nText-Image Relevance: 4",
    "Text: 10\nImage: -2",
    "no scores here",
    "Image Quality: 2\nText-Image Relevance: 4",
    "Text:4 Image:  5 Image Quality: 3 Task Relevance: 2 Text-Image Relevance: 1",
    "",
    None,
]

CODE_CASES = [
    "plt.plot([1, 2, 3], [4, 5, 6])\nplt.title('line')",
    "```python\nplt.bar(['a', 'b'], [1, 2])\n```",
    "plt.plot([1, 2])\\nplt.title(\\'escaped\\')",
    "df = pd.DataFrame({'a': [1, 2], 'b': [3, 4]})\nsns.barplot(data=df, x='a', y='b')",
    "plt.title('温度')\nplt.plot([1, 2])",
    "x = 1",
    "plt.plot([1, 2]\n",
    "print('hello')\nplt.plot([1, 2])",
    "import sys\nsys.exit(0)",
]

INTERLEAVED_CASES = [
    "Plain text, no tags.",
    f"A cat {_tag(DIFFUSION)} sits.",
    f"Paris {_tag(SEARCH)} and a plot {_tag(CODE)} and art {_tag(diffusion('sunset'))}.",
    f"Broken {_tag(diffusion('raise this'))} and empty {_tag(diffusion('none here'))} and ok {_tag(diffusion('ok'))}.",
    "Bad " + _tag("{'source': }") + " and keys " + _tag("{'source': 'diffusion'}") + ".",
    f"Dog {_tag(diffusion('a dog'))} then blue {_tag(edit(0))}.",
    f"Edit first {_tag(edit(1))} then dog {_tag(diffusion('a dog'))}.",
    f"Failed {_tag(diffusion('none dog'))} then edit {_tag(edit(0))}.",
    f"Chain {_tag(diffusion('a dog'))} {_tag(edit(0))} {_tag(edit(1, 'make it red'))}.",
    f"Out of range {_tag(diffusion('a dog'))} {_tag(edit(5))}.",
    f"String index {_tag(diffusion('a dog'))} {_tag(edit('0'))}.",
    "Many " + " ".join(_tag(diffusion(f"cat {i}")) for i in range(11)) + ".",
    f"Literal <image> and {_tag(diffusion('a fox'))}.",
    "Code none " + _tag("{'source': 'code', 'description': 'c', 'params': {'code': 'none'}}") + ".",
    "Twice " + _tag(diffusion("same")) + " " + _tag(diffusion("same")) + ".",
    "Video " + _tag("{'source': 'video', 'description': 'v', 'params': {'prompt': 'p'}}") + ".",
    f"Unclosed <imgen>{DIFFUSION} and closed {_tag(diffusion('a bird'))}.",
]


def _case(response: str, image_num: int, tools: list[str], llm: str | None, mllm: str | None, **overrides) -> dict:
    extra_info = {"image_num": image_num, "question": "Explain it with pictures.", "split": "train", "tools": tools}
    return {
        "response": response,
        "data_source": overrides.pop("data_source", "interleaved"),
        "extra_info": extra_info | overrides,
        "llm_output": llm,
        "mllm_output": mllm,
    }


_GOOD_LLM = "Text: 5\nImage: 4"
_GOOD_MLLM = "Image Quality: 4\nTask Relevance: 5\nText-Image Relevance: 3"

REWARD_CASES = [
    _case("Just text, as asked.", -1, [], _GOOD_LLM, _GOOD_MLLM),
    _case(f"A cat {_tag(DIFFUSION)} sits.", 1, ["diffusion"], _GOOD_LLM, _GOOD_MLLM),
    _case(f"A cat {_tag(DIFFUSION)} sits.", 1, ["diffusion"], _GOOD_LLM, _GOOD_MLLM, split="test"),
    _case(f"One {_tag(diffusion('a cat'))} of two.", 2, ["diffusion"], _GOOD_LLM, _GOOD_MLLM),
    _case(f"One {_tag(diffusion('a cat'))} of two.", 2, ["diffusion"], _GOOD_LLM, _GOOD_MLLM, split="test"),
    _case("Three " + " ".join(_tag(diffusion(f"c{i}")) for i in range(3)), 1, ["diffusion"], _GOOD_LLM, _GOOD_MLLM),
    _case("None at all.", 99, ["search"], _GOOD_LLM, _GOOD_MLLM),
    _case(f"Free {_tag(SEARCH)}.", 0, ["search"], _GOOD_LLM, _GOOD_MLLM),
    _case(f"Judges fail {_tag(DIFFUSION)}.", 1, ["diffusion"], None, None),
    _case(f"Partial {_tag(DIFFUSION)}.", 1, ["diffusion"], "Text: 3", "Image Quality: 2\nText-Image Relevance: 4"),
    _case("Many " + " ".join(_tag(diffusion(f"c{i}")) for i in range(11)), 11, ["diffusion"], _GOOD_LLM, _GOOD_MLLM),
    _case(_tag(DIFFUSION), 1, ["diffusion"], _GOOD_LLM, _GOOD_MLLM),
    _case(f"<think>plan {_tag(diffusion('hidden'))}</think>Shown {_tag(DIFFUSION)}.", 1, [], _GOOD_LLM, _GOOD_MLLM),
    _case(f"Other source {_tag(DIFFUSION)}.", 1, ["diffusion"], _GOOD_LLM, _GOOD_MLLM, data_source="other"),
    _case(f"Plot {_tag(CODE)}.", 1, ["code"], _GOOD_LLM, _GOOD_MLLM),
    _case(f"Dog {_tag(diffusion('a dog'))} blue {_tag(edit(0))}.", 2, ["diffusion", "edit"], _GOOD_LLM, _GOOD_MLLM),
    _case(f"Failed {_tag(diffusion('none dog'))}.", 1, ["diffusion"], _GOOD_LLM, _GOOD_MLLM),
    _case("Typed <image> with no tag.", 1, ["diffusion"], _GOOD_LLM, _GOOD_MLLM),
    _case(f"Tags fail {_tag(diffusion('raise it'))} {_tag(SEARCH)}.", 2, ["search", "code"], _GOOD_LLM, _GOOD_MLLM),
    _case(f"Zero score {_tag(DIFFUSION)}.", 1, ["diffusion"], _GOOD_LLM, "Image Quality: 0\nTask Relevance: 0"),
]


def label_of(image: Image.Image) -> str:
    return image.info["label"]


class FakeTools:
    """A tool call whose argument holds "raise" raises, one holding "none" returns None, and any other returns an 8x8
    image labelled with the tool and argument; an edit's label names the image it edited."""

    @staticmethod
    def image(label: str) -> Image.Image:
        image = Image.new("RGB", (8, 8), (10, 20, 30))
        image.info["label"] = label
        return image

    def _make(self, tool: str, arg: str, label: str | None = None) -> Image.Image | None:
        if "raise" in arg:
            raise RuntimeError(f"scripted {tool} failure")
        if "none" in arg:
            return None
        return self.image(label or f"{tool}:{arg}")

    def sync(self, tool: str):
        return lambda arg: self._make(tool, arg)

    def sync_edit(self, image: Image.Image, prompt: str) -> Image.Image | None:
        return self._make("edit", prompt, f"edit[{label_of(image)}]:{prompt}")

    async def diffusion(self, prompt: str) -> Image.Image | None:
        return self._make("diffusion", prompt)

    async def search(self, query: str) -> Image.Image | None:
        return self._make("search", query)

    async def code(self, code: str) -> Image.Image | None:
        return self._make("code", code)

    async def edit(self, image: Image.Image, prompt: str) -> Image.Image | None:
        return self.sync_edit(image, prompt)


def mllm_content_summary(content: list[dict]) -> list[list[str]]:
    """The MLLM judge's user turn with each image as a placeholder: what both sides must send, image bytes aside."""
    return [["text", part["text"]] if part["type"] == "text" else ["image"] for part in content]
