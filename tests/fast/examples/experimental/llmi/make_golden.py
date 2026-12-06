"""Write ``golden.json``: what LLM-I's own reward code returns on the fixtures ``test_golden.py`` replays on the port.

It imports LLM-I's modules from a checkout at a20e409 (https://github.com/ByteDance-BandAI/LLM-I) by path, with
stand-ins for what they import but these fixtures never reach (veRL's package, torch, the BytePlus and OpenAI SDKs).
The judges answer from a script at the client LLM-I calls, and the tools from ``fixtures.FakeTools``' rules. The code
tool's code is not run here: its 10 s timeout makes the outcome depend on the host's load.

  uv run --no-project --with pillow --with requests python tests/fast/examples/experimental/llmi/make_golden.py \\
      /path/to/LLM-I
"""

import ast
import concurrent.futures
import hashlib
import importlib.util
import json
import re
import sys
import types
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from fixtures import (  # noqa: E402
    CODE_CASES,
    IMAGE_NUM_CASES,
    INTERLEAVED_CASES,
    JUDGE_CASES,
    R_TOOL_CASES,
    REWARD_CASES,
    TAG_CASES,
    VALIDITY_CASES,
    FakeTools,
    label_of,
    mllm_content_summary,
)


def _stub(name: str, **attrs) -> types.ModuleType:
    module = types.ModuleType(name)
    module.__path__ = []
    module.__dict__.update(attrs)
    sys.modules[name] = module
    return module


def _load(name: str, path: Path) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_llmi(root: Path) -> types.SimpleNamespace:
    class _Unused:
        def __init__(self, *args, **kwargs) -> None:
            pass

    _stub("torch", Tensor=object)
    _stub("volcenginesdkarkruntime", Ark=_Unused)
    _stub("openai", OpenAI=_Unused, DefaultHttpxClient=_Unused, BadRequestError=Exception, RateLimitError=Exception)
    _stub("verl", DataProto=object)
    for package in ("verl.utils", "verl.utils.reward_score", "verl.workers"):
        _stub(package)
    _stub("verl.workers.reward_manager", register=lambda name: (lambda cls: cls))
    judge_client = _load("verl.utils.reward_score.judge_client", root / "verl/utils/reward_score/judge_client.py")
    llmi_rm = _load("verl.utils.reward_score.llmi_rm", root / "verl/utils/reward_score/llmi_rm.py")
    sys.path.insert(0, str(root))
    interleaved_gen = _load("imageutils.interleaved_gen", root / "imageutils/interleaved_gen.py")
    code_exec = _load("imageutils.code_exec", root / "imageutils/code_exec.py")
    manager = _load("verl.workers.reward_manager.llmi", root / "verl/workers/reward_manager/llmi.py")
    return types.SimpleNamespace(
        judge_client=judge_client,
        llmi_rm=llmi_rm,
        interleaved_gen=interleaved_gen,
        code_exec=code_exec,
        manager=manager,
    )


class _ScriptedOpenAI:
    """Stands in for the OpenAI client inside LLM-I's judge clients: answers ``output``, or raises when it is None."""

    def __init__(self, output: str | None) -> None:
        self.output = output
        self.requests: list[dict] = []
        self.chat = types.SimpleNamespace(completions=types.SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.requests.append(kwargs)
        if self.output is None:
            raise ConnectionError("scripted judge failure")
        message = types.SimpleNamespace(content=self.output)
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=message)])


def _judge(llmi, kind: str, output: str | None):
    root = Path(llmi.judge_client.__file__).parents[3]
    cls = llmi.judge_client.LLMJudgeClient if kind == "llm" else llmi.judge_client.MLLMJudgeClient
    client = cls.__new__(cls)
    client.client = _ScriptedOpenAI(output)
    client.model_name = "judge"
    client.max_pixels = 28 * 28 * 1000
    client._system_prompt(str(root / f"system_prompts/training/{kind}judge.txt"))
    return client


def _generator(llmi):
    tools = FakeTools()
    generator = llmi.interleaved_gen.InterleavedGenerator.__new__(llmi.interleaved_gen.InterleavedGenerator)
    generator.diffusion_client = types.SimpleNamespace(get_pil_image=tools.sync("diffusion"))
    generator.search_client = types.SimpleNamespace(get_pil_image=tools.sync("search"))
    generator.edit_client = types.SimpleNamespace(edit_image=tools.sync_edit)
    llmi.interleaved_gen.codeexec = lambda code: (tools.sync("code")(code), "")
    return generator


def _code_constants(code_exec_path: Path) -> dict[str, str]:
    function = next(
        node for node in ast.parse(code_exec_path.read_text()).body if getattr(node, "name", "") == "codeexec"
    )
    return {
        target.id: node.value.value
        for node in function.body
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant)
        for target in node.targets
    }


def _reward(llmi, case: dict) -> dict:
    """One response through LLM-I's reward manager: tools, compute_score with scripted judges, composition."""
    mgr = llmi.manager.LLMIRewardManager.__new__(llmi.manager.LLMIRewardManager)
    mgr.llm_text_factor, mgr.llm_image_factor = 1.4, 0.6
    mgr.mllm_quality_factor = mgr.mllm_ti_factor = mgr.mllm_tq_factor = 1.0
    mgr.llm_factor, mgr.mllm_factor, mgr.img_num_factor = 0.5, 0.3, 0.2
    mgr.num_examine = 0
    llm, mllm = _judge(llmi, "llm", case["llm_output"]), _judge(llmi, "mllm", case["mllm_output"])
    llmi.llmi_rm.LLM_JUDGE_CLIENT, llmi.llmi_rm.MLLM_JUDGE_CLIENT = llm, mllm

    response = case["response"]
    if "<think>" in response:
        response = re.sub(r"<think>.*?</think>", "", response, flags=re.DOTALL)
    vlm_text, images, stats = _generator(llmi).interleaved_generation_concurrent(response, multimodal_inputs=None)
    future = concurrent.futures.Future()
    try:
        future.set_result(
            llmi.llmi_rm.compute_score(
                solution_str=response,
                image_num=case["extra_info"]["image_num"],
                data_source=case["data_source"],
                vlm_response_str=vlm_text,
                pil_img_list=images,
                mm_input_len=0,
                tool_stats=stats,
                extra_info=case["extra_info"],
            )
        )
    except Exception as e:
        future.set_exception(e)
    reward_tensor = [[0.0]]
    extra = mgr._init_reward_extra_info(1)
    info = {
        "index": 0,
        "data_source": case["data_source"],
        "valid_response_length": 1,
        "stats": stats,
        "vlm_response_str": vlm_text,
        "prompt_str": "",
        "response_str": response,
    }
    mgr._process_score_results({future: info}, reward_tensor, extra, {})
    return {
        "reward": reward_tensor[0][0],
        "extra": {key: values[0] for key, values in extra.items()},
        "llm_messages": [_without_system_prompt(r["messages"]) for r in llm.client.requests],
        "mllm_content": [mllm_content_summary(r["messages"][1]["content"]) for r in mllm.client.requests],
        "mllm_system": [_sha256(r["messages"][0]["content"]) for r in mllm.client.requests],
    }


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _without_system_prompt(messages: list[dict]) -> list[dict]:
    return [m | {"content": _sha256(m["content"])} if m["role"] == "system" else m for m in messages]


def main() -> None:
    root = Path(sys.argv[1]).resolve()
    llmi = load_llmi(root)
    rm = llmi.llmi_rm
    golden = {"llmi_commit": "a20e409"}
    golden["parse_image_tag"] = [[tag, repr(rm.parse_image_tag(tag))] for tag in TAG_CASES]
    golden["is_image_valid"] = [[tag, n, m, rm.is_image_valid(tag, n, m)] for tag, n, m in VALIDITY_CASES]
    golden["image_num_score"] = [
        [count, num, rm.image_num_score("<image>" * count, num), rm.image_num_score_eval("<image>" * count, num)]
        for count, num in IMAGE_NUM_CASES
    ]
    golden["r_tool"] = [
        [req, att, suc, rm.calculate_r_tool(set(req), set(att), set(suc))] for req, att, suc in R_TOOL_CASES
    ]
    golden["llm_judge"] = [[out, list(_judge(llmi, "llm", out).verify("answer", "question"))] for out in JUDGE_CASES]
    image = FakeTools().image("x")
    golden["mllm_judge"] = [
        [out, n, list(_judge(llmi, "mllm", out).verify("answer", "question", [image] * n))]
        for out in JUDGE_CASES
        for n in (0, 1)
    ]
    golden["code_constants"] = _code_constants(root / "imageutils/code_exec.py")
    golden["sanitize_code"] = [[code, llmi.code_exec.sanitize_code(code)] for code in CODE_CASES]
    golden["interleaved"] = []
    for response in INTERLEAVED_CASES:
        text, images, stats = _generator(llmi).interleaved_generation_concurrent(response, multimodal_inputs=None)
        golden["interleaved"].append(
            {"response": response, "processed": text, "labels": [label_of(i) for i in images], "stats": stats}
        )
    golden["rewards"] = [case | _reward(llmi, case) for case in REWARD_CASES]
    (HERE / "golden.json").write_text(json.dumps(golden, indent=1, ensure_ascii=False) + "\n")
    print(f"wrote {HERE / 'golden.json'}")


if __name__ == "__main__":
    main()
