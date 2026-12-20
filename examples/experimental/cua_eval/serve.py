"""Serve a base model for upstream eval harnesses: one TP1 SGLang engine per GPU behind sgl-router.

The endpoint is OpenAI-compatible at http://<host>:<port>/v1 with image inputs, native tool calls and
reasoning split out. Thinking is left at the chat template's default (on for Qwen3.8) and switched per
request with `chat_template_kwargs.enable_thinking` or `reasoning_effort: "none"`. Sampling fields a
request leaves unset come from the model's generation_config.json (`--sampling-defaults model`).

    python serve.py --model /scratch/lin4015/models/Qwen3.8-27B --gpus 0,1,2,3,4,5,6,7 --port 24100
"""

import argparse
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path


def engine_command(args, port: int) -> list[str]:
    return [
        sys.executable, "-m", "sglang.launch_server",
        "--model-path", args.model, "--served-model-name", args.served_name,
        "--host", "0.0.0.0", "--port", str(port), "--tp-size", "1",
        "--mem-fraction-static", str(args.mem_fraction), "--context-length", str(args.context_length),
        "--tool-call-parser", args.tool_call_parser, "--reasoning-parser", args.reasoning_parser,
        "--sampling-defaults", "model", "--enable-metrics",
        *args.engine_arg,
    ]  # fmt: skip


def router_command(args, worker_urls: list[str]) -> list[str]:
    # cache_aware keeps a text episode on one engine for prefix reuse; its default balance thresholds (a gap of 64
    # requests) let episodes sharing a system prompt pile onto one engine, so balancing starts at a gap of 1.
    return [
        sys.executable, "-m", "sglang_router.launch_router",
        "--host", "0.0.0.0", "--port", str(args.port), "--policy", args.router_policy,
        "--balance-abs-threshold", "1", "--balance-rel-threshold", "1.0",
        "--worker-urls", *worker_urls,
        "--request-timeout-secs", "3600", "--max-payload-size", str(512 * 1024 * 1024),
        # The metrics port defaults to 29000 for every router, so a second serve on the host would fail to bind it.
        "--prometheus-port", str(args.port + len(worker_urls) + 1),
    ]  # fmt: skip


def _wait_ready(url: str, procs: list[subprocess.Popen], log_dir: Path) -> None:
    while True:
        for proc in procs:
            if proc.poll() is not None:
                raise SystemExit(f"{proc.args[2]} exited with {proc.returncode}; see {log_dir}")
        try:
            with urllib.request.urlopen(url, timeout=5):
                return
        except OSError:
            time.sleep(5)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="local copy of the HF checkpoint")
    parser.add_argument("--served-name", default="qwen3.8-27b")
    parser.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    parser.add_argument("--port", type=int, default=24100, help="router port; engines take the next ports")
    parser.add_argument("--context-length", type=int, default=131072)
    parser.add_argument("--mem-fraction", type=float, default=0.85)
    parser.add_argument("--tool-call-parser", default="qwen3_coder")
    parser.add_argument("--reasoning-parser", default="qwen3")
    parser.add_argument("--router-policy", default="cache_aware", help="sglang_router --policy")
    parser.add_argument("--engine-arg", action="append", default=[], help="extra sglang.launch_server arg; repeatable")
    parser.add_argument("--log-dir", type=Path, default=Path("logs"))
    args = parser.parse_args()
    # SIGTERM would otherwise end the process without the finally below, leaving the engines holding their GPUs.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))

    args.log_dir.mkdir(parents=True, exist_ok=True)
    procs: list[subprocess.Popen] = []
    try:
        worker_urls = []
        for index, gpu in enumerate(args.gpus.split(",")):
            port = args.port + 1 + index
            procs.append(
                subprocess.Popen(
                    engine_command(args, port),
                    env={**os.environ, "CUDA_VISIBLE_DEVICES": gpu},
                    stdout=open(args.log_dir / f"engine-{index}.log", "w"),
                    stderr=subprocess.STDOUT,
                )
            )
            worker_urls.append(f"http://127.0.0.1:{port}")
        for url in worker_urls:
            _wait_ready(f"{url}/health", procs, args.log_dir)
            print(f"ready: {url}", flush=True)
        procs.append(
            subprocess.Popen(
                router_command(args, worker_urls),
                stdout=open(args.log_dir / "router.log", "w"),
                stderr=subprocess.STDOUT,
            )
        )
        _wait_ready(f"http://127.0.0.1:{args.port}/v1/models", procs, args.log_dir)
        print(f"serving {args.served_name} at http://0.0.0.0:{args.port}/v1", flush=True)
        while all(proc.poll() is None for proc in procs):
            time.sleep(10)
        raise SystemExit(f"a server process exited; see {args.log_dir}")
    finally:
        for proc in procs:
            proc.terminate()


if __name__ == "__main__":
    main()
