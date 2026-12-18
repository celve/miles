# OSWorld-Verified and OSWorld-MCP on AgentENV

Runs upstream [OSWorld](https://github.com/xlang-ai/OSWorld)'s own harness and agents, and [OSWorld-MCP](https://github.com/X-PLUG/OSWorld-MCP)'s, against desktops served as AgentENV (E2B-compatible) sandboxes instead of local KVM VMs. No OSWorld file is changed: an `agentenv` `DesktopEnv` provider is registered at runtime.

| File | What it does |
|---|---|
| [`template.py`](template.py) | Builds the desktop template from trycua's `bench-osworld:verified` rootfs (the official `Ubuntu.qcow2` userland); `--mcp-dir` adds OSWorld-MCP's in-guest tool stack. |
| [`bridge.py`](bridge.py) | Raw TCP tunnel to the guest's server, Chrome DevTools and VLC ports through websockify in the sandbox. |
| [`provider.py`](provider.py) | The `agentenv` provider: one fresh sandbox per task, as upstream's docker provider gives one fresh VM. |
| [`census.py`](census.py) | Runs every task's setup and evaluator with no agent, untouched and after a scripted solve, on any provider. |
| [`run_qwen.py`](run_qwen.py) | Starts upstream's `run_multienv_qwen.py` with the provider, thinking passed to SGLang, and per-call token usage. |
| [`guest/pyxcursor.py`](guest/pyxcursor.py) | Upstream's fixed guest `pyxcursor.py`, installed over the image's leaking one. |
| [`run_mcp.py`](run_mcp.py) | Merges OSWorld-MCP into an upstream tree and starts its `run_multienv_e2e.py` the same way. |
| [`rl_template.py`](rl_template.py) | The same desktop plus the Python packages the two pools' reward scripts import; the stock guest has no `openpyxl`, `python-docx`, `python-pptx`, `odfpy`, `pymupdf`, `pandas`, `opencv`, `scikit-image` or `gimpformats`. |
| [`rl_pools.py`](rl_pools.py) | Materializes CUA-Gym and HybridCUA RL bundles as OSWorld examples, so the same harness and agent run them; registers the `cua_rl_reward` metric that scores each pool's own `reward.py` in the guest. |

Each module's docstring has its invocation and environment variables. In order:

1. Point the `e2b` SDK at the AgentENV server (`E2B_API_URL`, `E2B_SANDBOX_URL`, `E2B_API_KEY` or `E2B_API_KEY_FILE`) and build the template once: `python -m examples.experimental.cua_eval.osworld.template`.
2. From an upstream OSWorld checkout, with it and the miles root on `PYTHONPATH`, check the tasks with `census.py`, then run the model with `run_qwen.py --provider_name agentenv`.
3. For OSWorld-MCP, build the template with `--mcp-dir`, run `run_mcp.py prepare`, then `run_mcp.py run` from the merged tree.

What differs from upstream's docker provider and runners:

- The guest has no systemd. trycua's supervisord starts the desktop, and upstream's recording updater, which installs through `systemd-run`, is turned off (`OSWORLD_RECORDING_UPDATE=off`). The one task that needs systemd (`b6781586`, `timedatectl`) cannot run here.
- The image's guest server predates upstream's X connection leak fix ([xlang-ai/OSWorld#500](https://github.com/xlang-ai/OSWorld/pull/500), `8253399d`): each `/screenshot` leaks one X client until Xorg refuses new ones at about 230 screenshots, the server dies with a 500 and supervisord restarts it, and the runner gets no screenshot. The template installs upstream's fixed `pyxcursor.py` ([`guest/pyxcursor.py`](guest/pyxcursor.py), byte-identical to OSWorld `824274da`) over the image's; `main.py` is unchanged.
- trycua's image sets `LANG=en_US.UTF-8` for every program, while the official VM's sessions take its `/etc/default/locale`, `en_HK.UTF-8`. The start script loads that file before trycua's entrypoint, so units, paper size and LibreOffice's defaults match the VM.
- `bridge.py` retries a WebSocket upgrade the gateway never answers (3 tries of 10 s); no byte has reached the guest by then.
- `revert_to_snapshot` replaces the sandbox rather than reverting a VM, so every task starts from the template's boot snapshot.
- The desktop is 4 vCPU and 8 GiB, against the docker provider's 4 vCPU and 4 GiB. VNC (8006) is not bridged.
- Egress is the sandbox's own. Upstream's proxy for the tasks marked `proxy: true` is a paid service; runs here pass `--no-enable_proxy`.
- `provider.install()` raises the docker provider's create-lock timeout to 600 s, so a census can start 32 or more KVM VMs at once.
- Thinking reaches SGLang as `chat_template_kwargs.enable_thinking`. Upstream sends it only to DashScope, and Qwen3.x templates default to thinking on.
- OSWorld-MCP's client starts its filesystem and git servers with unpinned `npx -y` and `uvx`, as upstream does, so the tool inventory drifts. Its shipped `tool_list.txt`, which its TIR metric counts against, already names 35 tools under names the current server no longer uses. Record the live inventory beside the scores.
