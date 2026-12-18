# OSWorld 2.1 on AgentENV

Runs upstream [OSWorld-V2](https://github.com/xlang-ai/OSWorld-V2)'s own harness and agent at tag `osworld-v2.1` against desktops served as AgentENV (E2B-compatible) sandboxes instead of local Docker containers. No OSWorld file is changed: an `agentenv` `DesktopEnv` provider is registered at runtime.

| File | What it does |
|---|---|
| [`template.py`](template.py) | Builds the desktop template from the release manifest's own runtime image and VM image: `happysixd/osworld-docker` with `osworld-v2-ubuntu-x86.qcow2` at `/System.qcow2`. |
| [`bridge.py`](bridge.py) | Raw TCP tunnel to the guest's server, Chrome DevTools and VLC ports through websockify in the sandbox. |
| [`provider.py`](provider.py) | The `agentenv` provider: one fresh sandbox per task, as upstream's docker provider gives one fresh container. |
| [`run_qwen.py`](run_qwen.py) | Starts upstream's `scripts/python/run_multienv_qwen.py` with the provider, thinking passed in the form SGLang honours, and per-call token usage. |

In order:

1. Point the `e2b` SDK at the AgentENV server (`E2B_API_URL`, `E2B_SANDBOX_URL`, `E2B_API_KEY` or `E2B_API_KEY_FILE`) and build the template once: `python -m examples.experimental.cua_eval.osworld_v2.template`.
2. From an OSWorld-V2 checkout at tag `osworld-v2.1`, with it and the miles root on `PYTHONPATH`, run `run_qwen.py --provider_name agentenv`. Each module's docstring has its invocation and environment variables.

## Why the VM runs in a sandbox the way it does

Upstream's docker provider runs `happysixd/osworld-docker` — stock [`qemus/qemu-docker`](https://github.com/qemus/qemu-docker) — with the release's qcow2 bind-mounted read-only at `/System.qcow2`, `cap_add NET_ADMIN`, `/dev/kvm`, and ports 5000, 9222, 8080 and 8006 published. An AgentENV sandbox is not a Docker host, so the template is built **from that same image** and the image's own entrypoint runs QEMU inside the sandbox. `/run/install.sh` finds `/System.qcow2`, creates `/boot.qcow2` as a copy-on-write overlay on it and boots that, so the base image stays untouched exactly as the read-only bind mount makes it.

What that costs, measured in a sandbox built from the image:

- **The sandbox kernel (`6.18.0-agentenv-nestedvirt`) has `/dev/kvm` but no TUN driver.** `mknod /dev/net/tun c 10 200` succeeds and the device then fails to open (`ip tuntap add` → `open: No such device`), so `network.sh`'s bridge, dnsmasq and iptables DNAT path cannot work. `vm.sh` therefore sets `NETWORK=user`, which selects QEMU's user-mode (slirp) networking, and `USER_PORTS=5000,9222,8080`, which `getUserPorts` turns into one `hostfwd` per port. Outbound from the guest works; ICMP does not.
- **`/storage` is created by hand.** The image declares `VOLUME [/storage]`, which Docker creates for it and a sandbox does not; without it `reset.sh` stops at `ERROR: Storage folder (/storage) not found!` before QEMU starts.
- **`ALLOCATE=N`.** `createDisk` otherwise refuses a data disk larger than the free space on the sandbox root, which the four tasks asking for 80–100 GB would trip. The disk is sparse qcow2 either way.
- **The desktop is 4 vCPU and 8 GiB**, against the docker provider's `CPU_CORES=4` and `RAM_SIZE=4G` inside a container of whatever size the host gives it.
- **`revert_to_snapshot` replaces the sandbox** rather than reverting a VM, so every task starts from the template.
- **VNC (8006) is not bridged**, and nothing reads it.

`DISK_SIZE` behaves as it does upstream, which is worth stating because it is easy to misread: it sizes a **second** disk at `$STORAGE`, not the guest's root, and `DockerProvider.finalize_volume` calls `expand_guest_volume` without `expected_size_gb`, so no size is verified. This provider does the same, so a `volume_size` task is no more and no less satisfied here than on the docker provider.
