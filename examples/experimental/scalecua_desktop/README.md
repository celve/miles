# ScaleCUA desktop on AgentENV

An AgentENV sandbox template that stands in for OSWorld's KVM VM in [ScaleCUA](https://github.com/THUDM/SCALE-CUA)'s online RL, so its tasks run on the shared sandbox service instead of bare-metal KVM. It is the container desktop [LIN-3727](https://github.com/softlash/LIN-3727/blob/main/plans/experiment.md) checked against the VM: on ScaleCUA's 178 authors-verified RL task files it gave the same setup and judge result on all 176 the VM runs cleanly, 35 of them driving Chrome over DevTools, and full credit on the 5 hand-solved tasks the VM scores 1.0.

## What the template holds

LIN-2125's `cuagym-desktop` (Ubuntu 22.04 with OSWorld's app versions and settings, XFCE on Xvfb `:0`, the checkers' Python packages) with ScaleCUA's guest server on `:5000`, and the fixes LIN-3727 needed:

| LIN-3727 fix | Here |
| --- | --- |
| Chrome 130.0.6723.58 copied from the VM image | The same tar (SHA-256 `ca23dece…cbe6d`), copied out of OSWorld's `Ubuntu.qcow2` by `extract_vm_files.py` and installed by `build_template.py`. Chrome 136+ refuses DevTools on the default profile, and Google no longer serves 130. |
| A seccomp profile letting Chrome's sandbox run | Not needed: AgentENV runs each sandbox as a Firecracker VM with no seccomp filter on namespaces. The smoke checks `chrome://sandbox` reads "adequately sandboxed". |
| Hostname `user-virtual-machine` | Set by the start script. |
| GNOME `toolkit-accessibility=true` | A dconf system default, so Chrome publishes its address bar to the judges' accessibility-tree getters. |

## Build

1. On a Linux host with `sudo` and `qemu-utils`, get the VM's files once:

   ```bash
   curl -fLO https://huggingface.co/datasets/xlangai/ubuntu_osworld/resolve/main/Ubuntu.qcow2.zip && unzip Ubuntu.qcow2.zip
   python examples/experimental/scalecua_desktop/extract_vm_files.py Ubuntu.qcow2 vm-files
   ```

2. On a machine on the tailnet, with the AgentENV key as the `sandbox-service` playbook describes:

   ```bash
   export E2B_API_URL=https://sandbox-service-control-plane.tail134ba0.ts.net E2B_SANDBOX_URL=http://sandbox-service-control-plane
   python -m examples.experimental.scalecua_desktop.build_template vm-files
   ```

   It prints the template's name, `scalecua-desktop-home-<digest>`. The build has two steps, because AgentENV builds cannot `COPY` and the VM's files are too large to inline: a Dockerfile template `scalecua-desktop-files-<digest>`, then a sandbox of it that receives the VM's Chrome and home directory, starts the desktop and is snapshotted under the final name. It refuses VM files whose SHA-256 differs from the verified ones. Sandboxes created from it resume that running desktop. The digests cover this directory's inputs (the Dockerfile, its files, the install and start scripts, the resources and the VM files' hashes), so rerunning on an unchanged tree reuses both and a change to any of them builds new ones. What the Dockerfile fetches at build time (the `ubuntu:22.04` base, apt packages, the Chrome deb it then replaces) is not pinned, so a new build of a changed tree can pick up newer upstream bytes.

## Use

```python
from e2b import Sandbox
from examples.experimental.scalecua_desktop.bridge import SandboxBridge

sbx = Sandbox.create("scalecua-desktop-home-<digest>", timeout=3600)
with SandboxBridge(sbx) as bridge:
    vm_ip = bridge.vm_ip   # "127.0.0.1:<server>:<chromium>:5900:<vlc>", what ScaleCUA's provider returns
    ...                    # ScaleCUA's desktop_env controllers, setup and judges, unchanged
sbx.kill()
```

ScaleCUA's controllers dial one address at several ports with plain HTTP and Playwright. AgentENV's gateway serves each port on its own host name, wants the sandbox's traffic token on every request, and rewrites the `Host` header, which breaks Chrome's DevTools URLs. So the template runs websockify on `15000`, `19222` and `18080` for the guest server, Chrome's DevTools port and VLC, and `SandboxBridge` tunnels raw TCP to them over WebSockets from local ports.

## Smoke test

```bash
hf download extreme1228/ScaleCUA --repo-type dataset --revision ca4266e614883a8bed5b8e9caf4f0fcbccb6a023 --include 'osworld/*' --local-dir scalecua-data
python -m examples.experimental.scalecua_desktop.smoke --template scalecua-desktop-home-<digest> \
    --scalecua <SCALE-CUA checkout at 3929e2f> --dataset scalecua-data --out smoke-out
```

The host needs SCALE-CUA's `osworld_eval/requirements.txt` and `e2b`. The smoke first checks a fresh sandbox (no build leftovers, hostname, Chrome's version and sandbox, the active-URL judge reading the address bar, and 40 reads of a 20 MB file through the bridge arriving whole). Then it runs seven tasks through SCALE-CUA's own `desktop_env` and ScaleCUA's released judges: the hostname task, two tabs read over DevTools, Chrome's Do Not Track preference, a gsettings change and a file count, each with a hand solution, plus two untouched tasks whose setup drives Chrome over DevTools. It passes when every check holds and every score equals LIN-3727's VM score.

## How it compares with the VM

On ScaleCUA's 178 authors-verified RL task files, run untouched through the same harness as LIN-3727 and read against LIN-3727's VM rows by its rule ([LIN-3736](https://github.com/softlash/LIN-3736/blob/main/plans/package-template.md)):

| | VM home (default) | `--no-vm-home` |
| --- | --- | --- |
| Same setup and score as the VM, of the 176 the VM runs cleanly | 173, and the other 3 on rerun | 174, and the other 2 on rerun |
| … of the 35 that drive Chrome over DevTools | 34, and the other 1 on rerun | 35 |
| Hand-solved tasks the VM scores 1.0, scored 1.0 | 5 of 5 | 5 of 5 |
| Judge inputs (every getter's result) identical to the VM's | 153 | 136 |

The five that disagreed on the first pass each lost a setup step to a guest-server request that timed out (a 10 s screenshot read) or dropped, while the run kept 16 desktops busy on the shared service, and each matched the VM when rerun.

The VM home is the VM's `/home/user` without its baked guest server, whose `/run_bash_script` is broken, and without caches and shell history. It is the default because judges that read prior app state (Chrome bookmarks, `vlcrc`, Thunderbird and VS Code files) then see what they see on the VM. Of the 23 that still differ, 8 are judges whose getter goes through the VM's broken `/run_bash_script`, 4 read a live page or the accessibility tree, and 11 read app files or state (Thunderbird and Impress files, GIMP images, the dark-mode setting) that this XFCE desktop and the VM's GNOME produce differently. None changes an untouched score.

## Limits
- The bridge does not reconnect a dropped WebSocket; the connection it carried fails, as a dropped TCP connection would.
