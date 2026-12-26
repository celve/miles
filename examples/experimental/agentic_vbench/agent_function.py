"""Miles agent function and reward hook for isolated multimodal AgenticVBench v1 Harbor trials."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
HARBOR_DIR = HERE.parent / "harbor"
if str(HARBOR_DIR) not in sys.path:
    sys.path.insert(0, str(HARBOR_DIR))

import harbor_agent_function as haf  # noqa: E402
from build_template import default_template_name, install_macos_system_dns  # noqa: E402
from session_bridge import local_session_url  # noqa: E402

from miles.rollout.agentic.agent_function import InfraAbort  # noqa: E402
from miles.rollout.agentic.session import openai_session_url  # noqa: E402

logger = logging.getLogger(__name__)

WORKER_ENV = ("HARBOR_*", "AGENT_*", "VBENCH_*", "E2B_*")
AGENT_NAME = "agentic-vbench"
AGENT_IMPORT_PATH = "agent:AgenticVBenchAgent"
CLAUDE_AGENT_NAME = "claude-code"
CLAUDE_IMPORT_PATH = "claude_agent:ClaudeCodeVBenchAgent"
# One history per episode and no calls but the policy's turns: no compaction, memory or background tasks.
CLAUDE_ENV = {
    "API_TIMEOUT_MS": "900000",
    # A `cd` would add a mid-conversation system note, which Qwen's template folds into the leading prompt,
    # so every later turn would start a new session branch.
    "CLAUDE_BASH_MAINTAIN_PROJECT_WORKING_DIR": "1",
    "CLAUDE_CODE_ATTRIBUTION_HEADER": "0",
    "CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1",
    "CLAUDE_CODE_DISABLE_BACKGROUND_TASKS": "1",
    "CLAUDE_CODE_DISABLE_NONSTREAMING_FALLBACK": "1",
    "CLAUDE_CODE_MAX_RETRIES": "3",
    "DISABLE_AUTO_COMPACT": "1",
    "DISABLE_COMPACT": "1",
}
VERIFIER_IMPORT_PATH = "verifier:IsolatedAgentEnvVerifier"
_API_KEY = "dummy"
_INFRA_EXCEPTIONS = frozenset(
    {
        "VerifierInfraError",
        "ModelServiceError",
        "SandboxUnreachableException",
        "SandboxNotFoundException",
        "TimeoutException",
        "ReadTimeout",
        "ConnectError",
        "ConnectTimeout",
        "RemoteProtocolError",
    }
)


def _bool_env(var: str, default: bool) -> bool:
    raw = os.getenv(var)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in ("1", "true", "t", "yes")


@dataclass(frozen=True)
class Settings:
    cache_dir: Path
    template_id: str
    max_turns: int
    max_images: int
    vision_enabled: bool
    image_role: str
    verifier_timeout_sec: int
    whisper_url: str = ""
    kimi_url: str = ""
    template_map: dict[str, str] | None = None

    @classmethod
    def from_env(cls) -> Settings:
        raw_cache = os.getenv("VBENCH_CACHE_DIR", "").strip()
        if not raw_cache:
            raise ValueError("Set VBENCH_CACHE_DIR to the local media/golden cache produced by prepare.py")
        template_id = os.getenv("VBENCH_TEMPLATE_ID", "").strip() or default_template_name()
        max_turns = haf._env_int("HARBOR_AGENT_MAX_ITERATIONS") or 45
        max_images = int(os.getenv("VBENCH_MAX_IMAGES", "16"))
        vision_enabled = _bool_env("VBENCH_VISION_ENABLED", True)
        image_role = os.getenv("VBENCH_IMAGE_ROLE", "tool").strip() or "tool"
        if image_role not in ("tool", "user"):
            raise ValueError(f"VBENCH_IMAGE_ROLE must be 'tool' or 'user', got {image_role!r}")
        verifier_timeout = int(os.getenv("HARBOR_VERIFIER_TIMEOUT_SEC", "1800"))
        whisper_url = os.getenv("VBENCH_WHISPER_URL", "").strip()
        kimi_url = os.getenv("VBENCH_KIMI_URL", "").strip()
        map_file = os.getenv("VBENCH_TEMPLATE_MAP_FILE", "").strip()
        template_map = json.loads(Path(map_file).read_text(encoding="utf-8")) if map_file else {}
        return cls(
            cache_dir=Path(raw_cache),
            template_id=template_id,
            max_turns=max_turns,
            max_images=max_images,
            vision_enabled=vision_enabled,
            image_role=image_role,
            verifier_timeout_sec=verifier_timeout,
            whisper_url=whisper_url,
            kimi_url=kimi_url,
            template_map=template_map,
        )


def resolve_template_id(metadata: dict[str, Any], settings: Settings) -> str:
    explicit = str(metadata.get("template_id") or "").strip()
    if explicit:
        return explicit
    tmap = settings.template_map or {}
    for key in (str(metadata.get("instance_id") or ""), str(metadata.get("base_task_id") or "")):
        if key and key in tmap:
            return str(tmap[key])
    return settings.template_id


def build_trial_config(
    metadata: dict[str, Any],
    session_url: str,
    request_kwargs: dict[str, Any],
    settings: Settings,
):
    from harbor.models.trial.config import VerifierConfig

    instance_id = str(metadata.get("instance_id") or "")
    if not instance_id:
        raise ValueError("Sample metadata must carry `instance_id`")
    base_task_id = str(metadata.get("base_task_id") or instance_id)
    family = str(metadata.get("family") or "")
    clip_perm = metadata.get("clip_perm") or {}
    source_sha256 = str(metadata.get("source_sha256") or "")
    template_id = resolve_template_id(metadata, settings)

    materials_tar: Path | None = None
    if family != "repurpose":
        materials_tar = settings.cache_dir / "materials_tar" / f"{base_task_id}.tar"
        if not materials_tar.is_file():
            raise FileNotFoundError(f"Missing cached materials tar for {base_task_id}: {materials_tar}")

    if metadata.get("agent_name") == CLAUDE_AGENT_NAME:
        base, agent = _claude_agent_config(
            metadata,
            session_url,
            request_kwargs,
            materials_tar,
            settings=settings,
            base_task_id=base_task_id,
            family=family,
            clip_perm=clip_perm,
        )
    else:
        assert materials_tar is not None
        base, agent = _tool_loop_agent_config(metadata, session_url, request_kwargs, settings, materials_tar)
    env_kwargs = dict(base.environment.kwargs)
    env_kwargs["prebuilt_template_id"] = template_id

    verifier = VerifierConfig(
        import_path=VERIFIER_IMPORT_PATH,
        override_timeout_sec=float(settings.verifier_timeout_sec),
        kwargs={
            "cache_dir": str(settings.cache_dir),
            "template_id": template_id,
            "verifier_timeout_sec": settings.verifier_timeout_sec,
            "base_task_id": base_task_id,
            "family": family,
            "clip_perm": clip_perm,
            "source_sha256": source_sha256,
            "whisper_url": settings.whisper_url,
            "kimi_url": settings.kimi_url,
        },
    )
    env = base.environment.model_copy(update={"kwargs": env_kwargs})
    # Pin multipliers to 1.0 so Harbor enforces the declared 1800s Repurpose / 3600s other / 1800s verifier caps verbatim.
    return base.model_copy(
        update={
            "agent": agent,
            "verifier": verifier,
            "environment": env,
            "agent_timeout_multiplier": 1.0,
            "verifier_timeout_multiplier": 1.0,
        }
    )


def _claude_agent_config(
    metadata: dict[str, Any],
    session_url: str,
    request_kwargs: dict[str, Any],
    materials_tar: Path | None,
    *,
    settings: Settings,
    base_task_id: str = "",
    family: str = "",
    clip_perm: dict[str, str] | None = None,
):
    from harbor.models.trial.config import AgentConfig

    # The CLI calls the bridge inside its sandbox; the bridge forwards to the session from this host.
    base = haf.build_trial_config(metadata, local_session_url(session_url), request_kwargs)
    timeout_sec = base.agent.override_timeout_sec
    if family == "repurpose":
        # Repurpose enforces the benchmark's 30-minute cap regardless of the 1-hour default on other families.
        timeout_sec = min(float(timeout_sec), 1800.0) if timeout_sec else 1800.0
    return base, AgentConfig(
        import_path=CLAUDE_IMPORT_PATH,
        model_name=base.agent.model_name,
        override_timeout_sec=timeout_sec,
        env={**base.agent.env, **CLAUDE_ENV},
        kwargs={
            **base.agent.kwargs,
            "skip_install": True,
            "task_id": str(metadata["instance_id"]),
            "base_task_id": base_task_id or str(metadata["instance_id"]),
            "family": family,
            "clip_perm_json": json.dumps(clip_perm, sort_keys=True) if clip_perm else "",
            "materials_tar_path": str(materials_tar) if materials_tar is not None else "",
            "session_url": session_url.removesuffix("/v1"),
            "whisper_url": settings.whisper_url,
        },
    )


def _tool_loop_agent_config(
    metadata: dict[str, Any],
    session_url: str,
    request_kwargs: dict[str, Any],
    settings: Settings,
    materials_tar: Path,
):
    from harbor.models.trial.config import AgentConfig

    base = haf.build_trial_config({**metadata, "agent_name": "terminus-2"}, session_url, request_kwargs)
    sampling_params = {k: v for k, v in request_kwargs.items() if k != "temperature"}
    agent_kwargs: dict[str, Any] = {
        "api_base": session_url,
        "api_key": _API_KEY,
        "task_id": str(metadata["instance_id"]),
        "materials_tar_path": str(materials_tar),
        "max_turns": settings.max_turns,
        "max_images": settings.max_images,
        "vision_enabled": settings.vision_enabled,
        "image_role": settings.image_role,
        "temperature": request_kwargs.get("temperature"),
        "sampling_params": sampling_params,
        "model_info": base.agent.kwargs["model_info"],
    }
    return base, AgentConfig(
        import_path=AGENT_IMPORT_PATH,
        model_name=base.agent.model_name,
        skip_model_parsing=True,
        override_timeout_sec=base.agent.override_timeout_sec,
        kwargs=agent_kwargs,
    )


def _bridge_infra_errors(trial_dir: Path | None) -> list[str]:
    if trial_dir is None:
        return []
    report_file = trial_dir / "agent" / "session_bridge.json"
    if not report_file.is_file():
        return []
    try:
        report = json.loads(report_file.read_text(encoding="utf-8"))
    except Exception:
        return []
    errs = (report.get("session_bridge") or {}).get("infra_errors") or []
    return [str(e) for e in errs]


def _is_infra_failure(result, trial_dir: Path | None = None) -> tuple[str, Any] | None:
    step_results = list(getattr(result, "step_results", None) or [])
    for exc in (getattr(result, "exception_info", None), *(getattr(s, "exception_info", None) for s in step_results)):
        if exc is not None and getattr(exc, "exception_type", "") in _INFRA_EXCEPTIONS:
            return (str(exc.exception_type), exc)
    exc = getattr(result, "exception_info", None)
    if _bridge_infra_errors(trial_dir):
        return ("ModelServiceError", exc)
    # Trial._record_exception keeps only the first exception, so a verifier infra crash after a should-grade
    # agent exception (e.g. AgentTimeoutError) surfaces as verifier_result is None.
    verifier_result = getattr(result, "verifier_result", None)
    if verifier_result is None:
        policy = getattr(exc, "policy", None) if exc is not None else None
        should_grade = True if exc is None else bool(getattr(policy, "should_grade", False))
        if should_grade:
            return ("VerifierMissing", exc)
    return None


async def preflight(args) -> None:
    install_macos_system_dns()
    await asyncio.to_thread(_check_setup)


def _check_setup() -> None:
    import harbor.trial.trial  # noqa: F401
    import verifier  # noqa: F401
    from harbor.agents.factory import AgentFactory

    haf._ensure_provider_key()
    settings = Settings.from_env()
    stand_in_id = haf._stand_in_task_id(haf._tasks_dir())
    base_id = stand_in_id.split("__v", 1)[0]
    is_repurpose = (haf._tasks_dir() / stand_in_id / "tests" / "rubric.json").is_file()
    stand_in = {"instance_id": stand_in_id, "base_task_id": base_id, "family": "repurpose" if is_repurpose else ""}
    cfg = build_trial_config(stand_in, "http://preflight.invalid/v1", {}, settings)
    with tempfile.TemporaryDirectory(prefix="vbench_preflight_") as tmp_dir:
        AgentFactory.create_agent_from_config(cfg.agent, logs_dir=Path(tmp_dir))
    if haf.resolve_provider(haf._harbor_env_type()) == "e2b":
        haf._check_e2b_api()


async def run(
    base_url: str,
    prompt: Any,
    request_kwargs: dict[str, Any] | None = None,
    metadata: dict[str, Any] | None = None,
    **kwargs,
) -> dict[str, Any]:
    """Run one isolated multimodal AgenticVBench Harbor trial and return score + diagnostics."""
    install_macos_system_dns()
    from harbor.trial.trial import Trial

    metadata = metadata or {}
    instance_id = metadata.get("instance_id")
    family = str(metadata.get("family") or "")

    haf._ensure_provider_key()
    settings = Settings.from_env()
    config = build_trial_config(metadata, openai_session_url(base_url), request_kwargs or {}, settings)
    agent_cap = float(getattr(getattr(config, "agent", None), "override_timeout_sec", None) or 3600.0)
    trial_timeout_s = max(haf._trial_timeout_s(), int(agent_cap + settings.verifier_timeout_sec + 600))

    try:
        trial = await Trial.create(config)
    except Exception as exc:
        raise InfraAbort(
            "TrialCreateFailed",
            f"AgenticVBench trial {instance_id}: {type(exc).__name__}: {exc}",
            metadata={"instance_id": instance_id, "family": family},
        ) from exc

    trial_dir_str = str(trial.paths.trial_dir)
    base_abort_meta = {"trial_dir": trial_dir_str, "instance_id": instance_id, "family": family}

    try:
        result = await asyncio.wait_for(trial.run(), timeout=trial_timeout_s)
    except asyncio.TimeoutError as exc:
        logger.error("AgenticVBench trial %s exceeded outer cap %ss (trial_dir=%s)", instance_id, trial_timeout_s, trial_dir_str)
        raise InfraAbort(
            "TrialOuterTimeout",
            f"AgenticVBench trial {instance_id} exceeded outer cap {trial_timeout_s}s (trial_dir={trial_dir_str})",
            metadata={**base_abort_meta, "lost_grader": (trial.paths.verifier_dir / "exported_output").is_dir()},
        ) from exc
    except Exception as exc:
        logger.error("AgenticVBench trial %s failed unexpectedly (trial_dir=%s): %s", instance_id, trial_dir_str, exc, exc_info=True)
        raise InfraAbort(
            "TrialRunError",
            f"AgenticVBench trial {instance_id} (trial_dir={trial_dir_str}): {type(exc).__name__}: {exc}",
            metadata={**base_abort_meta, "lost_grader": (trial.paths.verifier_dir / "exported_output").is_dir()},
        ) from exc

    if (discard := haf._discard_cause(result)) is not None:
        cause, exc = discard
        raise InfraAbort(
            cause,
            f"AgenticVBench trial {instance_id} (trial_dir={trial_dir_str}): "
            f"{exc.exception_type}: {exc.exception_message}",
            metadata=base_abort_meta,
        )

    if (infra := _is_infra_failure(result, trial.paths.trial_dir)) is not None:
        cause, exc = infra
        bridge_errs = _bridge_infra_errors(trial.paths.trial_dir)
        detail = (
            f"session_bridge infra_errors: {bridge_errs[0]}"
            if cause == "ModelServiceError" and bridge_errs
            else (f"{exc.exception_type}: {exc.exception_message}" if exc is not None else "verifier_result is None")
        )
        is_lost_grader = cause in ("VerifierInfraError", "VerifierMissing") or (
            trial.paths.verifier_dir / "exported_output"
        ).is_dir()
        is_kimi_error = "kimi" in detail.lower()
        raise InfraAbort(
            cause,
            f"AgenticVBench trial {instance_id} (trial_dir={trial_dir_str}): {detail}",
            metadata={
                **base_abort_meta,
                "lost_grader": is_lost_grader,
                "is_kimi_error": is_kimi_error,
                "infra_detail": detail[:400],
            },
        )

    out = haf.trial_result_to_metadata(result)
    out["trial_dir"] = trial_dir_str
    out["instance_id"] = instance_id
    out["family"] = family
    logger.info("AgenticVBench trial %s: exit_status=%s reward=%.4f", instance_id, out["exit_status"], out["reward"])
    return out


async def reward_func(args, sample_or_samples, **kwargs):
    """Preserve the exact floating-point partial-credit reward from isolated verification."""
    if isinstance(sample_or_samples, list):
        return [float((s.metadata or {}).get("reward", 0.0)) for s in sample_or_samples]
    return float((sample_or_samples.metadata or {}).get("reward", 0.0))
