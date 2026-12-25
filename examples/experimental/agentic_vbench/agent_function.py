"""Miles agent function and reward hook for isolated multimodal AgenticVBench v1 Harbor trials."""

from __future__ import annotations

import asyncio
import logging
import math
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
from kdenlive_template import TASK_ID as KDENLIVE_TASK_ID  # noqa: E402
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
KDENLIVE_IMPORT_PATH = "desktop_agent:KdenliveDesktopAgent"
KDENLIVE_VERIFIER_IMPORT_PATH = "kdenlive_verifier:KdenliveVerifier"
_API_KEY = "dummy"
_INFRA_EXCEPTIONS = frozenset(
    {
        "VerifierInfraError",
        "UngradeableError",
        "DesktopToolError",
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
    grader_template_id: str = ""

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
        return cls(
            cache_dir=Path(raw_cache),
            template_id=template_id,
            max_turns=max_turns,
            max_images=max_images,
            vision_enabled=vision_enabled,
            image_role=image_role,
            verifier_timeout_sec=verifier_timeout,
            grader_template_id=os.getenv("VBENCH_GRADER_TEMPLATE_ID", "").strip(),
        )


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
    if instance_id == KDENLIVE_TASK_ID:
        return _kdenlive_trial_config(metadata, session_url, request_kwargs, settings)
    materials_tar = settings.cache_dir / "materials_tar" / f"{instance_id}.tar"
    if not materials_tar.is_file():
        raise FileNotFoundError(f"Missing cached materials tar for {instance_id}: {materials_tar}")

    if metadata.get("agent_name") == CLAUDE_AGENT_NAME:
        base, agent = _claude_agent_config(metadata, session_url, request_kwargs, materials_tar)
    else:
        base, agent = _tool_loop_agent_config(metadata, session_url, request_kwargs, settings, materials_tar)
    env_kwargs = dict(base.environment.kwargs)
    env_kwargs.setdefault("prebuilt_template_id", settings.template_id)

    verifier = VerifierConfig(
        import_path=VERIFIER_IMPORT_PATH,
        override_timeout_sec=float(settings.verifier_timeout_sec),
        kwargs={
            "cache_dir": str(settings.cache_dir),
            "template_id": settings.template_id,
            "verifier_timeout_sec": settings.verifier_timeout_sec,
        },
    )
    env = base.environment.model_copy(update={"kwargs": env_kwargs})
    return base.model_copy(update={"agent": agent, "verifier": verifier, "environment": env})


def _kdenlive_trial_config(
    metadata: dict[str, Any], session_url: str, request_kwargs: dict[str, Any], settings: Settings
):
    """Pro's Kdenlive task: the desktop agent, and Pro's grader in the template that alone holds the answer key."""
    from harbor.models.trial.config import VerifierConfig

    if not settings.grader_template_id or settings.grader_template_id == settings.template_id:
        raise ValueError("Set VBENCH_GRADER_TEMPLATE_ID to the grader template, apart from the policy template")
    base, agent = _tool_loop_agent_config(metadata, session_url, request_kwargs, settings, None)
    agent.import_path = KDENLIVE_IMPORT_PATH
    agent.kwargs["time_limit_sec"] = base.agent.override_timeout_sec
    # The agent ends itself at the limit; Harbor's own timeout only catches a hang.
    agent.override_timeout_sec = base.agent.override_timeout_sec + 600
    agent.override_setup_timeout_sec = 600
    verifier = VerifierConfig(
        import_path=KDENLIVE_VERIFIER_IMPORT_PATH,
        override_timeout_sec=float(3 * settings.verifier_timeout_sec + 1200),
        kwargs={
            "cache_dir": str(settings.cache_dir),
            "template_id": settings.grader_template_id,
            "verifier_timeout_sec": settings.verifier_timeout_sec,
        },
    )
    env_kwargs = {"prebuilt_template_id": settings.template_id, **base.environment.kwargs}
    env = base.environment.model_copy(update={"kwargs": env_kwargs})
    # The budgets here are absolute, so Harbor must not stretch them past the trial's own cap.
    return base.model_copy(
        update={"agent": agent, "verifier": verifier, "environment": env, "timeout_multiplier": 1.0}
    )


def _claude_agent_config(
    metadata: dict[str, Any], session_url: str, request_kwargs: dict[str, Any], materials_tar: Path
):
    from harbor.models.trial.config import AgentConfig

    # The CLI calls the bridge inside its sandbox; the bridge forwards to the session from this host.
    base = haf.build_trial_config(metadata, local_session_url(session_url), request_kwargs)
    return base, AgentConfig(
        import_path=CLAUDE_IMPORT_PATH,
        model_name=base.agent.model_name,
        override_timeout_sec=base.agent.override_timeout_sec,
        env={**base.agent.env, **CLAUDE_ENV},
        kwargs={
            **base.agent.kwargs,
            "skip_install": True,
            "task_id": str(metadata["instance_id"]),
            "materials_tar_path": str(materials_tar),
            "session_url": session_url.removesuffix("/v1"),
        },
    )


def _tool_loop_agent_config(
    metadata: dict[str, Any],
    session_url: str,
    request_kwargs: dict[str, Any],
    settings: Settings,
    materials_tar: Path | None,
):
    from harbor.models.trial.config import AgentConfig

    base = haf.build_trial_config({**metadata, "agent_name": "terminus-2"}, session_url, request_kwargs)
    sampling_params = {k: v for k, v in request_kwargs.items() if k != "temperature"}
    agent_kwargs: dict[str, Any] = {
        "api_base": session_url,
        "api_key": _API_KEY,
        "task_id": str(metadata["instance_id"]),
        "materials_tar_path": str(materials_tar or ""),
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


def _is_infra_failure(result) -> tuple[str, Any] | None:
    step_results = list(getattr(result, "step_results", None) or [])
    for exc in (getattr(result, "exception_info", None), *(getattr(s, "exception_info", None) for s in step_results)):
        if exc is not None and getattr(exc, "exception_type", "") in _INFRA_EXCEPTIONS:
            return (str(exc.exception_type), exc)
    # Trial._record_exception keeps only the first exception, so a verifier infra crash after a should-grade
    # agent exception (e.g. AgentTimeoutError) surfaces as verifier_result is None.
    exc = getattr(result, "exception_info", None)
    verifier_result = getattr(result, "verifier_result", None)
    if verifier_result is None:
        policy = getattr(exc, "policy", None) if exc is not None else None
        should_grade = True if exc is None else bool(getattr(policy, "should_grade", False))
        if should_grade:
            return ("VerifierMissing", exc)
    return None


def _has_grade(rewards: dict[str, Any] | None) -> bool:
    rewards = rewards or {}
    return rewards.get("gradeable") == 1.0 and math.isfinite(rewards.get("reward", math.nan))


def _require_grade(instance_id: str | None, rewards: dict[str, Any] | None, cause: Any) -> None:
    """Pro's Kdenlive task scores 0 only when its grader said so: its agent ends itself, so any other end is a fault."""
    if instance_id == KDENLIVE_TASK_ID and not _has_grade(rewards):
        raise InfraAbort("Ungraded", f"AgenticVBench trial {instance_id}: no verified grade ({cause!r})")


async def preflight(args) -> None:
    install_macos_system_dns()
    await asyncio.to_thread(_check_setup)


def _check_setup() -> None:
    import harbor.trial.trial  # noqa: F401
    import verifier  # noqa: F401
    from harbor.agents.factory import AgentFactory

    haf._ensure_provider_key()
    settings = Settings.from_env()
    stand_in = {"instance_id": haf._stand_in_task_id(haf._tasks_dir())}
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
    trial_timeout_s = haf._trial_timeout_s()

    haf._ensure_provider_key()
    settings = Settings.from_env()
    config = build_trial_config(metadata, openai_session_url(base_url), request_kwargs or {}, settings)

    # A Kdenlive episode lost before its first model call left nothing in the session, so it can start again.
    starts = 3 if instance_id == KDENLIVE_TASK_ID else 1
    try:
        for start in range(1, starts + 1):
            try:
                trial = await Trial.create(config)
            except Exception as exc:
                raise InfraAbort(
                    "TrialCreateFailed", f"AgenticVBench trial {instance_id}: {type(exc).__name__}: {exc}"
                ) from exc
            result = await asyncio.wait_for(trial.run(), timeout=trial_timeout_s)
            lost = haf._discard_cause(result)
            if start == starts or lost is None or lost[0] not in ("SandboxUnavailable", "AgentSetupFailed"):
                break
            logger.warning("AgenticVBench trial %s: %s before its first turn, starting again", instance_id, lost[0])
    except InfraAbort:
        raise
    except asyncio.TimeoutError as exc:
        _require_grade(instance_id, None, exc)
        logger.error("AgenticVBench trial %s exceeded %ss; scoring 0", instance_id, trial_timeout_s)
        return haf._failed("TimeLimitExceeded")
    except Exception as exc:
        _require_grade(instance_id, None, exc)
        logger.error("AgenticVBench trial %s failed: %s", instance_id, exc, exc_info=True)
        return haf._failed("AgentError")

    if (discard := haf._discard_cause(result)) is not None:
        cause, exc = discard
        raise InfraAbort(cause, f"AgenticVBench trial {instance_id}: {exc.exception_type}: {exc.exception_message}")

    if (infra := _is_infra_failure(result)) is not None:
        cause, exc = infra
        detail = f"{exc.exception_type}: {exc.exception_message}" if exc is not None else "verifier_result is None"
        raise InfraAbort(cause, f"AgenticVBench trial {instance_id}: {detail}")

    out = haf.trial_result_to_metadata(result)
    _require_grade(instance_id, out["eval_report"], getattr(result, "exception_info", None))
    out["trial_dir"] = str(trial.paths.trial_dir)
    out["instance_id"] = instance_id
    out["family"] = metadata.get("family", "")
    logger.info("AgenticVBench trial %s: exit_status=%s reward=%.4f", instance_id, out["exit_status"], out["reward"])
    return out


async def reward_func(args, sample_or_samples, **kwargs):
    """Preserve the exact floating-point partial-credit reward from isolated verification."""
    if isinstance(sample_or_samples, list):
        return [_reward(s.metadata or {}) for s in sample_or_samples]
    return _reward(sample_or_samples.metadata or {})


def _reward(metadata: dict[str, Any]) -> float | None:
    # A crashed agent worker leaves a sample without a verdict; None drops its group where 0 would train on it.
    if metadata.get("instance_id") == KDENLIVE_TASK_ID and not _has_grade(metadata.get("eval_report")):
        return None
    return float(metadata.get("reward", 0.0))
