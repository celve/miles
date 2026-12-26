"""Version 2 AgenticVBench RolloutFn: family-preserving refills and pre-filter >5% Kimi outage pause."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from tqdm import tqdm

from generate import RolloutFn as _BaseRolloutFn
from generate import aggregate_agent_metrics
from paired_eval import is_lost_grader_grade
from miles.rollout.base_types import (
    RolloutFnTrainInput,
    RolloutFnTrainOutput,
    compute_kv_cache_namespace,
    stamp_kv_cache_namespace,
)
from miles.rollout.filter_hub.base_types import MetricGatherer, iter_samples
from miles.rollout.filter_hub.common_filters import apply_preput_filters
from miles.rollout.generate_utils.prefill_logprobs import recompute_samples_rollout_logprobs_via_prefill
from miles.rollout.generate_utils.sample_utils import reward_log_summary, sample_text_preview
from miles.rollout.inference_rollout.inference_rollout_train import abort, submit_generate_tasks
from miles.rollout.submission_scheduler import make_submission_scheduler
from miles.utils import dumper_utils
from miles.utils.audit_utils.sample_ownership.recorder import SampleOwnershipRecorder
from miles.utils.function_registry import load_function
from miles.utils.output_store.dropped import record_dropped_samples
from miles.utils.retry_utils import NonRetryableError
from miles.utils.types import Sample

logger = logging.getLogger(__name__)

_LOST_GRADER_STATUSES = frozenset({"VerifierInfraError", "VerifierMissing", "KimiJudgeInfraError"})
_NO_SUBMITTED_EDIT_FAILURES = frozenset({"missing_policy_output", "empty_output"})
_SAMPLER_STATE_FILE = "vbench_sampler_state.pt"


def family_bucket(group: list[Any]) -> str:
    sample = group[0]
    if isinstance(sample, list):
        sample = sample[0]
    fam = str((sample.metadata or {}).get("family") or "").strip().lower()
    if fam in ("assembly", "sequencing"):
        return "as"
    if fam in ("repurpose", "repair"):
        return fam
    return fam or "other"


def base_task_id_of(group: list[Any]) -> str:
    sample = group[0]
    if isinstance(sample, list):
        sample = sample[0]
    meta = sample.metadata or {}
    return str(meta.get("base_task_id") or meta.get("instance_id") or "")


class FamilyPreservingSampler:
    """Pull exact per-round family quotas and refill dropped groups within the same family without shifting later rounds."""

    def __init__(self, get_samples) -> None:
        self._get_samples = get_samples
        self._buffers: dict[str, list[list[Sample]]] = defaultdict(list)
        self.round_quota: list[str] | None = None

    def pull_initial_round(self, batch_size: int) -> list[list[Sample]]:
        if self.round_quota is None:
            used: set[str] = set()
            groups: list[list[Sample]] = []
            while len(groups) < batch_size:
                fetched = list(self._get_samples(1))
                if not fetched:
                    break
                for grp in fetched:
                    bid = base_task_id_of(grp)
                    if bid in used:
                        self._buffers[family_bucket(grp)].append(grp)
                    else:
                        groups.append(grp)
                        used.add(bid)
                        if len(groups) == batch_size:
                            break
            if len(groups) < batch_size:
                for fam_buf in self._buffers.values():
                    while fam_buf and len(groups) < batch_size:
                        groups.append(fam_buf.pop(0))
            self.round_quota = [family_bucket(g) for g in groups]
            return groups
        used = set()
        picked: list[list[Sample]] = []
        for fam in self.round_quota:
            grp = self.pull_family(fam, avoid_base_ids=used)
            picked.append(grp)
            used.add(base_task_id_of(grp))
        return picked

    def save_state(self, directory: Path) -> None:
        import tempfile
        import torch

        directory.mkdir(parents=True, exist_ok=True)
        path = directory / _SAMPLER_STATE_FILE
        state = {"round_quota": self.round_quota, "buffers": dict(self._buffers)}
        fd, tmp = tempfile.mkstemp(dir=directory, prefix=".sampler_", suffix=".pt")
        try:
            with os.fdopen(fd, "wb") as fh:
                torch.save(state, fh)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, path)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)

    def load_state(self, directory: Path) -> bool:
        path = directory / _SAMPLER_STATE_FILE
        if not path.is_file():
            return False
        import torch

        state = torch.load(path, weights_only=False)
        self.round_quota = state.get("round_quota")
        self._buffers = defaultdict(list, {k: list(v) for k, v in (state.get("buffers") or {}).items()})
        return True

    def pull_family(self, want_family: str, *, avoid_base_ids: set[str] | None = None, max_scan: int = 128) -> list[Sample]:
        avoid = avoid_base_ids or set()
        buf = self._buffers[want_family]
        for idx, grp in enumerate(buf):
            if base_task_id_of(grp) not in avoid:
                return buf.pop(idx)
        scanned = 0
        while scanned < max_scan:
            fetched = list(self._get_samples(1))
            if not fetched:
                break
            scanned += len(fetched)
            for grp in fetched:
                fam = family_bucket(grp)
                if fam == want_family and base_task_id_of(grp) not in avoid:
                    return grp
                self._buffers[fam].append(grp)
        if buf:
            return buf.pop(0)
        raise RuntimeError(f"Could not pull a refill group for family {want_family!r} after scanning {max_scan} rows")


def classify_episode(parts: Sample | list[Sample]) -> dict[str, Any]:
    sample = max(parts, key=lambda p: len(p.tokens)) if isinstance(parts, list) else parts
    meta = sample.metadata or {}
    aborted = sample.status == Sample.Status.ABORTED
    exit_status = str(meta.get("exit_status") or "")
    trial_dir = meta.get("trial_dir")
    policy_failure = None
    grade_data = None
    if not aborted and trial_dir:
        grade_p = Path(trial_dir) / "verifier" / "isolated_grade.json"
        if grade_p.is_file():
            try:
                grade_data = json.loads(grade_p.read_text(encoding="utf-8"))
                policy_failure = grade_data.get("policy_failure")
            except Exception:
                grade_data = None
                policy_failure = None
    lost_grader = (
        bool(meta.get("lost_grader"))
        or (aborted and exit_status in _LOST_GRADER_STATUSES)
        or (is_lost_grader_grade(grade_data) is not None)
    )
    is_kimi_error = bool(meta.get("is_kimi_error")) or ("kimi" in str(meta.get("infra_detail") or "").lower())
    submitted_edit = (not aborted) and (policy_failure not in _NO_SUBMITTED_EDIT_FAILURES)
    finished_edit = submitted_edit or lost_grader
    return {
        "task": meta.get("instance_id"),
        "base_task_id": meta.get("base_task_id") or meta.get("instance_id"),
        "family": meta.get("family", ""),
        "aborted": aborted,
        "exit_status": exit_status,
        "policy_failure": policy_failure,
        "finished_edit": finished_edit,
        "lost_grader": lost_grader,
        "is_kimi_error": is_kimi_error,
        "trial_dir": trial_dir,
        "session_id": meta.get("session_id"),
    }


def _probe_kimi_once(kimi_url: str, timeout: float = 60.0) -> bool:
    try:
        with urllib.request.urlopen(f"{kimi_url.rstrip('/')}/probe", timeout=timeout) as resp:
            return resp.status == 200
    except Exception:
        return False


def _write_alert(alert_paths: list[Path], msg: str) -> None:
    line = f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {msg}\n"
    for path in alert_paths:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as fh:
                fh.write(line)
        except Exception:
            pass


async def wait_for_kimi_recovery(
    kimi_url: str,
    *,
    alert_paths: list[Path],
    reason: str,
    poll_interval_s: float = 60.0,
    probe_fn=_probe_kimi_once,
) -> int:
    """Pause refills until the Kimi proxy answers /probe with HTTP 200."""
    _write_alert(alert_paths, f"KIMI_PAUSE {reason}")
    logger.warning("Pausing refills until Kimi recovers: %s", reason)
    waits = 0
    while True:
        ok = await asyncio.to_thread(probe_fn, kimi_url)
        if ok:
            _write_alert(alert_paths, f"KIMI_RESUMED after {waits} wait(s)")
            logger.info("Kimi probe recovered after %d wait(s); resuming refills", waits)
            return waits
        waits += 1
        await asyncio.sleep(poll_interval_s)


def _write_rollout_audit(dump_details: str | None, rollout_id: int, summary: dict[str, Any]) -> None:
    if not dump_details:
        return
    out_dir = Path(dump_details) / "rollout_audit"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"rollout_{rollout_id:03d}.json"
    tmp = out.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    tmp.replace(out)


async def generate_vbench_rollout_async(
    state,
    rollout_id: int,
    sampler: FamilyPreservingSampler,
    *,
    kv_cache_namespace: str | None = None,
    kimi_url: str = "",
    poll_interval_s: float = 60.0,
    probe_fn=_probe_kimi_once,
) -> tuple[RolloutFnTrainOutput, list[list[Sample]]]:
    args = state.args
    assert args.rollout_global_dataset
    await dumper_utils.configure_sglang(args)

    dynamic_filter = load_function(args.dynamic_sampling_filter_path)
    metric_gatherer = MetricGatherer()
    target_data_size = args.rollout_batch_size
    scheduler = make_submission_scheduler(args, default="group")

    alert_paths: list[Path] = []
    if args.dump_details:
        alert_paths.append(Path(args.dump_details) / "kimi_pause.alert")
    if env_alert := os.getenv("VBENCH_ALERT_FILE", "").strip():
        alert_paths.append(Path(env_alert))

    pendings: set[asyncio.Task] = set()
    data: list[list[Sample]] = []
    all_data: list[list[Sample]] = []
    refill_families: list[str] = []
    active_base_ids: set[str] = set()
    refills_by_family: Counter[str] = Counter()

    events: list[dict[str, Any]] = []
    finished_edits = 0
    lost_graders = 0
    kimi_lost_graders = 0
    kimi_pauses = 0
    last_pause_lost_count = 0

    def _audit_payload() -> dict[str, Any]:
        rate = (lost_graders / finished_edits) if finished_edits > 0 else 0.0
        return {
            "rollout_id": rollout_id,
            "target_groups": target_data_size,
            "accepted_groups": len(data),
            "accepted_families": dict(Counter(family_bucket(g) for g in data)),
            "refills_by_family": dict(refills_by_family),
            "episodes_total": len(events),
            "finished_edits": finished_edits,
            "lost_graders": lost_graders,
            "kimi_lost_graders": kimi_lost_graders,
            "lost_grader_rate": round(rate, 4),
            "kimi_pauses": kimi_pauses,
            "events": events,
        }

    # Initial submission: exact stratified round.
    initial_groups = sampler.pull_initial_round(target_data_size)
    for grp in initial_groups:
        active_base_ids.add(base_task_id_of(grp))
    stamp_kv_cache_namespace(initial_groups, namespace=kv_cache_namespace)
    scheduler.on_submit(initial_groups)
    pendings.update(submit_generate_tasks(state, initial_groups, scheduler.sample_done_callback))

    do_print = True
    pbar = tqdm(total=target_data_size * args.n_samples_per_prompt, desc=f"Rollout {rollout_id}")
    while len(data) < target_data_size:
        while refill_families and scheduler.has_capacity(
            pending_groups=len(pendings), group_budget=target_data_size - len(data)
        ):
            if (
                lost_graders >= 2
                and lost_graders > last_pause_lost_count
                and finished_edits > 0
                and (lost_graders / finished_edits) > 0.05
            ):
                last_pause_lost_count = lost_graders
                reason = (
                    f"rollout {rollout_id}: {lost_graders}/{finished_edits} "
                    f"({100 * lost_graders / finished_edits:.1f}%) finished edits lost grader (kimi={kimi_lost_graders})"
                )
                if kimi_url and kimi_lost_graders > 0:
                    kimi_pauses += 1
                    _write_rollout_audit(args.dump_details, rollout_id, _audit_payload())
                    await wait_for_kimi_recovery(
                        kimi_url,
                        alert_paths=alert_paths,
                        reason=reason,
                        poll_interval_s=poll_interval_s,
                        probe_fn=probe_fn,
                    )
                else:
                    _write_alert(alert_paths, f"STOP_LOST_GRADER {reason}")
                    await asyncio.sleep(min(30.0, poll_interval_s))

            want_fam = refill_families.pop(0)
            refill_grp = sampler.pull_family(want_fam, avoid_base_ids=active_base_ids)
            refills_by_family[want_fam] += 1
            active_base_ids.add(base_task_id_of(refill_grp))
            stamp_kv_cache_namespace([refill_grp], namespace=kv_cache_namespace)
            scheduler.on_submit([refill_grp])
            pendings.update(submit_generate_tasks(state, [refill_grp], scheduler.sample_done_callback))

        if not pendings:
            raise RuntimeError(f"Rollout {rollout_id} stalled with {len(data)}/{target_data_size} groups and no pendings")

        done, pendings = await scheduler.wait_for_progress(pendings)
        for task in done:
            try:
                group: list[Sample] = task.result()
            except NonRetryableError:
                raise
            except Exception as exc:
                logger.error("[rollout %d] Task raised exception: %r", rollout_id, exc, exc_info=True)
                continue

            if do_print:
                sample = group[0][0] if isinstance(group[0], list) else group[0]
                logger.info(
                    "First rollout sample: text_preview=%s, label=%s, reward_summary=%s",
                    sample_text_preview(sample),
                    str(sample.label)[:100],
                    reward_log_summary(sample.reward),
                )
                do_print = False

            assert len(group) == args.n_samples_per_prompt
            all_data.append(group)

            group_has_lost_grader = False
            for parts in group:
                ev = classify_episode(parts)
                events.append(ev)
                if ev["finished_edit"]:
                    finished_edits += 1
                if ev["lost_grader"]:
                    lost_graders += 1
                    group_has_lost_grader = True
                    if ev["is_kimi_error"]:
                        kimi_lost_graders += 1

            filter_output = apply_preput_filters(args, dynamic_filter, group, metric_gatherer=metric_gatherer)
            if not filter_output.keep or group_has_lost_grader:
                reason = filter_output.reason if not filter_output.keep else "lost_grader"
                metric_gatherer.on_dynamic_filter_drop(reason=reason)
                record_dropped_samples(group)
                SampleOwnershipRecorder.log_dropped_groups(args=args, before=group, after=[], reason=reason)
                refill_families.append(family_bucket(group))
                _write_rollout_audit(args.dump_details, rollout_id, _audit_payload())
                continue

            if len(data) < target_data_size:
                data.append(group)
                pbar.update(args.n_samples_per_prompt)
            else:
                record_dropped_samples(group)
                SampleOwnershipRecorder.log_dropped_groups(args=args, before=group, after=[], reason="oversampling")
            _write_rollout_audit(args.dump_details, rollout_id, _audit_payload())

    pbar.close()
    aborted_samples = await abort(state, pendings, rollout_id)
    assert len(data) == args.rollout_batch_size, f"Got {len(data)} samples, expected {args.rollout_batch_size}"
    data = sorted(data, key=lambda g: g[0][0].index if isinstance(g[0], list) else g[0].index)
    all_samples = sorted(all_data, key=lambda g: g[0][0].index if isinstance(g[0], list) else g[0].index)
    state.reset()

    before_filter = SampleOwnershipRecorder.flatten_samples(data)
    if f := load_function(args.rollout_sample_filter_path):
        f(args, data)
    kept = {id(s) for s in SampleOwnershipRecorder.flatten_samples(data)}
    record_dropped_samples(s for s in before_filter if id(s) not in kept)
    SampleOwnershipRecorder.log_dropped_groups(args=args, before=before_filter, after=data, reason="rollout_sample_filter")
    if f := load_function(args.rollout_all_samples_process_path):
        f(args, all_samples, sampler._get_samples)

    await recompute_samples_rollout_logprobs_via_prefill(
        args,
        [sample for group in data for sample in group],
        url=f"http://{args.sglang_router_ip}:{args.sglang_router_port}/generate",
        sampling_params=state.sampling_params,
    )

    _write_rollout_audit(args.dump_details, rollout_id, _audit_payload())
    return RolloutFnTrainOutput(samples=data, metrics=metric_gatherer.collect()), aborted_samples


class RolloutFn(_BaseRolloutFn):
    """AgenticVBench v2 RolloutFn preserving exact per-round family ratios and pre-filter lost-grader gates."""

    def __init__(self, input):
        super().__init__(input)
        self._sampler = FamilyPreservingSampler(self.data_source.get_samples)

    def save(self, directory: Path) -> None:
        super().save(directory)
        self._sampler.save_state(Path(directory))

    def load(self, directory: Path) -> None:
        super().load(directory)
        self._sampler.load_state(Path(directory))

    async def _call_train(self, input: RolloutFnTrainInput) -> RolloutFnTrainOutput:
        output, aborted_samples = await generate_vbench_rollout_async(
            self.state,
            input.rollout_id,
            self._sampler,
            kv_cache_namespace=compute_kv_cache_namespace(self.state.args, input),
            kimi_url=os.getenv("VBENCH_KIMI_URL", ""),
        )
        if aborted_samples:
            self.data_source.add_samples(aborted_samples)

        all_samples = []
        for group in output.samples:
            if isinstance(group, list):
                all_samples.extend(iter_samples(group))
            else:
                all_samples.append(group)
        agent_metrics = aggregate_agent_metrics(all_samples)
        if agent_metrics:
            metrics = output.metrics or {}
            metrics.update(agent_metrics)
            output.metrics = metrics
            logger.info("Agent metrics for rollout %d: %s", input.rollout_id, agent_metrics)
        return output
