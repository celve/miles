from miles.utils.args.schema import A, Arg, BaseConfig


class OrchestratorOnlyConfig(BaseConfig):
    load: A[str | None, Arg(reset=True)] = None
    requested_load: str | None
    # Derived in miles_validate_args: dumped rollouts name their media, and --load-debug-rollout-data reads it again.
    keep_run_media: bool = False
