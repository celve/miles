class InfraAbort(Exception):
    def __init__(self, exit_status: str, message: str | None = None, metadata: dict | None = None):
        super().__init__(message or exit_status)
        self.exit_status = exit_status
        self.metadata = dict(metadata) if metadata else {}

    def __reduce__(self):
        return (type(self), (self.exit_status, str(self), self.metadata))


class RemoteTraceback(Exception):
    """The agent process's traceback, chained under the error it raised, as concurrent.futures does."""

    def __init__(self, tb: str):
        super().__init__(tb)
        self.tb = tb

    def __str__(self) -> str:
        return self.tb
