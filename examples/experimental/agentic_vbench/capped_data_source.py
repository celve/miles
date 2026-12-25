"""``--data-source-path capped_data_source.CappedRolloutDataSource``: never refill a dropped group.

Miles replaces a group that lost an episode with another whole one, without a limit. On hour-long episodes that spends
hours nobody asked for, so this source stops the run instead.
"""

from miles.rollout.data_source import RolloutDataSource
from miles.utils.retry_utils import NonRetryableError


class CappedRolloutDataSource(RolloutDataSource):
    def get_samples(self, num_samples):
        planned = self.args.num_rollout * self.args.rollout_batch_size
        if self.sample_group_index + num_samples > planned:
            raise NonRetryableError(
                f"all {planned} planned groups were already sent and at least one was dropped; "
                "the dropped group's exit statuses are in the log above"
            )
        return super().get_samples(num_samples)
