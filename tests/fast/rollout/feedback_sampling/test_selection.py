import random
from collections import Counter

import pytest

from miles.rollout.feedback_sampling.selection import (
    frontier_select,
    gaussian_select,
    gaussian_weight,
    weighted_sample,
)
from miles.rollout.feedback_sampling.tracker import TaskOutcomeTracker


class TestGaussianWeight:
    @pytest.mark.parametrize("pass_rate,expected", [(0.0, 0.135), (0.25, 0.607), (0.5, 1.0), (1.0, 0.135)])
    def test_matches_the_design_note_at_sigma_quarter(self, pass_rate, expected):
        assert gaussian_weight(pass_rate, sigma=0.25) == pytest.approx(expected, abs=1e-3)

    def test_min_weight_floors_the_tails(self):
        assert gaussian_weight(0.0, sigma=0.15, min_weight=0.1) == 0.1


class TestWeightedSample:
    def test_draws_without_replacement_until_every_item_is_used(self):
        drawn = weighted_sample(list(range(5)), [1.0] * 5, 12, random.Random(0))

        assert sorted(drawn[:5]) == list(range(5))
        assert sorted(drawn[5:10]) == list(range(5))
        assert len(drawn) == 12

    def test_zero_weight_items_come_only_after_the_positive_ones(self):
        rng = random.Random(0)
        for _ in range(50):
            assert set(weighted_sample([0, 1, 2, 3], [0.0, 1.0, 0.0, 2.0], 2, rng)) == {1, 3}

    def test_frequency_follows_the_weights(self):
        rng = random.Random(0)
        counts = Counter(weighted_sample([0, 1], [1.0, 3.0], 1, rng)[0] for _ in range(4000))

        assert counts[1] / 4000 == pytest.approx(0.75, abs=0.03)


class TestGaussianSelect:
    def test_favours_tasks_near_half(self):
        pass_rates = {0: 0.0, 1: 0.5, 2: 1.0}
        rng = random.Random(0)
        counts = Counter(
            gaussian_select([0, 1, 2], pass_rates.get, 1, sigma=0.25, min_weight=0.0, rng=rng)[0] for _ in range(3000)
        )

        # weights 0.135 : 1 : 0.135
        assert counts[1] / 3000 == pytest.approx(1 / 1.27, abs=0.03)


class TestFrontierSelect:
    def _select(self, pass_rates, k, seed=0, **overrides):
        kwargs = dict(
            sigma=0.25,
            min_weight=0.0,
            eligible_range=(0.1, 0.9),
            shortlist_factor=3,
            explore_fraction=0.2,
            rng=random.Random(seed),
        )
        return frontier_select(list(pass_rates), pass_rates.get, k, **(kwargs | overrides))

    def test_draws_only_eligible_tasks(self):
        pass_rates = {task: (0.0 if task % 2 else 0.5) for task in range(40)}

        assert all(task % 2 == 0 for task in self._select(pass_rates, 5))

    def test_explores_a_fifth_of_the_batch_outside_the_shortlist(self):
        # 15 shortlist tasks at 0.5, 85 others at 0.15: only the shortlist reaches weight 1
        pass_rates = {task: (0.5 if task < 15 else 0.15) for task in range(100)}

        drawn = self._select(pass_rates, 5)

        assert len(drawn) == len(set(drawn)) == 5
        assert sum(task >= 15 for task in drawn) == 1

    def test_falls_back_to_every_task_when_none_is_eligible(self):
        assert len(self._select({0: 0.0, 1: 1.0}, 2)) == 2

    def test_tied_tasks_do_not_reach_the_shortlist_in_file_order(self):
        pass_rates = {task: 0.5 for task in range(100)}

        firsts = {min(self._select(pass_rates, 2, seed=seed, explore_fraction=0.0)) for seed in range(20)}

        assert max(firsts) > 6


class TestTracker:
    def test_ema_matches_the_design_note_example(self):
        """Estimate 0.5, then eight successes: ScaleCUA moves to 0.6, OS-Helix to 0.55."""
        scalecua = TaskOutcomeTracker(alpha=0.2, initial_pass_rate=0.5)
        helix = TaskOutcomeTracker(alpha=0.1, initial_pass_rate=0.5)

        scalecua.record("t", [True] * 8)
        helix.record("t", [True] * 8)

        assert scalecua.pass_rate("t") == pytest.approx(0.6)
        assert helix.pass_rate("t") == pytest.approx(0.55)

    def test_probe_visit_sets_the_estimate_outright(self):
        tracker = TaskOutcomeTracker(alpha=0.2, initial_pass_rate=0.5, replace_on_first_visit=True)

        tracker.record("t", [True, False, False, False])
        tracker.record("t", [True] * 4)

        assert tracker.pass_rate("t") == pytest.approx(0.8 * 0.25 + 0.2)

    def test_a_visit_without_scored_attempts_is_not_a_visit(self):
        tracker = TaskOutcomeTracker(alpha=0.2, initial_pass_rate=0.5)

        tracker.record("t", [])

        assert not tracker.visited("t")

    def test_state_round_trips(self):
        tracker = TaskOutcomeTracker(alpha=0.2, initial_pass_rate=0.5)
        tracker.record("t", [True, False])
        restored = TaskOutcomeTracker(alpha=0.2, initial_pass_rate=0.5)

        restored.load_state_dict(tracker.state_dict())

        assert restored == tracker
