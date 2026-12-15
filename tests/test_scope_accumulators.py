import math
from datetime import datetime

import numpy as np

from meds_algorithm.estimators import (
    EventTokenMap,
    ScopeAccumulator,
    ScopeQuery,
    estimate_scope,
    write_scope_summaries,
    write_scope_summaries_batch,
)
from meds_algorithm.estimators.testing import DEFAULT_COVERAGE, assert_accumulator_matches_reference

VOCABULARY = {"PAD": 0, "DEATH": 1, "DISCHARGE": 2, "SEPSIS_A": 3, "SEPSIS_B": 4, "LAB": 5, "TIME_1H": 6}
TOKENS = EventTokenMap.from_coverage(DEFAULT_COVERAGE, VOCABULARY)


def test_reference_accumulator_matches_offline_summaries_across_seeds():
    for seed in range(5):
        assert_accumulator_matches_reference(ScopeAccumulator, seed=seed)


def test_batched_writer_round_trips_like_the_per_sample_writer(tmp_path):
    accumulator = ScopeAccumulator(DEFAULT_COVERAGE, 2)
    rng = np.random.default_rng(1)
    for _ in range(5):
        accumulator.update([0, 1], rng.random((2, 3)) * 0.1, rng.random((2, 3)) < 0.1, [0.0, 0.0])
    batch = accumulator.finish([math.inf, math.inf])
    times = [datetime(2020, 1, 1)] * 2
    write_scope_summaries_batch(
        tmp_path / "a",
        DEFAULT_COVERAGE,
        subject_ids=[1, 2],
        prediction_times=times,
        sample_indices=[0, 0],
        batch=batch,
        shard="0",
    )
    write_scope_summaries(
        tmp_path / "b",
        DEFAULT_COVERAGE,
        [(i + 1, times[i], 0, batch.summary(i)) for i in range(2)],
        shard="0",
    )
    query = ScopeQuery("death", horizon_hours=2.0)
    a, b = (estimate_scope(tmp_path / name, query).predictions for name in ("a", "b"))
    assert a.equals(b)


def test_event_token_map_marks_sampled_events():
    assert TOKENS.token_ids == (1, 2, 3, 4)
    assert TOKENS.event_index == (0, 1, 2, 2)
    np.testing.assert_array_equal(
        TOKENS.sampled_events([4, 5, 1]), [[False, False, True], [False, False, False], [True, False, False]]
    )
