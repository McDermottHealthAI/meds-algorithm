import math
from datetime import datetime

import numpy as np
import polars as pl
import pytest

from meds_algorithm.estimators import (
    ScopeCoverage,
    ScopeCoverageError,
    ScopeEvent,
    ScopeQuery,
    estimate_scope,
    summarize_trajectory,
    write_scope_summaries,
)

COVERAGE = ScopeCoverage(
    events=(
        ScopeEvent("death", ("MEDS_DEATH",)),
        ScopeEvent("discharge", ("HOSP_DISCHARGE", "ICU_DISCHARGE")),
    ),
    horizons_hours=(1.0, 2.0),
    window_end_events=("discharge",),
)
TIME = datetime(2020, 1, 1)


def test_summary_truncates_each_event_at_its_own_first_occurrence():
    probabilities = np.array([[0.1, 0.2], [0.2, 0.3], [0.3, 0.1], [0.4, 0.4]])
    hits = np.array([[False, False], [False, True], [True, False], [False, True]])
    summary = summarize_trajectory(
        COVERAGE,
        event_probabilities=probabilities,
        event_hits=hits,
        step_hours=np.array([0.0, 1.0, 1.0, 3.0]),
        covered_hours=math.inf,
    )
    assert COVERAGE.boundaries == ("horizon:1h", "horizon:2h", "event:discharge", "end")
    assert summary.first_hit_step.tolist() == [2, 1]
    assert summary.boundary_step.tolist() == [2, 2, 1, 3]
    # death sums steps 0..2 (its first hit), discharge sums steps 0..1.
    np.testing.assert_allclose(summary.cumulative[0], [0.6, 0.6, 0.3, 0.6], rtol=1e-6)
    np.testing.assert_allclose(summary.cumulative[1], [0.5, 0.5, 0.5, 0.5], rtol=1e-6)


def test_summary_rejects_inconsistent_inputs():
    with pytest.raises(ValueError, match="shape"):
        summarize_trajectory(
            COVERAGE,
            event_probabilities=np.zeros((2, 3)),
            event_hits=np.zeros((2, 3)),
            step_hours=[0, 1],
            covered_hours=1.0,
        )
    with pytest.raises(ValueError, match="nondecreasing"):
        summarize_trajectory(
            COVERAGE,
            event_probabilities=np.zeros((2, 2)),
            event_hits=np.zeros((2, 2)),
            step_hours=[1, 0],
            covered_hours=1.0,
        )


def simulate(
    tmp_path, *, rows=40, samples=200, steps=12, p_death=0.04, p_discharge=0.08, seed=0, ended=False
):
    """Constant per-step hazards, one hour per step; samples continue past every event.

    ``ended`` marks samples as naturally ended (complete records); otherwise they are cut at the last step.
    """
    rng = np.random.default_rng(seed)
    probabilities = np.tile([p_death, p_discharge], (steps, 1))
    records = []
    for subject in range(rows):
        for sample in range(samples):
            draw = rng.random(steps)
            hits = np.stack([draw < p_death, (draw >= p_death) & (draw < p_death + p_discharge)], axis=1)
            summary = summarize_trajectory(
                COVERAGE,
                event_probabilities=probabilities,
                event_hits=hits,
                step_hours=np.arange(steps, dtype=float),
                covered_hours=math.inf if ended else float(steps - 1),
            )
            records.append((subject, TIME, sample, summary))
    write_scope_summaries(tmp_path, COVERAGE, records[: len(records) // 2], shard="0")
    write_scope_summaries(tmp_path, COVERAGE, records[len(records) // 2 :], shard="1")


def test_scope_is_unbiased_and_lower_variance_than_monte_carlo(tmp_path):
    simulate(tmp_path)
    p_death = 0.04
    estimate = estimate_scope(tmp_path, ScopeQuery("death", horizon_hours=2.0))
    truth = 1 - (1 - p_death) ** 3  # steps at 0, 1 and 2 hours
    pooled = estimate.predictions
    assert pooled.height == 40
    assert abs(pooled["scope_mean"].mean() - truth) < 0.005
    assert abs(pooled["mc_mean"].mean() - truth) < 0.02
    # Across keys (same truth), SCOPE row means vary much less than MC row means.
    assert pooled["scope_mean"].var() < pooled["mc_mean"].var() / 4


def test_window_ending_at_an_event_is_unbiased(tmp_path):
    simulate(tmp_path, ended=True)
    p_death, p_discharge = 0.04, 0.08
    estimate = estimate_scope(tmp_path, ScopeQuery("death", end_events=("discharge",)))
    survive = 1 - p_death - p_discharge
    truth = p_death * sum(survive**t for t in range(12))  # death before discharge within the record
    assert estimate.predictions["scope_mean"].mean() == pytest.approx(truth, abs=0.005)
    assert estimate.predictions["mc_mean"].mean() == pytest.approx(truth, abs=0.02)


def test_unresolved_samples_can_be_excluded_and_are_recorded(tmp_path):
    simulate(tmp_path, rows=2, samples=50)
    estimate = estimate_scope(tmp_path, ScopeQuery("death", end_events=("discharge",)), unresolved="exclude")
    assert any(step["name"] == "scope_unresolved_samples_excluded" for step in estimate.steps)
    assert estimate.ledger(task_exact=True).exact is False


def test_uncovered_queries_raise_instead_of_guessing(tmp_path):
    simulate(tmp_path, rows=2, samples=5)
    with pytest.raises(ScopeCoverageError, match="not covered"):
        estimate_scope(tmp_path, ScopeQuery("sepsis", horizon_hours=1.0))
    with pytest.raises(ScopeCoverageError, match="grid"):
        estimate_scope(tmp_path, ScopeQuery("death", horizon_hours=1.5))
    with pytest.raises(ScopeCoverageError, match="cannot end a window"):
        estimate_scope(tmp_path, ScopeQuery("discharge", end_events=("death",)))
    with pytest.raises(ScopeCoverageError, match="before their window closes"):
        estimate_scope(tmp_path, ScopeQuery("death"))  # needs naturally ended samples
    index = pl.DataFrame({"subject_id": [99], "prediction_time": [TIME]})
    with pytest.raises(ScopeCoverageError, match="requested keys"):
        estimate_scope(tmp_path, ScopeQuery("death", horizon_hours=1.0), index=index)


def test_shortened_horizon_and_criteria_conditioning_are_recorded(tmp_path):
    simulate(tmp_path, rows=2, samples=5)
    floor = estimate_scope(tmp_path, ScopeQuery("death", horizon_hours=1.5), horizon_policy="floor")
    assert floor.answered_horizon_hours == 1.0
    ledger = floor.ledger(task_exact=True)
    assert ledger.exact is False
    assert [step["name"] for step in ledger.steps] == ["scope_estimator", "scope_horizon_floor"]
    assert "prediction_time + 1h" in ledger.decoded_quantity

    exact = estimate_scope(tmp_path, ScopeQuery("death", horizon_hours=1.0)).ledger(task_exact=True)
    assert exact.exact is True

    accepted = pl.DataFrame(
        {
            "subject_id": [0] * 5 + [1] * 5,
            "prediction_time": [TIME] * 10,
            "sample_index": list(range(5)) * 2,
            "accepted": [True, False, True, False, True] * 2,
        }
    ).with_columns(pl.col("sample_index").cast(pl.Int32))
    conditioned = estimate_scope(tmp_path, ScopeQuery("death", horizon_hours=1.0), accepted_samples=accepted)
    assert conditioned.predictions["n_samples"].to_list() == [3, 3]
    assert conditioned.ledger(task_exact=True).exact is False


def test_shards_must_share_one_coverage(tmp_path):
    simulate(tmp_path, rows=1, samples=2)
    other = ScopeCoverage(events=(ScopeEvent("death", ("MEDS_DEATH",)),), horizons_hours=(1.0,))
    summary = summarize_trajectory(
        other,
        event_probabilities=np.zeros((1, 1)),
        event_hits=np.zeros((1, 1)),
        step_hours=[0.0],
        covered_hours=1.0,
    )
    with pytest.raises(ValueError, match="different coverage"):
        write_scope_summaries(tmp_path, other, [(0, TIME, 0, summary)], shard="2")


def test_coverage_is_config_serializable_and_maps_codes_to_tokens():
    restored = ScopeCoverage.from_dict(COVERAGE.to_dict())
    assert restored.digest() == COVERAGE.digest()
    vocabulary = {"MEDS_DEATH": 3, "HOSP_DISCHARGE": 7, "ICU_DISCHARGE": 8}
    assert COVERAGE.token_ids_by_event(vocabulary) == ((3,), (7, 8))
    with pytest.raises(ValueError, match="vocabulary"):
        COVERAGE.token_ids_by_event({"MEDS_DEATH": 3})
    with pytest.raises(ValueError, match="increasing"):
        ScopeCoverage(events=COVERAGE.events, horizons_hours=(2.0, 1.0))
