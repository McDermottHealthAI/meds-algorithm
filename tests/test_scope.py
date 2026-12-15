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
    ScopeSummaries,
    estimate_scope,
    event_from_aces_predicate,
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
    return records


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
            "sample_index": list(range(5)) * 2,  # Int64, cast to the stored dtype
            "accepted": [True, False, True, False, True] * 2,
        }
    )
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


def gap_accepted(records, hours):
    """The task's gap criterion: neither death nor discharge at or before ``hours`` (one step per hour)."""
    rows = [
        (subject, time, sample, bool(((summary.first_hit_step < 0) | (summary.first_hit_step > hours)).all()))
        for subject, time, sample, summary in records
    ]
    return pl.DataFrame(
        rows, schema=["subject_id", "prediction_time", "sample_index", "accepted"], orient="row"
    )


def test_window_starting_after_the_prediction_time_matches_first_24h_layout(tmp_path):
    """Like mortality/in_icu/first_24h: a gap with no death or discharge, then death before discharge."""
    records = simulate(tmp_path, ended=True)
    p_death, p_discharge = 0.04, 0.08
    query = ScopeQuery("death", end_events=("discharge",), start_hours=2.0)
    with pytest.raises(ScopeCoverageError, match="before the window start"):
        estimate_scope(tmp_path, query)
    estimate = estimate_scope(tmp_path, query, accepted_samples=gap_accepted(records, 2))
    survive = 1 - p_death - p_discharge
    truth = p_death * sum(survive**t for t in range(9))  # steps 3..11 after a clean gap (memoryless)
    assert estimate.predictions["scope_mean"].mean() == pytest.approx(truth, abs=0.005)
    assert estimate.predictions["mc_mean"].mean() == pytest.approx(truth, abs=0.02)
    assert "(prediction_time + 2h, first of" in estimate.decoded_quantity()
    with pytest.raises(ScopeCoverageError, match="window start"):
        estimate_scope(tmp_path, ScopeQuery("death", start_hours=1.5, end_events=("discharge",)))


def test_summaries_open_once_read_only_needed_events_and_accept_other_key_dtypes(tmp_path):
    simulate(tmp_path, rows=3, samples=5)
    index = pl.DataFrame(
        {"subject_id": pl.Series([0, 2], dtype=pl.Int32), "prediction_time": [TIME, TIME]}
    ).with_columns(pl.col("prediction_time").cast(pl.Datetime("ns")))
    summaries = ScopeSummaries.open(tmp_path, events=["death"], index=index)
    assert "cumulative__discharge" not in summaries.frame.columns
    one = summaries.estimate(ScopeQuery("death", horizon_hours=1.0))
    two = summaries.estimate(ScopeQuery("death", horizon_hours=2.0))
    assert one.predictions.height == two.predictions.height == 2
    assert (two.predictions["scope_mean"] >= one.predictions["scope_mean"]).all()
    with pytest.raises(ScopeCoverageError, match="not loaded"):
        summaries.estimate(ScopeQuery("discharge", horizon_hours=1.0))


MEDS_DEV_PREDICATES = {
    "icu_admission": {"code": {"regex": "^ICU_ADMISSION//"}},
    "icu_discharge": {"code": "ICU_DISCHARGE//MICU"},
    "death": {"code": {"regex": "MEDS_DEATH.*"}},
    "discharge_or_death": {"expr": "or(icu_discharge, death)"},
    "unbound": "???",
    "low_sodium": {"code": "LAB//SODIUM", "value_max": 135},
    "both": {"expr": "and(icu_discharge, death)"},
}
VOCABULARY = [
    "MEDS_DEATH",
    "MEDS_DEATH//CARDIAC",
    "ICU_DISCHARGE//MICU",
    "ICU_ADMISSION//MICU",
    "LAB//SODIUM",
]


def test_aces_predicates_expand_to_events_like_aces_matches_codes():
    assert event_from_aces_predicate("death", MEDS_DEV_PREDICATES, VOCABULARY).codes == (
        "MEDS_DEATH",
        "MEDS_DEATH//CARDIAC",
    )
    union = event_from_aces_predicate("discharge_or_death", MEDS_DEV_PREDICATES, VOCABULARY, name="end")
    assert union.name == "end"
    assert union.codes == ("ICU_DISCHARGE//MICU", "MEDS_DEATH", "MEDS_DEATH//CARDIAC")
    for predicate, message in [
        ("unbound", "unbound"),
        ("low_sodium", "value_max"),
        ("both", "conjunction"),
        ("missing", "not defined"),
    ]:
        with pytest.raises(ScopeCoverageError, match=message):
            event_from_aces_predicate(predicate, MEDS_DEV_PREDICATES, VOCABULARY)
    with pytest.raises(ScopeCoverageError, match="matches no code"):
        event_from_aces_predicate("icu_admission", MEDS_DEV_PREDICATES, ["MEDS_DEATH"])
