"""Checks that an algorithm's own SCOPE accumulator (GPU, inside a sampler) matches the reference."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

from .scope import ScopeAccumulator, ScopeCoverage, ScopeEvent, summarize_trajectory

DEFAULT_COVERAGE = ScopeCoverage(
    events=(
        ScopeEvent("death", ("DEATH",)),
        ScopeEvent("discharge", ("DISCHARGE",)),
        ScopeEvent("sepsis", ("SEPSIS_A", "SEPSIS_B")),
    ),
    horizons_hours=(2.0, 6.0, 24.0),
    window_end_events=("discharge", "death"),
)


def assert_accumulator_matches_reference(
    make_accumulator: Callable[[ScopeCoverage, int], Any],
    *,
    coverage: ScopeCoverage = DEFAULT_COVERAGE,
    to_backend: Callable[[Any], Any] = lambda array: array,
    to_numpy: Callable[[Any], Any] | None = None,
    rows: int = 9,
    max_steps: int = 60,
    seed: int = 0,
) -> None:
    """Run random batches through ``make_accumulator(coverage, rows)`` and the reference, and compare.

    The candidate needs ``update(rows, event_probabilities, sampled_events, step_hours)`` and
    ``finish(covered_hours)`` returning an object with ``cumulative``, ``boundary_step``,
    ``first_hit_step`` and ``covered_hours``. ``to_backend`` converts each numpy input (e.g.
    ``torch.as_tensor``); ``to_numpy`` converts outputs back (default ``numpy.asarray``). Rows stop at
    different steps, some run past every horizon, some sample several events, and some sample nothing.
    Each reference row is also checked against ``summarize_trajectory``.
    """
    import numpy as np

    to_numpy = to_numpy or np.asarray
    rng = np.random.default_rng(seed)
    n_events = len(coverage.events)
    lengths = rng.integers(0, max_steps + 1, rows)
    lengths[0], lengths[-1] = 0, max_steps
    probabilities = rng.random((rows, max_steps, n_events)) * 0.05
    sampled = rng.random((rows, max_steps, n_events)) < 0.03
    gaps = np.where(rng.random((rows, max_steps)) < 0.7, 0.0, rng.random((rows, max_steps)) * 3.0)
    hours = np.cumsum(gaps, axis=1)
    covered = np.where(rng.random(rows) < 0.5, math.inf, hours[:, -1])

    reference = ScopeAccumulator(coverage, rows)
    candidate = make_accumulator(coverage, rows)
    for step in range(max_steps):
        active = np.flatnonzero(lengths > step)
        if not len(active):
            break
        arguments = (active, probabilities[active, step], sampled[active, step], hours[active, step])
        reference.update(*arguments)
        candidate.update(*(to_backend(argument) for argument in arguments))
    expected = reference.finish(covered)
    actual = candidate.finish(to_backend(covered))

    for name in ("boundary_step", "first_hit_step"):
        np.testing.assert_array_equal(
            np.asarray(to_numpy(getattr(actual, name))), getattr(expected, name), err_msg=name
        )
    np.testing.assert_allclose(
        np.asarray(to_numpy(actual.cumulative), dtype=np.float64),
        expected.cumulative,
        rtol=1e-5,
        atol=1e-6,
        err_msg="cumulative",
    )
    np.testing.assert_array_equal(np.asarray(to_numpy(actual.covered_hours)), expected.covered_hours)

    for row in range(rows):
        steps = lengths[row]
        offline = summarize_trajectory(
            coverage,
            event_probabilities=probabilities[row, :steps],
            event_hits=sampled[row, :steps],
            step_hours=hours[row, :steps],
            covered_hours=float(covered[row]),
        )
        online = expected.summary(row)
        np.testing.assert_array_equal(online.boundary_step, offline.boundary_step, err_msg=f"row {row}")
        np.testing.assert_array_equal(online.first_hit_step, offline.first_hit_step, err_msg=f"row {row}")
        np.testing.assert_allclose(online.cumulative, offline.cumulative, rtol=1e-5, atol=1e-6)
