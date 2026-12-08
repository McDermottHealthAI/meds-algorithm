"""Algorithm-reported run facts: compute, training outcome and opt-in top features.

Algorithm code calls ``report_compute``, ``report_training`` and ``report_top_features`` while a command
runs. ``measured_artifact`` opens a collector for the command, and whatever was reported is written under
the manifest's top-level ``reported`` key. The key is absent when nothing was reported.

Calls outside a running command (unit tests, notebooks) have nothing to report to: they emit a
``RuntimeWarning`` and do nothing. Invalid values raise ``ValueError``/``TypeError`` in every case, so a
mistake shows up the first time the call runs, not only under the runner.

The collector is process-wide (a stack, innermost command wins), so worker threads may report. Separate
worker processes cannot: report from the process that runs the command.
"""

from __future__ import annotations

import math
import threading
import warnings
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from numbers import Integral, Real
from typing import Any

TRAINING_STATUSES = frozenset(
    {"converged", "max_iter", "early_stopped", "diverged", "nan_loss", "not_applicable"}
)
FLOPS_METHODS = frozenset({"analytic", "profiler", "estimate"})
# Privacy floor: a feature must be observed in at least this many subjects before it can be named.
MIN_FEATURE_SUBJECTS = 20

_lock = threading.Lock()
_stack: list[dict[str, Any]] = []


@contextmanager
def collecting_reports() -> Iterator[dict[str, Any]]:
    """Collect reports made while the block runs; the yielded mapping holds the ``reported`` sections."""
    reports: dict[str, Any] = {}
    with _lock:
        _stack.append(reports)
    try:
        yield reports
    finally:
        with _lock:
            # Remove this collector even if an inner one leaked, so later commands start clean.
            for index in range(len(_stack) - 1, -1, -1):
                if _stack[index] is reports:
                    del _stack[index:]
                    break


def _record(section: str, value: Any) -> None:
    with _lock:
        if not _stack:
            reports = None
        else:
            reports = _stack[-1]
            reports[section] = value
    if reports is None:
        warnings.warn(
            f"meds_algorithm.report_{section} was called outside a running command; nothing was recorded",
            RuntimeWarning,
            stacklevel=3,
        )


def _count(name: str, value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer or None")
    return int(value)


def _flops(name: str, value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a finite nonnegative number or None")
    return float(value)


def report_compute(
    flops_total: float | None = None,
    flops_per_sample: float | None = None,
    *,
    method: str,
) -> None:
    """Report floating-point operations for this command.

    ``method`` says how they were obtained: ``analytic`` (a formula over parameters and tokens, preferred),
    ``profiler`` (counted, e.g. ``torch.utils.flop_counter.FlopCounterMode``) or ``estimate`` (rough).
    At least one of ``flops_total`` and ``flops_per_sample`` is required. A later call replaces the
    earlier one.
    """
    if method not in FLOPS_METHODS:
        raise ValueError(f"method must be one of {sorted(FLOPS_METHODS)}, got {method!r}")
    total = _flops("flops_total", flops_total)
    per_sample = _flops("flops_per_sample", flops_per_sample)
    if total is None and per_sample is None:
        raise ValueError("report_compute needs flops_total, flops_per_sample or both")
    _record("compute", {"flops": {"total": total, "per_sample": per_sample, "method": method}})


def report_training(
    status: str,
    n_iterations: int | None = None,
    best_iteration: int | None = None,
) -> None:
    """Report how training ended.

    ``status`` is one of ``converged``, ``max_iter``, ``early_stopped``, ``diverged``, ``nan_loss`` or
    ``not_applicable``. Iterations are whatever the algorithm counts (epochs, boosting rounds, solver
    iterations); say which in the algorithm's documentation. A later call replaces the earlier one.
    """
    if status not in TRAINING_STATUSES:
        raise ValueError(f"status must be one of {sorted(TRAINING_STATUSES)}, got {status!r}")
    iterations = _count("n_iterations", n_iterations)
    best = _count("best_iteration", best_iteration)
    if iterations is not None and best is not None and best > iterations:
        raise ValueError("best_iteration cannot exceed n_iterations")
    _record("training", {"status": status, "n_iterations": iterations, "best_iteration": best})


def _significant(value: float, digits: int = 4) -> float:
    return float(f"{value:.{digits}g}")


def report_top_features(
    features: Iterable[tuple[str, float, int]],
    *,
    top_k: int = 20,
    min_subjects: int = MIN_FEATURE_SUBJECTS,
) -> None:
    """Report the most important features by code. Opt-in: call it only when the run enables it.

    ``features`` yields ``(code, importance, n_subjects)``: ``n_subjects`` is the number of distinct
    training subjects with the code. Features seen in fewer than ``min_subjects`` subjects are dropped
    before ranking, so a rare code can never be named. The rest are ranked by absolute importance (ties by
    code), the first ``top_k`` are kept and importance is rounded to 4 significant digits. ``n_subjects``
    is never written. ``min_subjects`` cannot go below the privacy floor of 20. A later call replaces the
    earlier one.
    """
    if isinstance(top_k, bool) or not isinstance(top_k, Integral) or top_k < 1:
        raise ValueError("top_k must be a positive integer")
    if isinstance(min_subjects, bool) or not isinstance(min_subjects, Integral):
        raise ValueError("min_subjects must be an integer")
    if min_subjects < MIN_FEATURE_SUBJECTS:
        raise ValueError(f"min_subjects cannot be below the privacy floor of {MIN_FEATURE_SUBJECTS}")
    kept: list[tuple[str, float]] = []
    seen: set[str] = set()
    for item in features:
        try:
            code, importance, n_subjects = item
        except (TypeError, ValueError) as error:
            raise TypeError("features must yield (code, importance, n_subjects) triples") from error
        if not isinstance(code, str) or not code:
            raise ValueError("feature codes must be nonempty strings")
        if code in seen:
            raise ValueError(f"feature code {code!r} appears more than once")
        seen.add(code)
        if isinstance(importance, bool) or not isinstance(importance, Real) or not math.isfinite(importance):
            raise ValueError(f"importance of {code!r} must be a finite number")
        count = _count("n_subjects", n_subjects)
        if count is None:
            raise ValueError(f"n_subjects of {code!r} is required")
        if count >= min_subjects:
            kept.append((code, float(importance)))
    kept.sort(key=lambda feature: (-abs(feature[1]), feature[0]))
    _record(
        "top_features",
        {
            "config": {"min_subjects": int(min_subjects), "top_k": int(top_k)},
            "features": [
                {"rank": rank, "code": code, "importance": _significant(importance)}
                for rank, (code, importance) in enumerate(kept[:top_k], start=1)
            ],
        },
    )
