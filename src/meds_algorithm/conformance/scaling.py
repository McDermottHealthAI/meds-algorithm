"""Checks for the optional scaling interface (``meds_algorithm.scaling``).

``assert_scaling_interface`` needs no training and runs in the shared suite for every
``ScalableNNConfig`` an algorithm lists. ``assert_training_curve`` checks the ``scaling/run.json`` of a
budget run; an algorithm calls it from its own test after a small budget run, since only the algorithm
knows how to run one cheaply.
"""

from __future__ import annotations

import math
from dataclasses import replace
from itertools import pairwise
from pathlib import Path

from ..scaling import RUN_FILE, ScalableNNConfig, read_training_curve


def assert_scaling_interface(config: ScalableNNConfig, tmp_path: Path | None = None) -> None:
    """Consistency of the scaling methods of ``config``: positive sizes and costs, shape labels that
    round-trip, longer contexts costing no less, budget runs that validate and serialize, and a
    ``config_for_params`` that follows its target."""
    assert isinstance(config, ScalableNNConfig), f"{type(config).__name__} is not a ScalableNNConfig"
    n = config.n_params()
    assert isinstance(n, int) and n > 0, f"n_params() must be a positive int, got {n!r}"
    context = config.training_context
    assert isinstance(context, int) and context > 0, (
        f"training_context must be a positive int, got {context!r}"
    )
    flops = config.train_flops_per_token()
    assert math.isfinite(flops) and flops > 0, f"train_flops_per_token() must be positive, got {flops!r}"
    assert config.train_flops_per_token(context) == flops, (
        "train_flops_per_token() must default to the context"
    )
    assert config.train_flops_per_token(2 * context) >= flops, (
        "a longer context cannot cost fewer FLOPs/token"
    )

    hidden, layers = config.shape
    same = config.with_shape(hidden, layers)
    assert type(same) is type(config), "with_shape must return the same configuration type"
    assert same.shape == (hidden, layers), f"with_shape{(hidden, layers)} gives shape {same.shape}"
    assert same.n_params() == n, "with_shape(*shape) must keep the parameter count"

    for schedule in config.SCHEDULES:
        budgeted = replace(config, train_flops_budget=1e15, schedule=schedule)
        assert budgeted.budget_mode and budgeted.resolved_schedule == schedule
        if tmp_path is not None:
            path = budgeted.save(Path(tmp_path) / f"scaling-{schedule}.json")
            assert type(config).load(path) == budgeted

    sized = config.config_for_params(n)
    assert type(sized) is type(config), "config_for_params must return the same configuration type"
    assert abs(math.log(sized.n_params() / n)) < math.log(2), (
        f"config_for_params({n}) gives {sized.n_params()} parameters (more than 2x away)"
    )
    counts = [config.config_for_params(n * 10**k).n_params() for k in (-1, 0, 1)]
    assert counts == sorted(counts), f"config_for_params is not monotone: {counts}"
    assert counts[-1] > counts[0], "config_for_params ignores its target"


def assert_training_curve(artifact_dir: Path | str, *, tolerance: float = 0.02) -> dict:
    """The ``scaling/run.json`` of a finished budget run: readable, increasing FLOPs, finite losses, a
    last evaluation within ``tolerance`` of the budget (what scale-ladder requires to use a fixed-schedule
    run), and stage fractions summing to one. Returns the run."""
    path = Path(artifact_dir)
    assert (path / RUN_FILE).is_file() if path.is_dir() else path.is_file(), f"missing {RUN_FILE} in {path}"
    run = read_training_curve(path)
    for key in (
        "stages",
        "lr",
        "seed",
        "budget",
        "options",
        "curve",
        "n_params",
        "flops_per_token",
        "config",
    ):
        assert key in run, f"run.json lacks {key}"
    curve = run["curve"]
    assert curve, "no evaluations"
    flops = [point[0] for point in curve]
    assert all(b > a for a, b in pairwise(flops)), "evaluation FLOPs do not increase"
    assert all(math.isfinite(point[1]) for point in curve), "non-finite tuning loss"
    assert abs(flops[-1] / run["budget"] - 1) <= tolerance, (
        f"last evaluation at {flops[-1] / run['budget']:.1%} of the budget"
    )
    assert abs(sum(s["flops_frac"] for s in run["stages"]) - 1) < 1e-6, "stage fractions do not sum to one"
    assert run["options"].get("schedule"), "run.json lacks its schedule"
    return run
