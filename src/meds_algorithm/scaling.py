"""Optional interface for compute-optimal scaling studies (isoFLOP curves, scale-ladder).

A neural algorithm opts in by extending ``ScalableNNConfig`` instead of ``NNConfig``. Its configuration
then states, as functions of itself:

* ``n_params()``: the model size every fit uses, preferably non-embedding parameters (Kaplan et al. 2020:
  cleaner laws at small sizes, where embeddings are a large share);
* ``train_flops_per_token(context)``: training FLOPs (forward and backward) per token at a context length,
  counting all compute, including the output projection;
* ``with_data(prepared_data_dir)``: the configuration completed with what the counts need from the dataset
  (e.g. its vocabulary size), read from a ``preprocess_data`` artifact;
* ``shape``, ``with_shape(hidden, layers)``: the architecture as two labels a scaling tool can tabulate
  and hand back unchanged;
* ``config_for_params(n, **options)``: the algorithm's own rule for an architecture of about ``n``
  parameters;
* ``SCHEDULES``: the learning-rate schedules it can train to a fixed FLOP budget, the first the default.

A *budget run* sets ``train_flops_budget``: the algorithm trains for that many FLOPs under ``schedule``
(no early stopping), evaluates the tuning loss ``budget_evaluations`` times, and writes the curve with
``TrainingCurve`` into its pretrained artifact as ``scaling/run.json``. Tools derive the training data
consumed from FLOPs, so no separate data size is declared. Under an anytime schedule
(``ANYTIME_SCHEDULES``) every evaluation is a finished model at its own FLOPs, so one run serves many
budgets; under any other schedule only the last evaluation is.

Nothing here imports a scaling tool: the run file is plain JSON in scale-ladder's family-neutral
``run.json`` format, with the configuration and cost model added.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

from .configuration import NNConfig

RUN_FILE = Path("scaling") / "run.json"
RUN_SCHEMA_VERSION = 1
# Schedules whose intermediate evaluations are usable as budgets (the names scale-ladder recognizes).
ANYTIME_SCHEDULES = frozenset({"inv_sqrt", "constant_ema", "anytime"})


def is_anytime(schedule: str | None) -> bool:
    return schedule in ANYTIME_SCHEDULES


@dataclass(frozen=True, kw_only=True)
class ScalableNNConfig(NNConfig):
    """``NNConfig`` that a scaling tool can size, cost and run to a FLOP budget.

    ``train_flops_budget`` (None: the algorithm's ordinary training) turns on a budget run. ``schedule``
    (None: the first of ``SCHEDULES``) is its learning-rate schedule and applies only to budget runs.
    ``budget_evaluations`` is how many tuning evaluations a budget run records, the last at the end.

    Subclasses set ``SCHEDULES`` and implement the methods below; ``validate()`` overrides must call
    ``super().validate()``. Document which parameters ``n_params`` counts and how FLOPs are counted, and
    test both against the instantiated network.
    """

    SCHEDULES: ClassVar[tuple[str, ...]] = ()

    train_flops_budget: float | None = None
    schedule: str | None = None
    budget_evaluations: int = 20

    # ---- implemented by the algorithm
    def n_params(self) -> int:
        """Parameters of the network this configuration trains (preferably non-embedding)."""
        raise NotImplementedError

    def with_data(self, prepared_data_dir: Path | str) -> ScalableNNConfig:
        """This configuration completed with the dataset-dependent values the counts need (a vocabulary
        size, say), read from a ``preprocess_data`` artifact. Scaling tools call it before planning runs;
        the default is for counts that depend on the configuration alone."""
        return self

    def train_flops_per_token(self, context: int | None = None) -> float:
        """Training FLOPs (forward and backward) per token at ``context`` (None: ``training_context``)."""
        raise NotImplementedError

    @property
    def training_context(self) -> int:
        """Context length, in the algorithm's units, of a budget run."""
        raise NotImplementedError

    @property
    def shape(self) -> tuple[int, int]:
        """``(hidden, layers)``: labels for the architecture; ``with_shape(*shape)`` must reproduce it."""
        raise NotImplementedError

    def with_shape(self, hidden: int, layers: int) -> ScalableNNConfig:
        """This configuration with the architecture labelled ``(hidden, layers)``, all else unchanged."""
        raise NotImplementedError

    def config_for_params(self, n_params: float, **options: Any) -> ScalableNNConfig:
        """This configuration with the algorithm's architecture closest to ``n_params`` parameters.
        ``options`` are algorithm-defined (an aspect ratio, depth limits); unknown options must raise."""
        raise NotImplementedError

    # ---- derived
    @property
    def budget_mode(self) -> bool:
        return self.train_flops_budget is not None

    @property
    def resolved_schedule(self) -> str | None:
        """The schedule of a budget run; None outside budget mode."""
        if not self.budget_mode:
            return None
        return self.schedule or self.SCHEDULES[0]

    @property
    def anytime(self) -> bool:
        return is_anytime(self.resolved_schedule)

    def validate(self):
        super().validate()
        if not self.SCHEDULES or not all(isinstance(s, str) and s for s in self.SCHEDULES):
            raise TypeError(f"{type(self).__name__}.SCHEDULES must name at least one budget schedule")
        budget = self.train_flops_budget
        if budget is not None and not (math.isfinite(budget) and budget > 0):
            raise ValueError("train_flops_budget must be positive and finite, or None")
        if self.schedule is not None:
            if self.schedule not in self.SCHEDULES:
                raise ValueError(f"schedule must be one of {list(self.SCHEDULES)}")
            if budget is None:
                raise ValueError("schedule applies only to budget runs: set train_flops_budget")
        if self.budget_evaluations < 1:
            raise ValueError("budget_evaluations must be positive")


def budget_steps(budget: float, flops_per_step: float) -> int:
    """Optimizer steps of a budget run at a constant cost per step: the nearest whole number, at least one."""
    if not (flops_per_step > 0 and math.isfinite(flops_per_step)):
        raise ValueError("flops_per_step must be positive and finite")
    return max(1, round(budget / flops_per_step))


def evaluation_steps(total_steps: int, count: int, *, anytime: bool) -> list[int]:
    """Optimizer steps (1-based, after the step) at which a budget run evaluates; ends at ``total_steps``.

    Anytime schedules: log-spaced from the first step, since every evaluation is a budget and budgets are
    compared per decade. Other schedules: evenly spaced (only the last is a budget; the rest show the
    curve). Coinciding steps are merged, so fewer than ``count`` may be returned."""
    if total_steps < 1 or count < 1:
        raise ValueError("total_steps and count must be positive")
    if count == 1:
        return [total_steps]
    if anytime:
        points = {round(math.exp(math.log(total_steps) * i / (count - 1))) for i in range(count)}
    else:
        points = {round(total_steps * (i + 1) / count) for i in range(count)}
    return sorted({min(total_steps, max(1, p)) for p in points} | {total_steps})


class TrainingCurve:
    """The tuning-loss curve of one budget run, written as ``<artifact>/scaling/run.json``.

    ``stages`` lists the run's stages in order, each ``{"hidden", "layers", "seq_len", "flops_frac"}``
    with fractions of the budget summing to one; the default is one stage of the configuration's shape at
    its training context. Call ``record`` after each tuning evaluation with the cumulative training FLOPs
    actually spent, then ``write`` into the output payload directory.
    """

    def __init__(self, config: ScalableNNConfig, *, seed: int, stages: list[dict] | None = None):
        if not isinstance(config, ScalableNNConfig) or not config.budget_mode:
            raise ValueError(
                "TrainingCurve records budget runs: use a ScalableNNConfig with train_flops_budget"
            )
        hidden, layers = config.shape
        self.config, self.seed = config, int(seed)
        default = [
            {"hidden": hidden, "layers": layers, "seq_len": config.training_context, "flops_frac": 1.0}
        ]
        self.stages = [dict(s) for s in stages] if stages else default
        for s in self.stages:
            if set(s) != {"hidden", "layers", "seq_len", "flops_frac"}:
                raise ValueError("each stage needs exactly hidden, layers, seq_len and flops_frac")
        if abs(sum(s["flops_frac"] for s in self.stages) - 1) > 1e-6:
            raise ValueError("stage flops_frac must sum to one")
        self.points: list[dict] = []

    def record(self, flops: float, loss: float, *, tokens: float | None = None, step: int | None = None):
        """One tuning evaluation after ``flops`` cumulative training FLOPs (``tokens`` training tokens,
        ``step`` optimizer steps). A non-finite loss is kept: it is evidence that the run diverged."""
        if not (math.isfinite(flops) and flops > 0):
            raise ValueError("flops must be positive and finite")
        if self.points and flops <= self.points[-1]["flops"]:
            raise ValueError("evaluation FLOPs must increase")
        self.points.append({"flops": float(flops), "loss": float(loss), "tokens": tokens, "step": step})

    def to_dict(self) -> dict:
        c = self.config
        return {
            "schema_version": RUN_SCHEMA_VERSION,
            # scale-ladder's family-neutral fields
            "stages": self.stages,
            "lr": c.learning_rate,
            "seed": self.seed,
            "budget": c.train_flops_budget,
            "options": {"schedule": c.resolved_schedule},
            "curve": [[p["flops"], p["loss"], p["tokens"], p["step"]] for p in self.points],
            # the cost model and configuration behind them
            "curve_columns": ["flops", "loss", "tokens", "step"],
            "anytime": c.anytime,
            "n_params": c.n_params(),
            "flops_per_token": c.train_flops_per_token(),
            "config_type": f"{type(c).__module__}.{type(c).__qualname__}",
            "config": c.to_dict(),
        }

    def write(self, directory: Path | str) -> Path:
        """Write ``directory/scaling/run.json`` (``directory``: the step's output payload directory)."""
        if not self.points:
            raise ValueError("no evaluations recorded")
        path = Path(directory) / RUN_FILE
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=1), encoding="utf-8")
        return path


def read_training_curve(artifact_dir: Path | str) -> dict:
    """The ``run.json`` of a budget run's artifact directory (or the run file itself)."""
    path = Path(artifact_dir)
    if path.is_dir():
        path = path / RUN_FILE
    run = json.loads(path.read_text(encoding="utf-8"))
    if run.get("schema_version") != RUN_SCHEMA_VERSION:
        raise ValueError(f"{path}: unsupported scaling run schema {run.get('schema_version')!r}")
    return run
