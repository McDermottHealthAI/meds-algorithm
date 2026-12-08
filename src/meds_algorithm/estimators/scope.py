"""SCOPE estimates from compact, task-independent trajectory summaries.

SCOPE (Sum of Conditional Outcome Probability Estimator, arXiv:2602.03730) replaces the 0/1 label of each
sampled future with the sum of the model's next-step probabilities of the target event, up to and including
the event's first occurrence inside the label window. Averaged over samples, it estimates the same
probability as plain Monte Carlo (MC) with lower variance.

Truncating an unstopped sample at the first occurrence of an event yields a sample from the same
distribution as a run that had stopped there. So one set of task-independent samples serves every
declared event. ``infer_trajectories`` summarizes each sample while it generates, without seeing any task:

- **events** are named sets of MEDS codes declared in the algorithm configuration;
- **boundaries** are the steps where a label window may end: each horizon of a declared grid measured from
  the prediction time, the first occurrence of each declared window-ending event, and the end of the sample;
- for each event *k* and boundary *b*, the summary stores ``C_k(b)``: the sum of ``P(event k at step t)`` over
  steps ``t <= b`` and ``t <=`` the first occurrence of *k*.

``C_k`` is nondecreasing, so a window ending at the first of several boundaries has
``C_k(min(b_1, b_2, ...)) == min(C_k(b_1), C_k(b_2), ...)``. A prediction step then answers any covered
``(event, horizon, end events)`` query from stored values alone, without the model.

Storage is ``K x (H + E + 1)`` floats per sample (events x boundaries) instead of one probability per
generated step and code. Unbiasedness requires that whether a step lies inside the window is known before
that step is sampled; horizons measured from the prediction time and windows ending at a generated event
both satisfy this. A window starting at a declared horizon after the prediction time is answered as
``C_k(end) - C_k(start)``. That needs the event, and any window-ending event, to be absent before the
start, which the task's own criteria on that period usually guarantee (rejected samples are passed as
``accepted_samples``). Samples where it does not hold raise rather than being silently miscounted.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from ..serialization import Serializable
from ..tasks.spec import INDEX_COLUMNS, PREDICTED_PROBABILITY, RelaxationLedger

if TYPE_CHECKING:
    import numpy as np
    import polars as pl

SUMMARY_DIRNAME = "scope_summaries"
COVERAGE_FILENAME = "coverage.json"
SAMPLE_COLUMN = "sample_index"
SUMMARY_SCHEMA_VERSION = 1
_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")
_HORIZON_TOLERANCE = 1e-9


class ScopeCoverageError(ValueError):
    """The summaries cannot answer the query; the prediction command must fail rather than guess."""


@dataclass(frozen=True)
class ScopeEvent(Serializable):
    """A named set of MEDS codes whose first occurrence is tracked in every sample."""

    name: str
    codes: tuple[str, ...]

    def validate(self):
        if not _NAME.match(self.name):
            raise ValueError(f"event name {self.name!r} must start with a letter and use [A-Za-z0-9_]")
        if not self.codes or any(not code.strip() for code in self.codes):
            raise ValueError(f"event {self.name} needs at least one nonempty code")
        if len(set(self.codes)) != len(self.codes):
            raise ValueError(f"event {self.name} repeats a code")


@dataclass(frozen=True)
class ScopeCoverage(Serializable):
    """What the summaries can answer. Declare it in the algorithm configuration, before generation.

    ``horizons_hours`` are measured from the prediction time. ``window_end_events`` names the declared events
    whose first occurrence may close a window, such as ICU discharge in "death before ICU discharge".
    """

    events: tuple[ScopeEvent, ...]
    horizons_hours: tuple[float, ...] = ()
    window_end_events: tuple[str, ...] = ()

    def validate(self):
        names = [event.name for event in self.events]
        if not names:
            raise ValueError("SCOPE coverage needs at least one event")
        if len(set(names)) != len(names):
            raise ValueError("SCOPE event names must be unique")
        horizons = list(self.horizons_hours)
        if any(h <= 0 or not math.isfinite(h) for h in horizons) or horizons != sorted(set(horizons)):
            raise ValueError("horizons_hours must be positive, finite, strictly increasing")
        if unknown := set(self.window_end_events) - set(names):
            raise ValueError(f"window_end_events are not declared events: {sorted(unknown)}")
        if len(set(self.window_end_events)) != len(self.window_end_events):
            raise ValueError("window_end_events repeats an event")

    @property
    def event_names(self) -> tuple[str, ...]:
        return tuple(event.name for event in self.events)

    @property
    def boundaries(self) -> tuple[str, ...]:
        """Boundary labels in storage order: horizons, window-ending events, then the end of the sample."""
        return (
            *(f"horizon:{h:g}h" for h in self.horizons_hours),
            *(f"event:{name}" for name in self.window_end_events),
            "end",
        )

    def event(self, name: str) -> ScopeEvent:
        for event in self.events:
            if event.name == name:
                return event
        raise ScopeCoverageError(f"event {name!r} is not covered; declared events: {list(self.event_names)}")

    def digest(self) -> str:
        canonical = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return f"sha256:{hashlib.sha256(canonical.encode()).hexdigest()}"

    def token_ids_by_event(self, vocabulary: Mapping[str, int]) -> tuple[tuple[int, ...], ...]:
        """Token ids of each event's codes, in event order; fails if the vocabulary lacks a code."""
        result = []
        for event in self.events:
            if missing := [code for code in event.codes if code not in vocabulary]:
                raise ValueError(f"event {event.name} codes are not in the vocabulary: {missing}")
            result.append(tuple(vocabulary[code] for code in event.codes))
        return tuple(result)


@dataclass(frozen=True)
class TrajectorySummary:
    """One sample's summary. ``K`` events, ``B`` boundaries (``ScopeCoverage.boundaries``).

    ``cumulative[k, b]`` is ``C_k`` at boundary *b*. ``boundary_step[b]`` is the last step inside boundary *b*
    (-1 when no step is). ``first_hit_step[k]`` is the first step emitting event *k* (-1 if never).
    ``covered_hours`` is how far past the prediction time the sample is complete: ``inf`` when the sample
    ended naturally (end of record), the generation horizon or the last generated time when it was cut.
    """

    cumulative: np.ndarray
    boundary_step: np.ndarray
    first_hit_step: np.ndarray
    covered_hours: float


def summarize_trajectory(
    coverage: ScopeCoverage,
    *,
    event_probabilities: np.ndarray,
    event_hits: np.ndarray,
    step_hours: np.ndarray,
    covered_hours: float,
) -> TrajectorySummary:
    """Summarize one generated sample of ``L`` steps.

    Args:
        event_probabilities: ``(L, K)``; ``[t, k]`` is the model's probability that step *t* emits any code of
            event *k*, given the steps before it: the sum of the event's token probabilities from the logits
            the sampler already computed.
        event_hits: ``(L, K)`` booleans; whether the token actually sampled at step *t* belongs to event *k*.
        step_hours: ``(L,)`` hours after the prediction time that an event emitted at step *t* would carry.
            It must depend only on steps before *t* and be nondecreasing, as with time-interval tokens.
        covered_hours: see ``TrajectorySummary``; pass ``math.inf`` for a sample that ended naturally.
    """
    import numpy as np

    probabilities = np.asarray(event_probabilities, dtype=np.float64)
    hits = np.asarray(event_hits, dtype=bool)
    hours = np.asarray(step_hours, dtype=np.float64)
    n_events = len(coverage.events)
    if probabilities.ndim != 2 or probabilities.shape[1] != n_events or hits.shape != probabilities.shape:
        raise ValueError(f"event_probabilities and event_hits must both have shape (steps, {n_events})")
    if hours.shape != (probabilities.shape[0],):
        raise ValueError("step_hours must have one value per step")
    if not np.isfinite(probabilities).all() or (probabilities < 0).any() or (probabilities > 1 + 1e-6).any():
        raise ValueError("event probabilities must be finite and in [0, 1]")
    if not np.isfinite(hours).all() or (hours < 0).any() or (np.diff(hours) < 0).any():
        raise ValueError("step_hours must be finite, nonnegative and nondecreasing")
    if math.isnan(covered_hours) or covered_hours < 0:
        raise ValueError("covered_hours must be nonnegative (math.inf for a naturally ended sample)")

    steps = probabilities.shape[0]
    first_hit = np.where(hits.any(axis=0), hits.argmax(axis=0), -1).astype(np.int64)
    # Only steps up to and including an event's first occurrence count towards its sum.
    keep = (first_hit < 0) | (np.arange(steps)[:, None] <= first_hit[None, :])
    running = np.cumsum(np.where(keep, probabilities, 0.0), axis=0)

    horizon_steps = np.searchsorted(hours, np.asarray(coverage.horizons_hours), side="right") - 1
    event_index = {name: k for k, name in enumerate(coverage.event_names)}
    end_steps = [
        first_hit[event_index[name]] if first_hit[event_index[name]] >= 0 else steps - 1
        for name in coverage.window_end_events
    ]
    boundary_step = np.asarray([*horizon_steps, *end_steps, steps - 1], dtype=np.int64)
    cumulative = np.zeros((n_events, len(boundary_step)), dtype=np.float64)
    reached = boundary_step >= 0
    cumulative[:, reached] = running[boundary_step[reached]].T
    return TrajectorySummary(
        cumulative=cumulative.astype(np.float32),
        boundary_step=boundary_step.astype(np.int32),
        first_hit_step=first_hit.astype(np.int32),
        covered_hours=float(covered_hours),
    )


_UNBOUND = "???"
_EXPRESSION = re.compile(r"^\s*(and|or)\s*\((.*)\)\s*$", re.DOTALL)


def event_from_aces_predicate(
    predicate: str,
    predicates: Mapping[str, Any],
    vocabulary: Iterable[str],
    *,
    name: str | None = None,
) -> ScopeEvent:
    """Expand an ACES predicate into a ``ScopeEvent`` over the codes of ``vocabulary``.

    Follows ACES matching: ``code: X`` is equality, ``code: {any: [...]}`` membership and
    ``code: {regex: R}`` a regex *search* (``str.contains``). ``expr: or(a, b)`` takes the union.
    Raises ``ScopeCoverageError`` for what a code set cannot express: value or other-column constraints,
    ``and(...)``, and predicates left unbound (``???``) without the dataset predicates file.
    """
    codes = sorted(_expand_predicate(predicate, predicates, tuple(vocabulary), ()))
    if not codes:
        raise ScopeCoverageError(f"predicate {predicate!r} matches no code in the vocabulary")
    return ScopeEvent(name or predicate, tuple(codes))


def _expand_predicate(
    predicate: str, predicates: Mapping[str, Any], vocabulary: tuple[str, ...], seen: tuple[str, ...]
) -> set[str]:
    if predicate in seen:
        raise ValueError(f"predicate {predicate!r} is defined in terms of itself")
    if predicate not in predicates:
        raise ScopeCoverageError(f"predicate {predicate!r} is not defined")
    spec = predicates[predicate]
    if spec == _UNBOUND or spec is None:
        raise ScopeCoverageError(f"predicate {predicate!r} is unbound; supply the dataset predicates file")
    if not isinstance(spec, Mapping):
        raise ScopeCoverageError(f"predicate {predicate!r} has an unsupported form: {spec!r}")
    if "expr" in spec:
        match = _EXPRESSION.match(str(spec["expr"]))
        if not match:
            raise ScopeCoverageError(
                f"predicate {predicate!r} has an unsupported expression {spec['expr']!r}"
            )
        if match.group(1) == "and":
            raise ScopeCoverageError(
                f"predicate {predicate!r} is a conjunction; a SCOPE event is a set of alternative codes"
            )
        parts = [part.strip() for part in match.group(2).split(",") if part.strip()]
        return set().union(
            *(_expand_predicate(part, predicates, vocabulary, (*seen, predicate)) for part in parts)
        )
    if extra := set(spec) - {"code"}:
        raise ScopeCoverageError(
            f"predicate {predicate!r} also constrains {sorted(extra)}; map value bins to codes in the adapter"
        )
    code = spec.get("code")
    if isinstance(code, str):
        if code == _UNBOUND:
            raise ScopeCoverageError(
                f"predicate {predicate!r} is unbound; supply the dataset predicates file"
            )
        return {code} & set(vocabulary)
    if isinstance(code, Mapping) and set(code) == {"any"}:
        return set(code["any"]) & set(vocabulary)
    if isinstance(code, Mapping) and set(code) == {"regex"}:
        pattern = re.compile(code["regex"])
        return {item for item in vocabulary if pattern.search(item)}
    raise ScopeCoverageError(f"predicate {predicate!r} has an unsupported code specification: {code!r}")


def _cumulative_column(event: str) -> str:
    return f"cumulative__{event}"


def write_scope_summaries(
    directory: Path | str,
    coverage: ScopeCoverage,
    rows: Iterable[tuple[int, datetime, int, TrajectorySummary]],
    *,
    shard: str,
) -> Path:
    """Write ``(subject_id, prediction_time, sample_index, summary)`` rows to ``scope_summaries/<shard>``.

    ``directory`` is the trajectories artifact's staging directory. The coverage file is written once and
    every later shard must use the same coverage. Each event gets its own column, so a query reads only
    the events it uses.
    """
    import numpy as np
    import polars as pl

    root = Path(directory) / SUMMARY_DIRNAME
    root.mkdir(parents=True, exist_ok=True)
    coverage_path = root / COVERAGE_FILENAME
    if coverage_path.exists():
        if read_scope_coverage(directory).digest() != coverage.digest():
            raise ValueError(f"{coverage_path} declares different coverage than this shard")
    else:
        envelope = {
            "schema_version": SUMMARY_SCHEMA_VERSION,
            "digest": coverage.digest(),
            "boundaries": list(coverage.boundaries),
            "coverage": coverage.to_dict(),
        }
        coverage_path.write_text(json.dumps(envelope, sort_keys=True, indent=2), encoding="utf-8")

    rows = list(rows)
    if not rows:
        raise ValueError("a summary shard needs at least one sample")
    n_events, n_boundaries = len(coverage.events), len(coverage.boundaries)
    for *_, summary in rows:
        if summary.cumulative.shape != (n_events, n_boundaries):
            raise ValueError("summary shape does not match the declared coverage")
    cumulative = np.stack([row[3].cumulative for row in rows]).astype(np.float32)
    data: dict[str, Any] = {
        "subject_id": pl.Series([row[0] for row in rows], dtype=pl.Int64),
        "prediction_time": pl.Series([row[1] for row in rows], dtype=pl.Datetime("us")),
        SAMPLE_COLUMN: pl.Series([row[2] for row in rows], dtype=pl.Int32),
        "covered_hours": pl.Series([row[3].covered_hours for row in rows], dtype=pl.Float64),
        "first_hit_step": np.stack([row[3].first_hit_step for row in rows]),
        "boundary_step": np.stack([row[3].boundary_step for row in rows]),
    }
    for k, name in enumerate(coverage.event_names):
        data[_cumulative_column(name)] = np.ascontiguousarray(cumulative[:, k, :])
    path = root / f"{shard}.parquet"
    pl.DataFrame(data).write_parquet(path)
    return path


def read_scope_coverage(directory: Path | str) -> ScopeCoverage:
    path = Path(directory) / SUMMARY_DIRNAME / COVERAGE_FILENAME
    if not path.is_file():
        raise ScopeCoverageError(
            f"{directory} has no SCOPE summaries ({SUMMARY_DIRNAME}/{COVERAGE_FILENAME})"
        )
    envelope = json.loads(path.read_text(encoding="utf-8"))
    if envelope.get("schema_version") != SUMMARY_SCHEMA_VERSION:
        raise ScopeCoverageError(f"unsupported SCOPE summary schema in {path}")
    coverage = ScopeCoverage.from_dict(envelope["coverage"])
    if coverage.digest() != envelope.get("digest") or list(coverage.boundaries) != envelope.get("boundaries"):
        raise ScopeCoverageError(f"{path} digest or boundaries do not match its coverage")
    return coverage


@dataclass(frozen=True)
class ScopeQuery(Serializable):
    """What the task adapter asks: P(first ``target`` in (window start, window end]).

    The window starts at the prediction time, or ``start_hours`` after it (a declared horizon). It ends at
    ``horizon_hours`` after the prediction time or at the first of ``end_events``, whichever comes first.
    With neither, it ends with the sample, which needs naturally ended samples.
    """

    target: str
    horizon_hours: float | None = None
    end_events: tuple[str, ...] = ()
    start_hours: float | None = None

    def validate(self):
        for name in ("horizon_hours", "start_hours"):
            value = getattr(self, name)
            if value is not None and (value <= 0 or not math.isfinite(value)):
                raise ValueError(f"{name} must be positive and finite")
        if (
            self.start_hours is not None
            and self.horizon_hours is not None
            and self.start_hours >= self.horizon_hours
        ):
            raise ValueError("start_hours must be before horizon_hours")
        if len(set(self.end_events)) != len(self.end_events):
            raise ValueError("end_events repeats an event")

    @property
    def events(self) -> tuple[str, ...]:
        return (self.target, *(name for name in self.end_events if name != self.target))


@dataclass(frozen=True)
class ScopeEstimate:
    """Keyed SCOPE and MC estimates plus what the helper changed, for the relaxation ledger.

    ``predictions`` holds the index keys, ``predicted_boolean_probability`` (the SCOPE mean, clipped to
    [0, 1]), ``scope_mean`` (unclipped), ``scope_variance``, ``mc_mean`` and ``n_samples``.
    """

    predictions: pl.DataFrame
    query: ScopeQuery
    coverage: ScopeCoverage
    answered_horizon_hours: float | None
    steps: tuple[Mapping[str, Any], ...] = field(default_factory=tuple)

    def decoded_quantity(self) -> str:
        event = self.coverage.event(self.query.target)
        start = "prediction_time"
        if self.query.start_hours is not None:
            start = f"prediction_time + {self.query.start_hours:g}h"
        ends = []
        if self.answered_horizon_hours is not None:
            ends.append(f"prediction_time + {self.answered_horizon_hours:g}h")
        ends.extend(f"first of {self.coverage.event(name).codes}" for name in self.query.end_events)
        window = " or ".join(ends) if ends else "end of the generated record"
        return f"P(any of {event.codes} occurs in ({start}, {window}])"

    def ledger(
        self, task_steps: Sequence[Mapping[str, Any]] = (), *, task_exact: bool = False
    ) -> RelaxationLedger:
        """Combine the adapter's task-to-query steps with this helper's own steps.

        ``task_exact`` claims that the query is the requested label; any step the helper added that changes
        the answered quantity (a shortened horizon, excluded samples, criteria conditioning) makes it inexact.
        """
        changes = [step for step in self.steps if step.get("kind") != "estimator"]
        return RelaxationLedger(
            query_language="SCOPE over task-independent trajectory summaries (first event in a window "
            "measured from the prediction time)",
            decoded_quantity=self.decoded_quantity(),
            exact=bool(task_exact) and not changes,
            steps=(*task_steps, *self.steps),
        )

    def provenance(self) -> dict[str, Any]:
        """Which coverage and query produced the predictions; write it beside them (the runner owns the
        manifest), for example as ``scope_query.json``."""
        return {
            "scope_coverage_digest": self.coverage.digest(),
            "scope_query": self.query.to_dict(),
            "answered_horizon_hours": self.answered_horizon_hours,
        }


def _align_keys(frame: pl.DataFrame, schema: Mapping[str, Any], columns: Sequence[str]) -> pl.DataFrame:
    """Cast caller-supplied key columns to the stored dtypes (e.g. ns -> us datetimes, Int64 samples)."""
    import polars as pl

    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"missing key columns {missing}")
    return frame.with_columns(pl.col(column).cast(schema[column]) for column in columns)


@dataclass(frozen=True)
class ScopeSummaries:
    """SCOPE summaries loaded once for several queries. Only the requested events' columns are read."""

    coverage: ScopeCoverage
    frame: pl.DataFrame
    keys: pl.DataFrame
    events: tuple[str, ...]

    @classmethod
    def open(
        cls,
        trajectories_dir: Path | str,
        *,
        events: Iterable[str] | None = None,
        index: pl.DataFrame | None = None,
    ) -> ScopeSummaries:
        """Read the summaries for ``events`` (default: all) and the ``index`` keys (default: all keys).

        Every index key must have summaries.
        """
        import polars as pl

        coverage = read_scope_coverage(trajectories_dir)
        names = coverage.event_names if events is None else tuple(dict.fromkeys(events))
        for name in names:
            coverage.event(name)
        shards = sorted((Path(trajectories_dir) / SUMMARY_DIRNAME).glob("*.parquet"))
        if not shards:
            raise ScopeCoverageError(f"{trajectories_dir} has no SCOPE summary shards")
        keys = list(INDEX_COLUMNS)
        scan = pl.scan_parquet(shards)
        schema = scan.collect_schema()
        scan = scan.select(
            [*keys, SAMPLE_COLUMN, "covered_hours", "first_hit_step", "boundary_step"]
            + [_cumulative_column(name) for name in names]
        )
        requested = None
        if index is not None:
            requested = _align_keys(index.select(keys), schema, keys).unique()
            scan = scan.join(requested.lazy(), on=keys, how="semi")
        frame = scan.collect()
        if frame.select([*keys, SAMPLE_COLUMN]).is_duplicated().any():
            raise ValueError(
                "SCOPE summaries contain duplicate (subject_id, prediction_time, sample_index) rows"
            )
        present = frame.select(keys).unique()
        if requested is not None:
            missing = requested.join(present, on=keys, how="anti")
            if missing.height:
                raise ScopeCoverageError(f"{missing.height} requested keys have no SCOPE summaries")
        return cls(
            coverage=coverage, frame=frame, keys=present if requested is None else requested, events=names
        )

    def _horizon_column(self, hours: float, *, what: str) -> int:
        for column, horizon in enumerate(self.coverage.horizons_hours):
            if abs(horizon - hours) <= _HORIZON_TOLERANCE:
                return column
        raise ScopeCoverageError(
            f"{what} {hours:g}h is not on the declared grid {list(self.coverage.horizons_hours)}"
        )

    def estimate(
        self,
        query: ScopeQuery,
        *,
        accepted_samples: pl.DataFrame | None = None,
        horizon_policy: Literal["exact", "floor"] = "exact",
        unresolved: Literal["raise", "exclude"] = "raise",
    ) -> ScopeEstimate:
        """Answer ``query``, one probability per key. See ``estimate_scope`` for the arguments."""
        import numpy as np
        import polars as pl

        coverage = self.coverage
        for name in query.events:
            coverage.event(name)
            if name not in self.events:
                raise ScopeCoverageError(f"event {name!r} was not loaded; open the summaries with it")
        steps: list[dict[str, Any]] = []

        columns = []
        answered_horizon = query.horizon_hours
        if query.horizon_hours is not None:
            grid = coverage.horizons_hours
            try:
                columns.append(self._horizon_column(query.horizon_hours, what="horizon"))
            except ScopeCoverageError:
                shorter = [i for i, h in enumerate(grid) if h < query.horizon_hours]
                lower = query.start_hours or 0.0
                shorter = [i for i in shorter if grid[i] > lower]
                if horizon_policy != "floor" or not shorter:
                    raise
                columns.append(shorter[-1])
                answered_horizon = grid[shorter[-1]]
                steps.append(
                    {
                        "name": "scope_horizon_floor",
                        "kind": "approximation",
                        "direction": "strengthening",
                        "detail": f"window shortened from {query.horizon_hours:g}h "
                        f"to the declared {answered_horizon:g}h",
                    }
                )
        for name in query.end_events:
            if name not in coverage.window_end_events:
                raise ScopeCoverageError(
                    f"event {name!r} cannot end a window; "
                    f"declared window_end_events: {list(coverage.window_end_events)}"
                )
            columns.append(len(coverage.horizons_hours) + coverage.window_end_events.index(name))
        if not columns:
            columns.append(len(coverage.boundaries) - 1)
        start_column = (
            None
            if query.start_hours is None
            else self._horizon_column(query.start_hours, what="window start")
        )

        keys = list(INDEX_COLUMNS)
        frame = self.frame
        if accepted_samples is not None:
            mask = _align_keys(
                accepted_samples.select([*keys, SAMPLE_COLUMN, "accepted"]),
                frame.schema,
                [*keys, SAMPLE_COLUMN],
            )
            frame = frame.join(mask, on=[*keys, SAMPLE_COLUMN], how="left")
            if frame["accepted"].null_count():
                raise ValueError("accepted_samples must give a decision for every summarized sample")
            rejected = int((~frame["accepted"]).sum())
            frame = frame.filter(pl.col("accepted")).drop("accepted")
            steps.append(
                {
                    "name": "future_criteria_conditioning",
                    "kind": "approximation",
                    "direction": "unknown",
                    "detail": f"{rejected} samples violating a future criterion were rejected; "
                    "the estimate is P(label | criteria hold)",
                }
            )

        target = coverage.event_names.index(query.target)
        cumulative = frame[_cumulative_column(query.target)].to_numpy().astype(np.float64)
        boundary_step = frame["boundary_step"].to_numpy().astype(np.int64)
        all_hits = frame["first_hit_step"].to_numpy().astype(np.int64)
        first_hit = all_hits[:, target]
        covered = frame["covered_hours"].to_numpy()

        window_step = boundary_step[:, columns].min(axis=1)
        scope = cumulative[:, columns].min(axis=1)
        hit = (first_hit >= 0) & (first_hit <= window_step)
        end_hit = np.zeros(len(frame), dtype=bool)
        for name in query.end_events:
            end_hit |= all_hits[:, coverage.event_names.index(name)] >= 0
        if start_column is not None:
            start_step = boundary_step[:, start_column]
            early = (first_hit >= 0) & (first_hit <= start_step)
            for name in query.end_events:
                event_hit = all_hits[:, coverage.event_names.index(name)]
                early |= (event_hit >= 0) & (event_hit <= start_step)
            if early.any():
                raise ScopeCoverageError(
                    f"{int(early.sum())} samples have the target or a window-ending event at or before the "
                    "window start; reject them with the task's criteria on that period (accepted_samples)"
                )
            scope = np.maximum(scope - cumulative[:, start_column], 0.0)
            hit &= first_hit > start_step

        # A sample is resolved when its window closed inside the generated part: the target or an end event
        # occurred, or generation covered the whole horizon.
        required = math.inf if answered_horizon is None else answered_horizon
        resolved = hit | end_hit | (covered >= required)
        if (~resolved).any():
            if unresolved == "raise":
                raise ScopeCoverageError(
                    f"{int((~resolved).sum())} samples stop before their window closes; regenerate with a "
                    "longer horizon or pass unresolved='exclude'"
                )
            steps.append(
                {
                    "name": "scope_unresolved_samples_excluded",
                    "kind": "approximation",
                    "direction": "unknown",
                    "detail": f"{int((~resolved).sum())} of {len(resolved)} samples "
                    "ended before their window closed",
                }
            )

        per_sample = frame.select(keys).with_columns(
            pl.Series("scope", scope),
            pl.Series("mc", hit.astype(np.float64)),
            pl.Series("resolved", resolved),
        )
        predictions = (
            per_sample.filter(pl.col("resolved"))
            .group_by(keys, maintain_order=True)
            .agg(
                pl.col("scope").mean().alias("scope_mean"),
                pl.col("scope").var(ddof=1).fill_null(0.0).alias("scope_variance"),
                pl.col("mc").mean().alias("mc_mean"),
                pl.len().cast(pl.Int32).alias("n_samples"),
            )
        )
        empty = self.keys.join(predictions.select(keys), on=keys, how="anti")
        if empty.height:
            raise ScopeCoverageError(
                f"{empty.height} keys have no usable sample after rejection or exclusion"
            )
        clipped = int((predictions["scope_mean"] > 1.0).sum())
        predictions = predictions.with_columns(
            pl.col("scope_mean").clip(0.0, 1.0).cast(pl.Float64).alias(PREDICTED_PROBABILITY)
        )
        steps.insert(
            0,
            {
                "name": "scope_estimator",
                "kind": "estimator",
                "direction": "unbiased",
                "detail": f"SCOPE mean over {int(predictions['n_samples'].min())}-"
                f"{int(predictions['n_samples'].max())} samples per key; {clipped} keys clipped to 1",
            },
        )
        return ScopeEstimate(
            predictions=predictions,
            query=query,
            coverage=coverage,
            answered_horizon_hours=answered_horizon,
            steps=tuple(steps),
        )


def estimate_scope(
    trajectories_dir: Path | str,
    query: ScopeQuery,
    *,
    index: pl.DataFrame | None = None,
    accepted_samples: pl.DataFrame | None = None,
    horizon_policy: Literal["exact", "floor"] = "exact",
    unresolved: Literal["raise", "exclude"] = "raise",
) -> ScopeEstimate:
    """Answer ``query`` from the summaries in ``trajectories_dir``, one probability per index key.

    For several queries over the same summaries, open ``ScopeSummaries`` once and call ``estimate``.

    Args:
        index: keys to predict (from ``read_index``). Every key must have summaries. ``None`` uses all.
        accepted_samples: optional ``subject_id, prediction_time, sample_index, accepted`` rows, from
            evaluating the task's criteria on each sample's tokens. Rejected samples are dropped, so the
            estimate becomes P(label | criteria hold); the ledger records it. A query with ``start_hours``
            needs every kept sample to be free of the target and window-ending events before the start.
        horizon_policy: ``exact`` requires the horizon on the declared grid; ``floor`` answers with the
            largest declared horizon below it and records the shortened window.
        unresolved: a sample is unresolved when generation stopped before its window closed. ``raise`` fails;
            ``exclude`` drops those samples and records how many. Never treated as event-free.
    """
    summaries = ScopeSummaries.open(trajectories_dir, events=query.events, index=index)
    return summaries.estimate(
        query, accepted_samples=accepted_samples, horizon_policy=horizon_policy, unresolved=unresolved
    )
