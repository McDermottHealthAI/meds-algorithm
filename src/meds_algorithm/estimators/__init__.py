"""Optional estimators that zero-shot algorithms can share; each imports its data dependencies lazily."""

from .scope import (
    EventTokenMap,
    ScopeAccumulator,
    ScopeBatch,
    ScopeCoverage,
    ScopeCoverageError,
    ScopeEstimate,
    ScopeEvent,
    ScopeQuery,
    ScopeSummaries,
    TrajectorySummary,
    estimate_scope,
    event_from_aces_predicate,
    read_scope_coverage,
    summarize_trajectory,
    write_scope_summaries,
    write_scope_summaries_batch,
)

__all__ = [
    "EventTokenMap",
    "ScopeAccumulator",
    "ScopeBatch",
    "ScopeCoverage",
    "ScopeCoverageError",
    "ScopeEstimate",
    "ScopeEvent",
    "ScopeQuery",
    "ScopeSummaries",
    "TrajectorySummary",
    "estimate_scope",
    "event_from_aces_predicate",
    "read_scope_coverage",
    "summarize_trajectory",
    "write_scope_summaries",
    "write_scope_summaries_batch",
]
