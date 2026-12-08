"""Optional estimators that zero-shot algorithms can share; each imports its data dependencies lazily."""

from .scope import (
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
)

__all__ = [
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
]
