"""SCOPE accumulation on the GPU, for samplers written in torch (Hugging Face loops, logits processors).

``TorchScopeAccumulator`` is the torch version of ``scope.ScopeAccumulator``: fixed-size state on the
sampler's device, elementwise updates, one transfer at ``finish``. ``event_probabilities`` turns a batch of
logits into per-event probabilities without copying the vocabulary to the host.

``record_scope_event_probabilities`` is the body of the SGLang processor in ``scope_sglang``; it lives here
so it can be tested without SGLang.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache
from typing import Any

import torch

from .scope import EventTokenMap, ScopeBatch, ScopeCoverage

SCOPE_INFO_KEY = "scope_event_probabilities"
SCOPE_PARAM_TOKENS = "scope_token_ids"
SCOPE_PARAM_EVENTS = "scope_event_index"
SCOPE_PARAM_COUNT = "scope_n_events"
_UNCOMMITTED_OUTPUT_IDS_KEY = "__uncommitted_output_ids__"


def event_probabilities(
    logits: torch.Tensor, token_ids: torch.Tensor, event_index: torch.Tensor, n_events: int
):
    """``(rows, K)`` float64: per event, the summed softmax probability of its tokens.

    ``logits`` must be what the token is drawn from (temperature 1, no top-k/top-p truncation).
    """
    logits = logits.float()
    normalizer = torch.logsumexp(
        logits, dim=-1, keepdim=True
    )  # no full softmax: only tracked tokens are needed
    probabilities = (logits.index_select(1, token_ids) - normalizer).exp().double()
    result = torch.zeros(logits.shape[0], n_events, dtype=torch.float64, device=logits.device)
    return result.index_add_(1, event_index, probabilities)


def sampled_events(tokens: torch.Tensor, token_ids: torch.Tensor, event_index: torch.Tensor, n_events: int):
    """``(rows, K)`` booleans: whether each row's sampled token belongs to each event."""
    matches = (tokens.reshape(-1, 1) == token_ids.reshape(1, -1)).double()
    result = torch.zeros(matches.shape[0], n_events, dtype=torch.float64, device=tokens.device)
    return result.index_add_(1, event_index, matches) > 0


class TorchScopeAccumulator:
    """Running SCOPE summaries for ``rows`` samples on ``device``; same contract as ``ScopeAccumulator``."""

    def __init__(
        self, coverage: ScopeCoverage, rows: int, *, device=None, tokens: EventTokenMap | None = None
    ):
        n_events, n_boundaries = len(coverage.events), len(coverage.boundaries)
        self.coverage, self.device = coverage, torch.device(device or "cpu")
        tensor = lambda values, dtype: torch.as_tensor(values, dtype=dtype, device=self.device)  # noqa: E731
        self.horizons = tensor(coverage.horizons_hours, torch.float64)
        self.end_events = tensor(
            [coverage.event_names.index(n) for n in coverage.window_end_events], torch.long
        )
        self.tokens = tokens
        if tokens is not None:
            self.token_ids = tensor(tokens.token_ids, torch.long)
            self.event_index = tensor(tokens.event_index, torch.long)
        self.running = torch.zeros(rows, n_events, dtype=torch.float64, device=self.device)
        self.hit = torch.zeros(rows, n_events, dtype=torch.bool, device=self.device)
        self.first_hit_step = torch.full((rows, n_events), -1, dtype=torch.long, device=self.device)
        self.cumulative = torch.zeros(rows, n_events, n_boundaries, dtype=torch.float64, device=self.device)
        self.boundary_step = torch.full((rows, n_boundaries), -1, dtype=torch.long, device=self.device)
        self.steps = torch.zeros(rows, dtype=torch.long, device=self.device)

    def update(self, rows, event_probabilities, sampled_events, step_hours) -> None:
        """One step of each of ``rows`` (unique). Inputs as in ``ScopeAccumulator.update``, as tensors."""
        rows = torch.as_tensor(rows, dtype=torch.long, device=self.device)
        p = torch.as_tensor(event_probabilities, dtype=torch.float64, device=self.device)
        sampled = torch.as_tensor(sampled_events, dtype=torch.bool, device=self.device)
        hours = torch.as_tensor(step_hours, dtype=torch.float64, device=self.device)
        n_horizons, n_end = len(self.horizons), len(self.end_events)
        step = self.steps[rows][:, None]
        hit = self.hit[rows]
        running = self.running[rows] + torch.where(hit, torch.zeros_like(p), p)
        newly = sampled & ~hit
        self.first_hit_step[rows] = torch.where(newly, step, self.first_hit_step[rows])
        self.hit[rows] = hit | sampled
        self.running[rows] = running
        cumulative, boundary = self.cumulative[rows], self.boundary_step[rows]
        within = hours[:, None] <= self.horizons[None, :]
        cumulative[:, :, :n_horizons] = torch.where(
            within[:, None, :], running[:, :, None], cumulative[:, :, :n_horizons]
        )
        boundary[:, :n_horizons] = torch.where(within, step, boundary[:, :n_horizons])
        closing, ends = newly[:, self.end_events], slice(n_horizons, n_horizons + n_end)
        cumulative[:, :, ends] = torch.where(closing[:, None, :], running[:, :, None], cumulative[:, :, ends])
        boundary[:, ends] = torch.where(closing, step, boundary[:, ends])
        self.cumulative[rows], self.boundary_step[rows] = cumulative, boundary
        self.steps[rows] += 1

    def update_from_logits(self, rows, logits: torch.Tensor, tokens: torch.Tensor, step_hours) -> None:
        """``update`` from the logits each row's token was drawn from and the token drawn."""
        if self.tokens is None:
            raise ValueError("pass tokens=EventTokenMap.from_coverage(...) to use update_from_logits")
        args = (self.token_ids, self.event_index, self.tokens.n_events)
        self.update(rows, event_probabilities(logits, *args), sampled_events(tokens, *args), step_hours)

    def finish(self, covered_hours) -> ScopeBatch:
        """Close every row and copy the summaries to the host once."""
        covered = torch.as_tensor(covered_hours, dtype=torch.float64, device=self.device)
        n_horizons, n_end = len(self.horizons), len(self.end_events)
        cumulative, boundary = self.cumulative.clone(), self.boundary_step.clone()
        last, ends = (self.steps - 1)[:, None], slice(n_horizons, n_horizons + n_end)
        open_end = ~self.hit[:, self.end_events]
        cumulative[:, :, ends] = torch.where(
            open_end[:, None, :], self.running[:, :, None], cumulative[:, :, ends]
        )
        boundary[:, ends] = torch.where(open_end, last, boundary[:, ends])
        cumulative[:, :, -1], boundary[:, -1] = self.running, last[:, 0]
        return ScopeBatch(
            cumulative=cumulative.float().cpu().numpy(),
            boundary_step=boundary.int().cpu().numpy(),
            first_hit_step=self.first_hit_step.int().cpu().numpy(),
            covered_hours=covered.cpu().numpy(),
        )


@lru_cache(maxsize=32)
def _device_map(token_ids: tuple[int, ...], event_index: tuple[int, ...], device: str):
    return (
        torch.as_tensor(token_ids, dtype=torch.long, device=device),
        torch.as_tensor(event_index, dtype=torch.long, device=device),
    )


def record_scope_event_probabilities(
    logits: torch.Tensor, custom_param_list: Sequence[dict[str, Any] | None] | None
):
    """Record each request's per-event probabilities for the token about to be sampled; logits unchanged.

    For SGLang: rows whose custom params carry ``scope_token_ids`` get ``K`` probabilities appended to
    ``req.customized_info["scope_event_probabilities"]`` at the position of the token being sampled, which
    SGLang returns token by token as ``meta_info["scope_event_probabilities"]``. One host transfer per step.
    """
    if not custom_param_list:
        return logits
    groups: dict[tuple, list[int]] = {}
    for row, params in enumerate(custom_param_list):
        if not params or SCOPE_PARAM_TOKENS not in params:
            continue
        if _UNCOMMITTED_OUTPUT_IDS_KEY in params:
            raise RuntimeError(
                "SCOPE recording needs disable_overlap_schedule=True and no speculative decoding"
            )
        key = (
            tuple(params[SCOPE_PARAM_TOKENS]),
            tuple(params[SCOPE_PARAM_EVENTS]),
            int(params[SCOPE_PARAM_COUNT]),
        )
        groups.setdefault(key, []).append(row)
    for (token_ids, event_index, n_events), rows in groups.items():
        ids, events = _device_map(token_ids, event_index, str(logits.device))
        index = torch.as_tensor(rows, dtype=torch.long, device=logits.device)
        values = event_probabilities(logits.index_select(0, index), ids, events, n_events).tolist()
        for row, probabilities in zip(rows, values, strict=True):
            req = custom_param_list[row]["__req__"]
            position = len(req.output_ids)
            if req.customized_info is None:
                req.customized_info = {}
            recorded = req.customized_info.setdefault(SCOPE_INFO_KEY, [])
            del recorded[position:]  # a re-run of this position (retraction, logprob copy) replaces it
            recorded.extend([None] * (position - len(recorded)))
            recorded.append(probabilities)
    return logits
