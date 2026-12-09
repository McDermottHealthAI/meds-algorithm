"""SCOPE recording inside SGLang generation.

``ScopeLogitProcessor`` (in ``scope_sglang_processor``, which imports SGLang) runs in SGLang's scheduler on
the GPU. At every step it sums the softmax probabilities of each event's tokens and returns the ``K`` values
per generated token through SGLang's per-token ``customized_info``, instead of the logprobs of every tracked
token. It never changes the logits. ``summarize_sglang_output`` turns one finished request into a
``TrajectorySummary`` on the host.

Requirements, checked where possible:

- the engine runs with ``enable_custom_logit_processor=True`` and ``disable_overlap_schedule=True``, and
  without speculative decoding or watermarking (the processor must see the logits each token is drawn
  from, and the request's own params across steps);
- sampling uses temperature 1 with no top-k, top-p or min-p truncation and no penalties, so the processor's
  softmax is the sampling distribution (``scope_sampling_params`` sets these). Suppression through
  ``logit_bias`` is fine: SGLang applies it before custom processors;
- a request takes one custom logit processor. To combine SCOPE with another one (such as
  ``quick_sco_re``'s time-horizon stopping), call ``record_scope_event_probabilities`` from that
  processor's ``__call__``.

Returning values through ``Req.customized_info`` relies on SGLang internals; it was checked against the
SGLang source at revision ``ced8def`` (December 2026). ``summarize_sglang_output`` fails clearly if the
values are missing.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from .scope import EventTokenMap, ScopeCoverage, TrajectorySummary, summarize_trajectory
from .scope_torch import (
    SCOPE_INFO_KEY,
    SCOPE_PARAM_COUNT,
    SCOPE_PARAM_EVENTS,
    SCOPE_PARAM_TOKENS,
)

ENGINE_FLAGS = {"enable_custom_logit_processor": True, "disable_overlap_schedule": True}


def scope_logit_processor() -> str:
    """The serialized ``ScopeLogitProcessor`` to pass as ``custom_logit_processor`` (imports SGLang)."""
    from .scope_sglang_processor import ScopeLogitProcessor

    return ScopeLogitProcessor.to_str()


def scope_sampling_params(tokens: EventTokenMap, **sampling_params: Any) -> dict[str, Any]:
    """Sampling params for one request: the caller's, plus SCOPE's custom params and an untruncated sampler.

    Raises if the caller asks for a temperature other than 1 or for truncation or penalties.
    """
    required = {"temperature": 1.0, "top_p": 1.0, "top_k": -1, "min_p": 0.0}
    neutral = {"frequency_penalty": 0.0, "presence_penalty": 0.0, "repetition_penalty": 1.0}
    for name, value in {**required, **neutral}.items():
        if name in sampling_params and sampling_params[name] != value:
            raise ValueError(
                f"SCOPE needs {name}={value}: the recorded probabilities must be the sampled ones"
            )
    custom = dict(sampling_params.pop("custom_params", None) or {})
    custom.update(
        {
            SCOPE_PARAM_TOKENS: list(tokens.token_ids),
            SCOPE_PARAM_EVENTS: list(tokens.event_index),
            SCOPE_PARAM_COUNT: tokens.n_events,
        }
    )
    return {**sampling_params, **required, "custom_params": custom}


def scope_generate_kwargs(tokens: EventTokenMap, *, input_ids: Sequence[int], **sampling_params: Any):
    """Keyword arguments for ``engine.generate`` / ``engine.async_generate`` with SCOPE recording."""
    return {
        "input_ids": list(input_ids),
        "sampling_params": scope_sampling_params(tokens, **sampling_params),
        "custom_logit_processor": scope_logit_processor(),
    }


def event_probabilities_from_output(output: Mapping[str, Any], n_events: int) -> np.ndarray:
    """``(steps, K)`` recorded probabilities of one finished request, aligned with ``output_ids``."""
    meta = output.get("meta_info", {})
    values = meta.get(SCOPE_INFO_KEY)
    steps = len(output.get("output_ids", []))
    if values is None or len(values) < steps or any(value is None for value in values[:steps]):
        raise RuntimeError(
            f"meta_info lacks {SCOPE_INFO_KEY!r} for every generated token; check the engine flags and that "
            "this SGLang version returns custom processors' customized_info"
        )
    return np.asarray(values[:steps], dtype=np.float64).reshape(steps, n_events)


def summarize_sglang_output(
    coverage: ScopeCoverage,
    tokens: EventTokenMap,
    output: Mapping[str, Any],
    *,
    step_hours: Sequence[float] | np.ndarray,
    covered_hours: float,
) -> TrajectorySummary:
    """Summarize one finished SGLang request. ``step_hours`` is computed by the algorithm from the tokens."""
    output_ids = list(output.get("output_ids", []))
    return summarize_trajectory(
        coverage,
        event_probabilities=event_probabilities_from_output(output, tokens.n_events),
        event_hits=tokens.sampled_events(output_ids),
        step_hours=step_hours,
        covered_hours=covered_hours,
    )
