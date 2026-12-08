"""The SGLang custom logit processor for SCOPE; importing this module imports SGLang."""

from sglang.srt.sampling.custom_logit_processor import CustomLogitProcessor

from .scope_torch import record_scope_event_probabilities


class ScopeLogitProcessor(CustomLogitProcessor):
    """Records per-event probabilities for SCOPE (see ``scope_sglang``); returns the logits unchanged."""

    def __call__(self, logits, custom_param_list=None):
        return record_scope_event_probabilities(logits, custom_param_list)
