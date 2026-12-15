import math
from datetime import datetime
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from meds_algorithm.estimators import (  # noqa: E402
    EventTokenMap,
    ScopeAccumulator,
    ScopeQuery,
    estimate_scope,
    summarize_trajectory,
    write_scope_summaries,
)
from meds_algorithm.estimators.testing import (  # noqa: E402
    DEFAULT_COVERAGE,
    assert_accumulator_matches_reference,
)

VOCABULARY = {"PAD": 0, "DEATH": 1, "DISCHARGE": 2, "SEPSIS_A": 3, "SEPSIS_B": 4, "LAB": 5, "TIME_1H": 6}
TOKENS = EventTokenMap.from_coverage(DEFAULT_COVERAGE, VOCABULARY)
from meds_algorithm.estimators.scope_sglang import (  # noqa: E402
    event_probabilities_from_output,
    scope_sampling_params,
    summarize_sglang_output,
)
from meds_algorithm.estimators.scope_torch import (  # noqa: E402
    SCOPE_INFO_KEY,
    TorchScopeAccumulator,
    record_scope_event_probabilities,
)


def test_torch_accumulator_matches_reference():
    for seed in range(5):
        assert_accumulator_matches_reference(
            lambda coverage, rows: TorchScopeAccumulator(coverage, rows),
            to_backend=torch.as_tensor,
            seed=seed,
        )


def test_torch_accumulator_from_logits_sums_each_events_tokens():
    torch.manual_seed(0)
    logits = torch.randn(3, len(VOCABULARY))
    tokens = torch.tensor([3, 5, 2])
    from_logits = TorchScopeAccumulator(DEFAULT_COVERAGE, 3, tokens=TOKENS)
    from_logits.update_from_logits([0, 1, 2], logits, tokens, [0.0, 0.0, 0.0])
    probabilities = torch.softmax(logits, dim=-1).double().numpy()
    expected = ScopeAccumulator(DEFAULT_COVERAGE, 3)
    expected.update(
        [0, 1, 2],
        np.stack(
            [probabilities[:, 1], probabilities[:, 2], probabilities[:, 3] + probabilities[:, 4]], axis=1
        ),
        TOKENS.sampled_events([3, 5, 2]),
        [0.0, 0.0, 0.0],
    )
    actual, reference = from_logits.finish([1.0] * 3), expected.finish([1.0] * 3)
    np.testing.assert_allclose(actual.cumulative, reference.cumulative, rtol=1e-5)
    np.testing.assert_array_equal(actual.first_hit_step, reference.first_hit_step)


def fake_request(params, output_ids=()):
    request = SimpleNamespace(output_ids=list(output_ids), customized_info=None)
    return {**params, "__req__": request}


def test_sglang_processor_records_per_token_event_probabilities_and_summarizes(tmp_path):
    params = scope_sampling_params(TOKENS, max_new_tokens=8)["custom_params"]
    scoped, plain = fake_request(params), {"other": 1}
    torch.manual_seed(0)
    generated, hours = [], []
    for step in range(6):
        logits = torch.randn(2, len(VOCABULARY))
        before = logits.clone()
        assert record_scope_event_probabilities(logits, [scoped, plain]) is logits
        assert torch.equal(logits, before)  # never changes the sampling distribution
        token = [6, 5, 3, 6, 1, 5][step]
        scoped["__req__"].output_ids.append(token)
        generated.append(token)
        hours.append(float(generated[:-1].count(6)))  # time-interval tokens advance the clock

    recorded = scoped["__req__"].customized_info[SCOPE_INFO_KEY]
    assert len(recorded) == 6 and all(len(values) == 3 for values in recorded)
    output = {"output_ids": generated, "meta_info": {SCOPE_INFO_KEY: recorded}}
    summary = summarize_sglang_output(
        DEFAULT_COVERAGE, TOKENS, output, step_hours=hours, covered_hours=math.inf
    )
    reference = summarize_trajectory(
        DEFAULT_COVERAGE,
        event_probabilities=np.asarray(recorded),
        event_hits=TOKENS.sampled_events(generated),
        step_hours=hours,
        covered_hours=math.inf,
    )
    np.testing.assert_array_equal(summary.first_hit_step, [4, -1, 2])
    np.testing.assert_allclose(summary.cumulative, reference.cumulative)
    write_scope_summaries(tmp_path, DEFAULT_COVERAGE, [(1, datetime(2020, 1, 1), 0, summary)], shard="0")
    estimate = estimate_scope(tmp_path, ScopeQuery("death", end_events=("discharge",)))
    assert estimate.predictions["mc_mean"].to_list() == [1.0]


def test_sglang_processor_replaces_a_rerun_position_and_rejects_overlap_scheduling():
    params = scope_sampling_params(TOKENS)["custom_params"]
    scoped = fake_request(params, output_ids=[6, 6])
    record_scope_event_probabilities(torch.zeros(1, len(VOCABULARY)), [scoped])
    record_scope_event_probabilities(torch.zeros(1, len(VOCABULARY)), [scoped])
    recorded = scoped["__req__"].customized_info[SCOPE_INFO_KEY]
    assert recorded[:2] == [None, None] and len(recorded) == 3
    with pytest.raises(RuntimeError, match="disable_overlap_schedule"):
        record_scope_event_probabilities(
            torch.zeros(1, len(VOCABULARY)), [{**scoped, "__uncommitted_output_ids__": [1]}]
        )
    with pytest.raises(RuntimeError, match="every generated token"):
        event_probabilities_from_output({"output_ids": [1, 2], "meta_info": {SCOPE_INFO_KEY: recorded}}, 3)


def test_sampling_params_force_the_untruncated_sampler():
    params = scope_sampling_params(TOKENS, max_new_tokens=10, custom_params={"time_horizon": 5})
    assert params["temperature"] == 1.0 and params["top_k"] == -1
    assert params["custom_params"]["time_horizon"] == 5
    assert params["custom_params"]["scope_n_events"] == 3
    with pytest.raises(ValueError, match="temperature"):
        scope_sampling_params(TOKENS, temperature=0.7)
