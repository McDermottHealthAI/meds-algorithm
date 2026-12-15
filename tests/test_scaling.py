"""The optional scaling interface: validation, budget helpers, the run file and its conformance checks."""

import json
import math
from dataclasses import dataclass, replace

import pytest

from meds_algorithm import NNConfig, ScalableNNConfig
from meds_algorithm.conformance.scaling import assert_scaling_interface, assert_training_curve
from meds_algorithm.scaling import (
    RUN_FILE,
    TrainingCurve,
    budget_steps,
    evaluation_steps,
    is_anytime,
    read_training_curve,
)


@dataclass(frozen=True, kw_only=True)
class ToyTransformer(ScalableNNConfig):
    """Decoder with untied embeddings; parameters and FLOPs as in Kaplan et al. without biases or norms."""

    SCHEDULES = ("cosine", "inv_sqrt")

    learning_rate: float = 1e-3
    batch_size: int = 4
    vocab: int = 100
    hidden: int = 64
    layers: int = 2
    context: int = 128

    def n_params(self) -> int:
        return 12 * self.layers * self.hidden**2 + 2 * self.vocab * self.hidden

    def train_flops_per_token(self, context=None):
        context = self.training_context if context is None else context
        return 6.0 * self.n_params() + 12.0 * self.layers * context * self.hidden

    @property
    def training_context(self) -> int:
        return self.context

    @property
    def shape(self):
        return self.hidden, self.layers

    def with_shape(self, hidden, layers):
        return replace(self, hidden=hidden, layers=layers)

    def config_for_params(self, n_params, *, aspect=32):
        best = None
        for hidden in range(16, 4096, 16):
            candidate = self.with_shape(hidden, max(1, round(hidden / aspect)))
            error = abs(math.log(candidate.n_params() / n_params))
            if best is None or error < best[0]:
                best = (error, candidate)
        return best[1]


def test_budget_fields_validate_and_roundtrip(tmp_path):
    config = ToyTransformer()
    assert not config.budget_mode and config.resolved_schedule is None and not config.anytime
    budgeted = replace(config, train_flops_budget=1e12)
    assert budgeted.resolved_schedule == "cosine" and not budgeted.anytime
    anytime = replace(config, train_flops_budget=1e12, schedule="inv_sqrt")
    assert anytime.anytime
    assert ToyTransformer.load(anytime.save(tmp_path / "config.json")) == anytime
    from_yaml = ToyTransformer.from_dict({"train_flops_budget": 1000, "schedule": "cosine"})
    assert from_yaml.train_flops_budget == 1000.0
    with pytest.raises(ValueError, match="one of"):
        replace(config, train_flops_budget=1e12, schedule="wsd")
    with pytest.raises(ValueError, match="only to budget runs"):
        replace(config, schedule="cosine")
    for budget in (0.0, -1.0):
        with pytest.raises(ValueError, match="train_flops_budget"):
            replace(config, train_flops_budget=budget)
    with pytest.raises(TypeError):  # serialization rejects non-finite floats before validate()
        replace(config, train_flops_budget=math.inf)
    with pytest.raises(ValueError, match="budget_evaluations"):
        replace(config, budget_evaluations=0)


def test_a_scalable_config_must_declare_schedules():
    @dataclass(frozen=True, kw_only=True)
    class NoSchedules(ScalableNNConfig):
        learning_rate: float = 1e-3
        batch_size: int = 1

    with pytest.raises(TypeError, match="SCHEDULES"):
        NoSchedules()
    assert issubclass(ScalableNNConfig, NNConfig)


def test_budget_steps_and_evaluation_steps():
    assert budget_steps(1e12, 3e9) == 333
    assert budget_steps(1.0, 1e9) == 1
    with pytest.raises(ValueError):
        budget_steps(1e12, 0)
    assert evaluation_steps(100, 4, anytime=False) == [25, 50, 75, 100]
    log = evaluation_steps(1000, 4, anytime=True)
    assert log == [1, 10, 100, 1000]
    assert evaluation_steps(3, 10, anytime=False) == [1, 2, 3]
    assert evaluation_steps(7, 1, anytime=True) == [7]
    assert is_anytime("inv_sqrt") and not is_anytime("cosine") and not is_anytime(None)


def test_training_curve_writes_a_scale_ladder_run_file(tmp_path):
    config = replace(ToyTransformer(), train_flops_budget=1e12, schedule="inv_sqrt")
    curve = TrainingCurve(config, seed=3)
    for i, step in enumerate(evaluation_steps(100, 5, anytime=True), 1):
        curve.record(step * 1e10, 5.0 / i, tokens=step * 512, step=step)
    path = curve.write(tmp_path)
    assert path == tmp_path / RUN_FILE
    run = json.loads(path.read_text())
    # The fields scale-ladder's family-neutral reader (families.base.read_run_json) uses.
    assert run["stages"] == [{"hidden": 64, "layers": 2, "seq_len": 128, "flops_frac": 1.0}]
    assert run["lr"] == 1e-3 and run["seed"] == 3 and run["budget"] == 1e12
    assert run["options"] == {"schedule": "inv_sqrt"}
    assert [(float(x[0]), float(x[1])) for x in run["curve"]][-1] == (1e12, 1.0)
    assert run["anytime"] and run["n_params"] == config.n_params()
    assert run["flops_per_token"] == config.train_flops_per_token()
    assert ToyTransformer.from_dict(run["config"]) == config
    assert read_training_curve(tmp_path) == run == assert_training_curve(tmp_path)


def test_training_curve_rejects_misuse(tmp_path):
    with pytest.raises(ValueError, match="budget runs"):
        TrainingCurve(ToyTransformer(), seed=0)
    config = replace(ToyTransformer(), train_flops_budget=1e12)
    with pytest.raises(ValueError, match="sum to one"):
        TrainingCurve(config, seed=0, stages=[{"hidden": 64, "layers": 2, "seq_len": 128, "flops_frac": 0.5}])
    with pytest.raises(ValueError, match="exactly"):
        TrainingCurve(config, seed=0, stages=[{"hidden": 64, "layers": 2, "flops_frac": 1.0}])
    curve = TrainingCurve(config, seed=0)
    with pytest.raises(ValueError, match="no evaluations"):
        curve.write(tmp_path)
    curve.record(1e11, 4.0)
    with pytest.raises(ValueError, match="increase"):
        curve.record(1e11, 3.9)
    with pytest.raises(ValueError, match="positive"):
        curve.record(math.nan, 3.9)


def test_training_curve_check_catches_short_and_diverged_runs(tmp_path):
    config = replace(ToyTransformer(), train_flops_budget=1e12)
    short = TrainingCurve(config, seed=0)
    short.record(5e11, 4.0)
    short.record(9e11, 3.5)
    short.write(tmp_path / "short")
    with pytest.raises(AssertionError, match=r"90\.0% of the budget"):
        assert_training_curve(tmp_path / "short")
    diverged = TrainingCurve(config, seed=0)
    diverged.record(5e11, 4.0)
    diverged.record(1e12, math.nan)
    diverged.write(tmp_path / "diverged")
    with pytest.raises(AssertionError, match="non-finite"):
        assert_training_curve(tmp_path / "diverged")
    with pytest.raises(AssertionError, match="missing"):
        assert_training_curve(tmp_path / "absent")
    run_file = tmp_path / "short" / RUN_FILE
    run = json.loads(run_file.read_text())
    run["schema_version"] = 99
    run_file.write_text(json.dumps(run))
    with pytest.raises(ValueError, match="schema"):
        read_training_curve(tmp_path / "short")


def test_scaling_interface_check(tmp_path):
    assert_scaling_interface(ToyTransformer(), tmp_path)
    assert ToyTransformer().with_data(tmp_path) == ToyTransformer()  # the default: no dataset dependence

    @dataclass(frozen=True, kw_only=True)
    class ForgetsShape(ToyTransformer):
        def with_shape(self, hidden, layers):
            return replace(self, hidden=hidden, layers=2)

    with pytest.raises(AssertionError, match="with_shape"):
        assert_scaling_interface(ForgetsShape(layers=3))

    @dataclass(frozen=True, kw_only=True)
    class IgnoresTarget(ToyTransformer):
        def config_for_params(self, n_params, **options):
            return self

    with pytest.raises(AssertionError, match="ignores its target"):
        assert_scaling_interface(IgnoresTarget())

    @dataclass(frozen=True, kw_only=True)
    class CheapLongContext(ToyTransformer):
        def train_flops_per_token(self, context=None):
            context = self.training_context if context is None else context
            return 6.0 * self.n_params() * self.training_context / context

    with pytest.raises(AssertionError, match="longer context"):
        assert_scaling_interface(CheapLongContext())
