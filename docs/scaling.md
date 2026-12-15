# Scaling studies

An algorithm can opt in to compute-optimal scaling studies: isoFLOP curves, the compute-optimal model size at
a target budget, and which runs to train next. meds-algorithm defines the interface and the run file; an
external tool such as [scale-ladder](https://github.com/mmcdermott/scale-ladder) (its `meds_algorithm` family)
plans the runs and fits the laws. Core runs no scaling experiment itself.

## 1. Make the configuration scalable

Extend `ScalableNNConfig` (a child of `NNConfig`) instead of `NNConfig` and implement:

| Member | What to return |
|---|---|
| `SCHEDULES` | Class attribute: schedules your `pretrain` can train to a FLOP budget, the default first. Name an anytime schedule `inv_sqrt`, `constant_ema` or `anytime` |
| `n_params()` | Non-embedding parameters (recommended, after Kaplan et al. 2020): embeddings are a large share of small models, and counting them bends the laws at the sizes a ladder starts from |
| `train_flops_per_token(context)` | Training FLOPs (forward and backward) per token, counting all compute, the output projection included: with a large vocabulary it is most of a small model's compute |
| `with_data(prepared_data_dir)` | The config completed with dataset values the counts need (a vocabulary size), read from a `preprocess_data` artifact; the default returns the config unchanged |
| `training_context` | The context length of a budget run |
| `shape`, `with_shape(hidden, layers)` | The architecture as two labels a tool tabulates and hands back |
| `config_for_params(n, **options)` | Your own rule for an architecture of about `n` parameters; unknown options must raise |

Test `n_params()` and the FLOP count against the instantiated network. The shared suite's
`test_scaling_interface_is_consistent` checks the methods on every `ScalableNNConfig` in
`AlgorithmCase.configurations`, so list configurations whose counts can be evaluated (with the dataset values
set, if any).

## 2. Train to a FLOP budget

When `train_flops_budget` is set, `pretrain` is a *budget run*:

- train for that many FLOPs under `schedule` (default `SCHEDULES[0]`), with no early stopping, and keep the
  final weights;
- evaluate the tuning loss `budget_evaluations` times (`evaluation_steps`: log-spaced for anytime schedules,
  evenly spaced otherwise);
- record each evaluation's cumulative FLOPs with `TrainingCurve` and write it into the output payload as
  `scaling/run.json`.

Under a fixed schedule (cosine, WSD) only the last evaluation is a finished model, so each run gives one
isoFLOP point and must end within 2% of its budget. Under an anytime schedule every evaluation counts, so one
run per size covers a range of budgets. Data consumed follows from FLOPs; data *selection* stays upstream (see
[data scaling](reference/architecture.md#data-scaling-belongs-to-experiment-orchestration)).

```python
from meds_algorithm.scaling import TrainingCurve, budget_steps, evaluation_steps

config = self.config.with_data(request.data.directory)
flops_per_step = config.train_flops_per_token() * tokens_per_step
total = budget_steps(config.train_flops_budget, flops_per_step)
curve = TrainingCurve(config, seed=request.execution.seed)
evaluate_at = evaluation_steps(total, config.budget_evaluations, anytime=config.anytime)
for step in range(1, total + 1):
    train_one_step(lr_at(step, total))
    if step in evaluate_at:
        curve.record(step * flops_per_step, tuning_loss(), tokens=step * tokens_per_step, step=step)
curve.write(request.output.directory)
```

Check a small real budget run in your own tests with
`meds_algorithm.conformance.scaling.assert_training_curve(pretrained_dir)`.

## 3. Run a ladder

With scale-ladder, a study names the configuration class, a base config with the settings every run shares,
and a prepared-data artifact for `with_data`:

```yaml
family:
  name: meds_algorithm
  config: "my_algorithm.config:MyConfig"
  base_config: base.yaml
  prepared_data: /runs/my-dataset/data   # a preprocess_data artifact
runs: [/runs/ladder/*]                   # run directories holding pretrained/scaling/run.json
options:
  plain: {schedule: cosine}
```

`python -m scale_ladder study.yaml --write-configs` reads the runs, fits, and writes each suggested run as a
config file for `pretrain`'s `config_file=`. [Curiosity](implemented-algorithms.md) implements the interface
(`studies/curiosity.yaml` in scale-ladder).
