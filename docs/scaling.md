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

A ladder is a loop: a scaling tool plans runs from the runs finished so far, you train them, and it plans again.
The commands below use scale-ladder's `meds_algorithm` family and work for any algorithm implementing the
interface; `my-algorithm` is the algorithm's command and `my_algorithm.config:MyConfig` its configuration class.

**Environment.** scale-ladder imports the configuration class by name, so install both in one environment:

```bash
uv pip install -e /path/to/my-algorithm -e /path/to/scale-ladder
```

**Prepared data, once.** Every ladder run pretrains from the same `preprocess_data` artifact, which also gives
`with_data` its dataset values. Core checks fitted *algorithm* inputs against the step's configuration, not
prepared data, so runs with other shapes, learning rates and budgets can share it.

```bash
my-algorithm preprocess_data --profile <profile> external_meds_dir=$MEDS output_data_dir=$RUNS/data
```

**Base configuration.** A values file with every setting the runs share; each suggested run adds its shape,
`learning_rate`, `train_flops_budget` and `schedule`. Size the work per optimizer step for the *smallest* budget:
a run takes `train_flops_budget / (train_flops_per_token() x tokens per step)` steps, so a large batch can leave
the cheapest runs only a handful of steps (and, under a fixed schedule, more than 2% from their budget, where they
are not used). Aim for a few hundred steps for the smallest model at the smallest budget.

**Study file.** Paths are relative to the study file; `runs` must match where suggested runs write (`<out>/runs/<name>`):

```yaml
title: My algorithm scaling ladder
family:
  name: meds_algorithm
  config: "my_algorithm.config:MyConfig"
  base_config: base.yaml
  prepared_data: /runs/my-dataset/data        # the preprocess_data artifact
runs: [/runs/ladder/runs/*]                   # <run>/pretrained/scaling/run.json
out: /runs/ladder
target_budget: 1.4e22                         # the budget to predict the optimal size at
context: 8192                                 # the base configuration's training_context
run_budgets: [1.0e15, 1.0e16, 1.0e17]         # budgets of the runs it may suggest
reference: plain
options:
  plain: {schedule: cosine}                   # one of the algorithm's SCHEDULES
shape: {}                                     # options for config_for_params
prior: {n_star_at: [1.0e15, 1.0e5], exponent: 0.7, lr_at_ref: 1.0e-3, lr_ref_params: 1.0e6, lr_exponent: 0.25}
launch:
  command: "my-algorithm pretrain --profile <profile> input_data_dir=/runs/my-dataset/data output_pretrained_algorithm_dir={out}/pretrained seed={seed} config_file={config}"
```

`prior` is used only until the runs supply their own fits: a guess of the optimal size at one budget, its growth
exponent, and a learning rate at a reference size.

**Each round.** Plan, then train every suggested run:

```bash
rm -rf /runs/ladder/suggested_configs          # files of earlier rounds would be launched again
python -m scale_ladder study.yaml --write-configs
# /runs/ladder/report.html: prediction at the target, checks, figures
# /runs/ladder/suggestions.csv and suggested_configs/*.yaml: the next runs
for f in /runs/ladder/suggested_configs/*.yaml; do
  sbatch --gres=gpu:1 --wrap "$(head -1 "$f" | cut -c3-)"   # line 1 of each file is its pretrain command
done
```

When the jobs finish, run the round again: scale-ladder reads every finished run, reports problems (non-finite or
diverging losses, runs far from their budget, counts that disagree with the base configuration and prepared data)
instead of fitting them, and narrows the prediction at `target_budget`. The first round has no runs to fit and
suggests a few runs from `prior`; later rounds sweep sizes at each budget until the isoFLOP minima are bracketed.
Under a fixed schedule each run is one isoFLOP point, so a ladder needs more runs than with an anytime schedule.

Budget runs need not checkpoint (Curiosity's do not), so give each job the time to finish.
`python -m scale_ladder` always works; the `scale-ladder` command does too from mmcdermott/scale-ladder#3 on.

[Curiosity](implemented-algorithms.md) implements the interface: `configs/scaling/base.yaml` in its repository is
a base configuration and `studies/curiosity.yaml` in scale-ladder a study.
