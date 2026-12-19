# Running an algorithm

A generated repository exposes one command-line entry point, a MEDS-DEV descriptor, and a SLURM
interface. All three run the same commands with the same standard arguments.

For a copyable sequence from an empty directory to verified predictions, start with the
[fully manual example](manual-example.md). It includes setup, implementation code and synthetic inputs.

<!-- orchestration-guide -->

## Individual step commands

Run these commands from the generated repository after `uv sync --extra test`. The examples assume
`algorithm_slug: my_algorithm`, which installs the command `my-algorithm`; replace it with your own
algorithm's command (the slug with underscores changed to hyphens).

Pass `config_file=/absolute/path/dataset_configs/mimic_iv.yaml` to each lifecycle invocation to select
algorithm settings, including optional `additional_predicates_file`. See [feature additions](concepts.md#additional-feature-predicates-per-dataset).
For MEDS-DEV, add the same `config_file=...` argument to each command in the selected descriptor; use a
path accessible inside its execution environment. MEDS-DEV still supplies the base `{predicates_path}`.
For SLURM, set `ALGORITHM_CONFIG_FILE` to an absolute configuration path; generated `stage_args` passes
it to every selected step. No dataset is inferred from a directory name, and no upstream file is edited.

```bash
uv run my-algorithm profiles
uv run my-algorithm commands --profile zero_shot_direct
uv run my-algorithm predict_zero_shot_direct --profile zero_shot_direct \
  input_data_dir=runs/x/data input_pretrained_algorithm_dir=runs/x/pretrained \
  external_index_dir=/task/index external_task_criteria_file=/task/criteria.yaml \
  splits=[held_out] output_predictions_dir=runs/x/predictions
```

Multiple profiles require explicit selection; a single-profile repository may omit `--profile`.
Arguments are `key=value`; booleans and numeric values are decoded, and `splits=[train,tuning]` is a list.
Inference and prediction require a nonempty explicit split list. Additional algorithm settings must be
validated and included in the resolved configuration digest. See the
[per-step argument table](reference/spec.md#9-software-interfaces).

Scoring and inference take `external_index_dir` (keys only). Training and optional in-context examples
use `external_labels_dir`. `external_evaluation_labels_dir` is optional and only attaches outcomes after
scores are fixed. The two directories may physically share files; their reader roles remain separate.

Supervised/fine-tuned prediction requires `input_data_dir`; probe prediction requires
`input_embeddings_dir`. MEDS-DEV passes each earlier step's output as `{<step>_dir}`, and SLURM passes the
chosen artifact paths directly; `meds-algorithm-resolve-input` resolves a recorded upstream path for any other
orchestrator.

## MEDS-DEV

`algorithms/<profile>/model.yaml` is the [MEDS-DEV](https://github.com/Medical-Event-Data-Standard/MEDS-DEV) descriptor. It
names the `profile` and gives one command per step of that profile, under the step's own name:

```yaml
metadata:
  display_name: My Algorithm (fine-tuned)
  description: ...
  contacts: [{name: ..., email: ...}]
profile: finetune
steps:
  preprocess_data: my-algorithm preprocess_data --profile finetune external_meds_dir={dataset_dir} output_data_dir={step_dir}/data
  pretrain: my-algorithm pretrain --profile finetune input_data_dir={preprocess_data_dir}/data output_pretrained_algorithm_dir={step_dir}/pretrained
  ...
```

`metadata.display_name` is optional: the name the MEDS-DEV website shows instead of the registered key. Every
step of the profile is required except `preprocess_data`. MEDS-DEV runs `preprocess_data` and `pretrain` once
per dataset, shared by every task, and the other steps once per task. The last step is the predict step.
A command may use these template variables:

| Variable | Filled by MEDS-DEV with | Available in |
|---|---|---|
| `{dataset_dir}` | the MEDS dataset | every step |
| `{predicates_path}` | the dataset's predicates file (`predicates_path` argument) | every step |
| `{step_dir}` | this step's output directory | every step |
| `{<step>_dir}` | an earlier step's `{step_dir}`, e.g. `{pretrain_dir}`; using it makes this step need that one | every step |
| `{labels_dir}` | the task's labels (the index) | task steps |
| `{task_criteria_path}` | the task's ACES criteria: the `task_criteria_path` argument, else the registered criteria file of `task_name` | task steps |
| `{split}` | the split to predict (`held_out` by default) | the predict step |

Every artifact gets its own subdirectory of `{step_dir}`: `data/`, `pretrained/`, `algorithm/`,
`embeddings/` or `trajectories/`, `predictions/`. MEDS-DEV keeps its own `cmd.sh` and `.done` marker in the
parent of `{step_dir}`, and artifacts are published by publishing their destination directory. Artifacts are
never nested inside one another, so runs over different indexes or splits cannot overwrite each other's
outputs. For one task, the predictions of the held-out split are at
`<output_dir>/<dataset_name>/<task_name>/predict/output/predictions/`.

MEDS-DEV evaluates every `**/*.parquet` under the predictions directory with meds-evaluation 0.0.3, so
every parquet file there must be a predictions file (see the [FAQ](faq.md)).

Register a completed repository with MEDS-DEV by copying its descriptor into a MEDS-DEV checkout:

```bash
uv run meds-algorithm-add-to-meds-dev --meds-dev /path/to/MEDS-DEV --name my_algorithm --profile probe
```

This registers `algorithms/probe/model.yaml` at `src/MEDS_DEV/models/my_algorithm/probe/`, the MEDS-DEV
model `my_algorithm/probe`. Register each desired profile separately: profiles share the
`my_algorithm/` folder, one subfolder each, and `my_algorithm/README.md` lists them. Each subfolder gets a
starter `README.md` from the descriptor's `metadata`; edit it, and remove its first line so that
registering again keeps your version.

`requirements.txt` installs your checkout in editable mode, which only works on your machine. To propose
the model to MEDS-DEV, release the package first, then register with `--pin`: it installs
`<project name>==<version>` (the version from `pyproject.toml`, or `--pin <version>`) instead.

```bash
uv run meds-algorithm-add-to-meds-dev --meds-dev /path/to/MEDS-DEV --name my_algorithm --profile probe --pin
```

Run a registered profile in one call: `meds-dev-model model=my_algorithm/probe dataset_name=<name>
dataset_dir=<MEDS dir> task_name=<task> labels_dir=<labels> output_dir=<run dir>`, plus
`predicates_path=<file>` when its commands use `{predicates_path}`.

The `meds_dev` test tier provisions MEDS-DEV at a pinned commit of its `main` branch that has the
`profile`/`steps` format and both variables (currently `ec07466`); set `MEDS_DEV_REF` to use another
revision. A checkout supplied through `MEDS_DEV_DIR` is capability-checked rather than silently used; only
zero-shot repositories require `{task_criteria_path}`.

## SLURM

`slurm/config.sh` is the only SLURM file meant for routine edits: partitions, time limits, CPUs, memory,
GPUs, and `stage_args`, which prints each command's `key=value` arguments from environment variables
(`MEDS_ROOT`, `INDEX_DIR`, `LABELS_DIR`, `TASK_CRITERIA_FILE`, `RUN_DIR`).

```bash
$EDITOR slurm/config.sh
PROFILE=probe ./slurm/submit.sh --dry-run    # prints every sbatch call and each command's arguments; changes nothing
PROFILE=probe ./slurm/submit.sh              # submits the profile as dependent jobs
```

- `stage_args` covers the declared union; submission validates and lists only the selected profile's commands.
- Each command is one job; later commands depend on earlier ones (`afterok`). `preprocess_data` runs on the
  CPU partition, the others on the GPU partition.
- Submission refuses a dirty working tree, so every cluster run corresponds to a commit. `--dry-run` only
  warns, so a run can be reviewed before it is committed.
- Artifacts land under `runs/<run-id>/<profile>/artifacts`.

## Run results and GitHub sync

`write_run_result(..., profile="probe")` assembles a run's structured evidence under `runs/<run-id>/`, and

```bash
scripts/github-sync.sh <run-id>
```

commits exactly these files on a new `runs/<algorithm>/<run-id>` branch, pushes that branch, and opens a draft
PR for it. It changes nothing else.

| Pushed | Contents |
|---|---|
| `runs/<run-id>/spec.yaml` | the dataset (name and counts as given), the task, and the predicates file's path and digest |
| `runs/<run-id>/result.yaml` | status; git commit and dirty state; environment (host, platform, Python, CPU count, SLURM job id); per-command resource summary |
| `runs/<run-id>/manifests/*.yaml` | a copy of every command's `manifest.yaml` |

| Never pushed | Why |
|---|---|
| predictions | they are artifacts under `runs/<run-id>/<profile>/artifacts`, not evidence files |
| labels, datasets | patient data stays where it is |
| checkpoints and other artifact payloads | large and algorithm-owned |
| raw logs, credentials | may contain anything |
| metrics (AUROC, …) | the template computes no metrics; MEDS-DEV's evaluation step (meds-evaluation) does |

If the push fails, the result stays committed locally on the run branch.
