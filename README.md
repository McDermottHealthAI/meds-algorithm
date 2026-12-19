# meds-algorithm

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![PyPI](https://img.shields.io/pypi/v/meds-algorithm)](https://pypi.org/project/meds-algorithm/)
[![Tests and code quality](https://github.com/McDermottHealthAI/meds-algorithm/actions/workflows/ci.yml/badge.svg)](https://github.com/McDermottHealthAI/meds-algorithm/actions/workflows/ci.yml)
[![Documentation](https://readthedocs.org/projects/meds-algorithm/badge/?version=latest)](https://meds-algorithm.readthedocs.io/en/latest/)
[![Contributors](https://img.shields.io/github/contributors/McDermottHealthAI/meds-algorithm)](https://github.com/McDermottHealthAI/meds-algorithm/graphs/contributors)
[![PRs welcome](https://img.shields.io/badge/PRs-welcome-brightgreen)](https://github.com/McDermottHealthAI/meds-algorithm/pulls)
[![License: MIT](https://img.shields.io/badge/License-MIT-green)](https://github.com/McDermottHealthAI/meds-algorithm/blob/main/LICENSE)

Shared infrastructure for implementing and validating MEDS algorithm repositories. The package defines
algorithm profiles and command contracts, manages artifacts and run provenance, reads prediction indices
and training targets, validates prediction outputs, and provides reusable conformance tests.

Algorithm repositories import these utilities so fixes can be distributed through a package update.
Algorithm architectures, tokenizers, training objectives and task-specific logic stay in the algorithm repository.

See the [architecture and UML diagrams](https://github.com/McDermottHealthAI/meds-algorithm/blob/main/ARCHITECTURE.md) for the profile hierarchy, typed requests,
algorithm-owned configuration, artifact references and shared execution path.

Browse the [algorithm catalogue](https://meds-algorithm.readthedocs.io/en/latest/implemented-algorithms/)
for implementations, reviewed installation commands and validation evidence. Register or update an
entry through `catalogue/algorithms.yaml`; documentation builds and release observations are independent
of the runtime package and never query private source repositories. See
[site maintenance](https://meds-algorithm.readthedocs.io/en/latest/documentation/).

The [unified documentation](https://meds-algorithm.readthedocs.io/en/latest/) also contains the
template workflow, [implementation prompt builder](https://meds-algorithm.readthedocs.io/en/latest/prompt-builder/),
manual tutorial, publishing guides and API/UML references.

## Package layout

```text
src/meds_algorithm/
├── CONTRACT.md                 # canonical normative specification, included in the wheel
├── spec.py                     # installed specification reader
├── algorithms.py               # Algorithm and profile ABCs, lifecycle order
├── requests.py                 # frozen per-step requests and CLI field mappings
├── configuration.py            # AlgorithmConfig, NNConfig and execution options
├── serialization.py            # strict, versioned config/request JSON serialization
├── runner.py                   # validate, execute, measure, publish; CLI adapter
├── scaling.py                  # optional ScalableNNConfig and budget-run curves for scaling studies
├── orchestration/              # optional Hydra planning, local subprocesses and Submitit jobs
├── contracts/commands.py       # derived step specifications and validation
├── artifacts/
│   ├── references.py           # lazy typed artifact references and payload metadata
│   ├── manifest.py             # measured artifacts, envelope reading and digests
│   ├── publication.py          # unique staging, exclusive writers and overwrite rollback
│   ├── inputs.py               # resolve recorded upstream artifact paths
│   └── results.py              # structured run evidence
├── runtime/
│   ├── provenance.py           # explicitly supplied algorithm checkout
│   ├── resources.py            # process-tree memory sampling and platform fallback
│   └── process.py              # bounded subprocess execution
├── data/                       # split selection, key-only index reads, context targets
├── tasks/spec.py               # TaskSpec and RelaxationLedger
├── evaluation/predictions.py   # keyed probabilities and post-score truth attachment
├── integrations/meds_dev.py    # per-profile registration and CLI
└── conformance/                # assertions, synthetic fixtures, full-lifecycle checks,
                               # opt-in MEDS-DEV provisioning and algorithm adapter result types
```

## Installation and dependencies

Install from PyPI with `pip install 'meds-algorithm[data]'`. Pin a released version in algorithm
repositories for reproducible environments. For package-index release checks and publishing setup,
see the [release guide](https://github.com/McDermottHealthAI/meds-algorithm/blob/main/RELEASING.md).

- Base package: PyYAML; no dataframe engine, test runner, GPU or algorithm framework is imported by base APIs.
- `data` extra: Polars for index/target reads and prediction validation.
- `orchestration` extra: Hydra configuration and Submitit; see the [prototype runner guide](src/meds_algorithm/ORCHESTRATION.md).
- `conformance` extra: pytest, Polars, PyArrow and the pinned MEDS evaluation schema implementation.
- `test` extra: dependencies for developing and testing this package.

The installed CLI provides `meds-algorithm-spec`, `meds-algorithm-resolve-input`, and
`meds-algorithm-add-to-meds-dev`. Algorithm repositories provide their own `meds-algorithm` entry point.

New algorithm repositories implement `Algorithm` profile subclasses, receive frozen typed requests, and
execute through `AlgorithmRepository`/`StepRunner`. Their own frozen `AlgorithmConfig` subclass defines
hyperparameters, defaults and validation. Use `config_file=...` for a JSON/YAML values mapping or a
previously saved `config.json`. Typed prediction execution requires the `data` extra. See the
[architecture guide](https://github.com/McDermottHealthAI/meds-algorithm/blob/main/ARCHITECTURE.md) for the complete ownership and serialization algorithm.

Neural algorithms can extend `NNConfig` for a capacity multiplier, learning rate, batch size,
weight decay and dropout. Concrete algorithms define the multiplier-to-architecture mapping and training
defaults. See [neural configuration and scaling](https://github.com/McDermottHealthAI/meds-algorithm/blob/main/ARCHITECTURE.md#neural-network-configuration-and-scaling-experiments)
for an extensible example and the recommended upstream ownership of data scaling.

## Ownership

The template imports this package directly; it does not generate a `meds_algorithm_contract` package or
copy these implementations. Generated files contain algorithm command skeletons, selected profile YAMLs,
execution adapters in `tests/e2e.py`, algorithm-specific tests, and project/cluster configuration.
Family sharing belongs inside one algorithm-family repository with several profiles. Tokenizers,
architectures, objectives, payload layouts and task translators remain algorithm-owned.

`CONTRACT.md` is the only normative document. Template documentation renders it from the installed
package. Algorithm `SPEC.md` files point to it; algorithm implementation reports record local decisions.

MEDS-DEV's upstream interface still uses `model.yaml`, `src/MEDS_DEV/models`, `meds-dev-model` and
`model=`. Its `model.yaml` names one of this package's profiles and gives one command per step of it.
Registration copies the local `algorithms/<profile>/model.yaml` into that interface; these upstream names are
not part of this package's rename.

## Publication, provenance and measurement

Pass the algorithm checkout explicitly to `StepRunner(repo=algorithm_root)`. The package never
infers the algorithm from its own installation path or the working directory. Without a supplied checkout,
commit and dirty state are unknown (`null`); wheel deployments must retain algorithm build provenance
separately rather than inventing a checkout revision.

Publication uses a unique sibling staging directory and an exclusive destination lock. A new artifact
appears in one rename. Overwrite retains the old directory as a backup until the new directory is
published, and restores it if publication fails. Replacement uses two renames, so concurrent readers
can briefly observe an absent destination. Prefer immutable output paths for concurrent readers.
This is not a power-loss transaction: after a process crash, inspect the `.lock`, `.staging-*` and
`.backup-*` siblings before manually recovering. If restoration itself fails, the exception names the
preserved backup; it is never silently deleted. Locks apply to cooperating core writers.

Linux sampling visits the children of every process thread, including subprocesses launched by worker
threads. Sampling can miss short-lived peaks; inaccessible descendants are not a complete measurement.
On platforms without `/proc`, use process-only `getrusage` when available; otherwise report unavailable
values as `null`. GPU instrumentation remains the algorithm/framework's responsibility.

## Validation

See [the test catalogue](src/meds_algorithm/TESTING.md) for what each test checks, why it exists, and the limits of the suite.

```bash
uv sync --extra test --group dev
uv run ruff check .
uv run ruff format --check .
uv run pytest -q
uv build
```

Tests inject publication/restoration failures, launch a child from a worker thread, check explicit
algorithm provenance, reject missing/mixed/overlapping label inputs, and exercise all six lifecycles with
synthetic command implementations. Full-lifecycle conformance reruns algorithm adapters with forbidden
outcomes removed, and again with every evaluated future rewritten, with fresh artifacts; a null-world run checks
chance-level discrimination of the future; algorithm-specific cutoff, frozen-weight, compatibility and primary
behavior tests remain required. Package tests do not establish scientific validity of a downstream algorithm.

MEDS-DEV provisioning requires explicit `-m meds_dev` or `-m real_data` selection; setting
`MEDS_DEV_DIR` only supplies a source checkout. Unit tests do not download a real dataset or launch
training. Keep each algorithm's data-access and cluster approval rules in its own repository.

## Changes

### 0.4.0a11 (2026-12-19)

- `meds-algorithm-add-to-meds-dev` registers a profile at `src/MEDS_DEV/models/<name>/<profile>/`, the MEDS-DEV
  model `<name>/<profile>` (`integrations.meds_dev.model_name`), instead of `<name>__<profile>/`: an
  algorithm's profiles share one folder, as MEDS-DEV's own models do. `--pin [VERSION]` installs the released
  package (`<project name>==<version>`) instead of the editable checkout, so the folder can go into a pull
  request to MEDS-DEV. Each profile gets a starter `README.md` from its descriptor's metadata and
  `<name>/README.md` lists the profiles; a README whose marker line was removed is kept.

### 0.4.0a10 (2026-12-15)

- Optional scaling interface (`meds_algorithm.scaling`): an algorithm whose config extends `ScalableNNConfig`
  states its parameter count (preferably non-embedding), training FLOPs per token, the dataset values those need
  (`with_data(prepared_data_dir)`), its rule for an architecture of a given size and the schedules it can train
  to a FLOP budget. A budget run (`train_flops_budget`) writes its tuning-loss curve to
  `scaling/run.json` in the pretrained artifact (`TrainingCurve`), in scale-ladder's family-neutral format, so
  scaling tools can draw isoFLOP curves and plan runs. The shared suite gains
  `test_scaling_interface_is_consistent` (skipped unless a configuration is scalable);
  `conformance.scaling.assert_training_curve` checks a real budget run.

### 0.4.0a9 (2026-12-15)

- Add `meds_algorithm.estimators` (optional extras `scope` and `scope-torch`): the SCOPE zero-shot estimator
  ([arXiv 2602.03730](https://arxiv.org/abs/2602.03730)), which gives lower-variance estimates than plain Monte Carlo
  from the same generated futures (PR #27). `infer_trajectories` stays task-independent: algorithms declare a
  `ScopeCoverage` before generation, accumulate compact per-sample summaries during decoding (`ScopeAccumulator`,
  `scope_torch.TorchScopeAccumulator`, and an SGLang `ScopeLogitProcessor` tested with fake requests only), and
  `estimate_scope` answers each task window from them. ACES predicates are expanded over the vocabulary
  (`event_from_aces_predicate`); value bounds, `and(...)` and undeclared events are rejected, never treated as
  probability 0. CONTRACT sections 3.1, 4 and 9 and [Zero-shot](docs/zero-shot.md) describe the summaries and
  when the estimate is unbiased.

### 0.4.0a8 (2026-12-08)

- The `meds_dev` tier pins MEDS-DEV `main` (`ec07466`), whose `model.yaml` names a `profile` and gives one
  command per step (MEDS-DEV PR #380) and accepts an optional `metadata.display_name` (PR #476). The shared
  descriptor test checks that format and rejects the retired `commands` slots, so algorithms must regenerate or
  migrate `algorithms/<profile>/model.yaml` (see [Running](docs/running.md#meds-dev)).

### 0.4.0a7 (2026-11-24)

- `execution=slurm` accepts a released, non-editable installed distribution of the algorithm (e.g. installed from
  PyPI) as well as a clean committed checkout. The plan records the distribution's name and version, and each SLURM
  worker checks that the same version is still installed before running its stage.

### 0.4.0a6 (2026-11-24)

- Add temporal-leakage conformance (`conformance/temporal.py`): `test_end_to_end` reruns the lifecycle with every
  evaluated subject's events after its latest prediction time rewritten and requires predictions identical up to floating-point rounding (relative 1e-12);
  the new inherited `test_null_world_predictions_are_at_chance` runs non-zero-shot profiles on a null world whose
  future is independent of its past. `run_e2e` adapters must honour a perturbed `external_meds_dir` and accept the
  `null_world` dataset. The suite grows from 38 to 44 collected tests.
- The future-blind rerun compares probabilities to a relative tolerance of 1e-12 (`FUTURE_BLIND_RTOL`) instead of
  bit for bit: a leak-free polars score moved by one unit in the last place on a GitHub runner, while the smallest
  measured leak moves a probability by about 1e-7.
- Stop the owned process group when the caller is terminated.
- Add an explicit raw-data access guard to the implementation prompt.
- Consolidate the template guides, implementation prompt and interactive builder on Read the Docs;
  use Read the Docs as the only documentation host.
- Configure Read the Docs hosting with the existing MkDocs theme and docs dependency group; update
  documentation links and document Read the Docs hosting.
- Host the algorithm catalogue and its release-observation workflow in this ecosystem repository.
- Add independently built documentation; catalogue metadata and tooling are excluded from Python distributions.

### 0.4.0a5 (2026-11-03)

- Add an optional profile-runner prototype: shared Hydra schema, resolved dry-run plans, local
  subprocess execution and dependent Submitit SLURM jobs. Existing per-step APIs remain unchanged.

- Ship an opt-in `AlgorithmConformanceTests` acceptance suite and typed `AlgorithmCase` adapter;
  generated repositories inherit the checks and retain algorithm-specific scientific tests.
- Remove `Command` and `LegacyAlgorithmRepository`; all algorithm execution uses typed profiles and the runner.
- Rename fitted prediction request fields to `fitted_algorithm` and bump those request schemas to 2.
  External CLI argument names stay unchanged. Old request envelopes require explicit migration.
- Require complete recorded fitted-input configuration instead of filling missing historical fields.
- Expose `StepSpec.from_request_type` as the typed specification factory.
- Separate configuration, every concrete request type, artifacts and execution in the UML guide;
  include the per-test catalogue in the installed package.

### 0.4.0a4

- Rename the repository/distribution from `meds-algorithm-core` to `meds-algorithm`, the Python package
  from `meds_algorithm_core` to `meds_algorithm`, and the contract command to `meds-algorithm-spec`.
  Update imports and dependency pins together. No old-name aliases are installed; serialized envelopes
  with old package-qualified type names require an explicit migration before loading.

### 0.4.0a3

- Add optional `NNConfig(AlgorithmConfig)` with a scalar capacity multiplier and strict immutable settings,
  inherited serialization, validation and runner provenance, without neural-framework dependencies.
- Document capacity semantics, configuration sweeps and the distinction between implemented configuration
  and future upstream data-scaling/consumption-reporting integrations.

### 0.4.0a2

- Add optional `AlgorithmConfig.additional_predicates_file` for dataset-specific feature predicates.
  Preprocessing composes it with the base, rejects duplicate names/keys, preserves the resolved file
  and source digests, and keeps task predicates unchanged. Later steps do not reopen temporary sources.

### 0.4.0a1

- Add profile ABCs, typed requests/artifact references and a shared runner that owns validation,
  measured publication and post-score truth attachment.
- Add strict immutable algorithm-owned configuration and versioned config/request serialization; record
  complete resolved values, upstream manifest identities and key-only index identities.
- Derive profile/step metadata from the new classes. Rename the package, Python API, CLI and artifact
  types/arguments to algorithm terminology under contract version 4. No old-name aliases are installed;
  migrations remain separate. Mapping-based execution is available as `LegacyAlgorithmRepository`.
- Include the canonical API/UML architecture guide in the wheel for downstream documentation.

### 0.3.0a3

- Compare seeded full-lifecycle predictions with and without forbidden labels, preserving separate
  training, index and evaluation inputs.
- Validate original and rerun probabilities across every prediction shard, and accept a separate
  evaluation index when checking context-label overlap.
- Terminate subprocess trees on timeout or interruption; deliberately detached services are unsupported.

### 0.3.0a2

- Complete the extraction of shared artifact, runtime, data, task, evaluation, MEDS-DEV and
  conformance utilities from the template; replace the reserved placeholder modules with implementations.
- Add exclusive artifact writers, overwrite rollback, explicit algorithm-checkout provenance and
  process-tree memory sampling with platform fallbacks.
- Reject ambiguous splits, overlapping context/evaluation keys, invalid probabilities and malformed
  artifact manifests; rerun complete profile lifecycles to check for outcome-label leakage.
- Make the core package the source of the contract and shared tests, removing generated copies from
  the template. Migration of existing algorithm repositories is separate.

### 0.3.0a1

- Introduce contract version 3, profile/command definitions, the installed specification reader and
  a key-only prediction index reader.
