"""Shared MEDS algorithm infrastructure; data dependencies are imported only when used."""

from .algorithms import (
    Algorithm,
    FinetuneAlgorithm,
    PredictOnlyAlgorithm,
    PretrainedAlgorithm,
    ProbeAlgorithm,
    SupervisedAlgorithm,
    ZeroShotDirectAlgorithm,
    ZeroShotMaterializedAlgorithm,
)
from .artifacts.manifest import digest_config, digest_file, measured_artifact, read_manifest
from .artifacts.references import (
    ArtifactDestination,
    ArtifactReference,
    EmbeddingsArtifact,
    FinetunedAlgorithmArtifact,
    PayloadMetadata,
    PredictionsArtifact,
    PreparedDataArtifact,
    PretrainedAlgorithmArtifact,
    ProbeAlgorithmArtifact,
    SupervisedAlgorithmArtifact,
    TrajectoriesArtifact,
)
from .artifacts.results import write_run_result
from .configuration import AlgorithmConfig, ExecutionOptions, NNConfig
from .contracts.commands import (
    ALGORITHM_PROFILES,
    STEP_SPECS,
    ZERO_SHOT_TASK_COMMANDS,
    ArtifactInput,
    ArtifactType,
    CommandName,
    StepSpec,
)
from .data.index import read_index, split_files
from .data.labels import read_context_labels
from .evaluation.predictions import attach_ground_truth, check_decoded
from .runner import AlgorithmRepository, StepRunner
from .runtime.reporting import report_compute, report_top_features, report_training
from .tasks.spec import RelaxationLedger, TaskSpec
from .version import CONTRACT_VERSION

__all__ = [
    "ALGORITHM_PROFILES",
    "CONTRACT_VERSION",
    "STEP_SPECS",
    "ZERO_SHOT_TASK_COMMANDS",
    "Algorithm",
    "AlgorithmConfig",
    "AlgorithmRepository",
    "ArtifactDestination",
    "ArtifactInput",
    "ArtifactReference",
    "ArtifactType",
    "CommandName",
    "EmbeddingsArtifact",
    "ExecutionOptions",
    "FinetuneAlgorithm",
    "FinetunedAlgorithmArtifact",
    "NNConfig",
    "PayloadMetadata",
    "PredictOnlyAlgorithm",
    "PredictionsArtifact",
    "PreparedDataArtifact",
    "PretrainedAlgorithm",
    "PretrainedAlgorithmArtifact",
    "ProbeAlgorithm",
    "ProbeAlgorithmArtifact",
    "RelaxationLedger",
    "StepRunner",
    "StepSpec",
    "SupervisedAlgorithm",
    "SupervisedAlgorithmArtifact",
    "TaskSpec",
    "TrajectoriesArtifact",
    "ZeroShotDirectAlgorithm",
    "ZeroShotMaterializedAlgorithm",
    "attach_ground_truth",
    "check_decoded",
    "digest_config",
    "digest_file",
    "measured_artifact",
    "read_context_labels",
    "read_index",
    "read_manifest",
    "report_compute",
    "report_top_features",
    "report_training",
    "split_files",
    "write_run_result",
]
