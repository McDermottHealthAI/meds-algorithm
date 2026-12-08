"""Algorithm-reported facts and coarse hardware land in the running command's manifest, privately."""

import platform
import subprocess
import sys
import threading
import types
from dataclasses import dataclass

import pytest
import yaml

import meds_algorithm
from meds_algorithm import (
    AlgorithmConfig,
    AlgorithmRepository,
    PayloadMetadata,
    SupervisedAlgorithm,
    measured_artifact,
    read_manifest,
    report_compute,
    report_top_features,
    report_training,
)
from meds_algorithm.runtime import resources
from meds_algorithm.runtime.reporting import collecting_reports


def publish(path, **kwargs):
    return measured_artifact(
        path,
        artifact_type="patients",
        command="preprocess_data",
        producer="test.algorithm",
        payload_format="test/v1",
        **kwargs,
    )


def test_report_compute_validates_and_records(tmp_path):
    with collecting_reports() as reports:
        report_compute(1.2e18, 3.1e9, method="analytic")
    assert reports["compute"] == {"flops": {"total": 1.2e18, "per_sample": 3.1e9, "method": "analytic"}}
    with collecting_reports() as reports:
        report_compute(flops_per_sample=10, method="profiler")
        report_compute(flops_total=5, method="estimate")  # A later call replaces the earlier one.
    assert reports["compute"]["flops"] == {"total": 5.0, "per_sample": None, "method": "estimate"}
    for kwargs in (
        {"flops_total": 1.0, "method": "guess"},
        {"method": "analytic"},
        {"flops_total": -1.0, "method": "analytic"},
        {"flops_total": float("nan"), "method": "analytic"},
        {"flops_total": True, "method": "analytic"},
    ):
        with collecting_reports(), pytest.raises(ValueError):
            report_compute(**kwargs)
    with pytest.raises(TypeError):
        report_compute(1.0, 2.0, "analytic")  # method is keyword-only


def test_report_training_validates_status_and_iterations():
    with collecting_reports() as reports:
        report_training("early_stopped", n_iterations=40, best_iteration=32)
    assert reports["training"] == {"status": "early_stopped", "n_iterations": 40, "best_iteration": 32}
    with collecting_reports() as reports:
        report_training("not_applicable")
    assert reports["training"] == {"status": "not_applicable", "n_iterations": None, "best_iteration": None}
    for args in (("done",), ("converged", -1), ("converged", 1.5), ("converged", 3, 4), ("converged", True)):
        with collecting_reports(), pytest.raises(ValueError):
            report_training(*args)


def test_top_features_floor_is_applied_before_ranking_and_counts_are_not_written():
    features = [
        ("RARE//CODE", 9.0, 19),  # Largest importance but below the floor: never named.
        ("LAB//50912//mg/dL", 0.123456789, 20),
        ("DIAGNOSIS//ICD10//I10", -0.5, 500),
        ("MEDICATION//A", 0.2, 21),
        ("MEDICATION//B", 0.2, 1000),
    ]
    with collecting_reports() as reports:
        report_top_features(features, top_k=3)
    assert reports["top_features"] == {
        "config": {"min_subjects": 20, "top_k": 3},
        "features": [
            {"rank": 1, "code": "DIAGNOSIS//ICD10//I10", "importance": -0.5},
            {"rank": 2, "code": "MEDICATION//A", "importance": 0.2},
            {"rank": 3, "code": "MEDICATION//B", "importance": 0.2},
        ],
    }
    with collecting_reports() as reports:
        report_top_features(iter(features), min_subjects=100)
    assert reports["top_features"]["config"] == {"min_subjects": 100, "top_k": 20}
    assert [feature["code"] for feature in reports["top_features"]["features"]] == [
        "DIAGNOSIS//ICD10//I10",
        "MEDICATION//B",
    ]
    with collecting_reports() as reports:
        report_top_features([("LAB//X", 0.123456789, 20), ("LAB//Y", 123456.7, 20)])
    assert [feature["importance"] for feature in reports["top_features"]["features"]] == [123500.0, 0.1235]
    written = reports["top_features"]["features"]
    assert all(set(feature) == {"rank", "code", "importance"} for feature in written)
    with collecting_reports() as reports:
        report_top_features([("RARE", 1.0, 3)])
    assert reports["top_features"]["features"] == []


@pytest.mark.parametrize(
    ("features", "kwargs"),
    [
        ([("A", 1.0, 20)], {"min_subjects": 19}),
        ([("A", 1.0, 20)], {"top_k": 0}),
        ([("A", 1.0, 20), ("A", 2.0, 20)], {}),
        ([("", 1.0, 20)], {}),
        ([("A", float("inf"), 20)], {}),
        ([("A", 1.0, None)], {}),
        ([("A", 1.0, -1)], {}),
    ],
)
def test_top_features_reject_invalid_input_and_lower_floors(features, kwargs):
    with collecting_reports(), pytest.raises(ValueError):
        report_top_features(features, **kwargs)


def test_reports_outside_a_command_warn_and_record_nothing(tmp_path):
    with pytest.warns(RuntimeWarning, match="outside a running command"):
        report_training("converged")
    with publish(tmp_path / "artifact"):
        pass
    assert "reported" not in read_manifest(tmp_path / "artifact")
    with pytest.raises(ValueError):
        report_training("bogus")  # Validation still runs outside a command.


def test_manifest_records_reports_only_from_its_own_command(tmp_path):
    with publish(tmp_path / "quiet"):
        pass
    assert "reported" not in read_manifest(tmp_path / "quiet")

    with publish(tmp_path / "loud"):
        report_training("converged", n_iterations=12, best_iteration=12)
        worker = threading.Thread(target=lambda: report_compute(flops_total=2e12, method="analytic"))
        worker.start()
        worker.join()
    manifest = read_manifest(tmp_path / "loud")
    assert manifest["reported"] == {
        "compute": {"flops": {"total": 2e12, "per_sample": None, "method": "analytic"}},
        "training": {"status": "converged", "n_iterations": 12, "best_iteration": 12},
    }

    with pytest.raises(RuntimeError), publish(tmp_path / "failed"):
        report_training("diverged")
        raise RuntimeError("algorithm failed")
    with publish(tmp_path / "next"):
        pass
    assert "reported" not in read_manifest(tmp_path / "next")
    with (
        pytest.raises(ValueError, match="common envelope"),
        publish(tmp_path / "reserved", manifest_fields={"reported": {}}),
    ):
        pass


@dataclass(frozen=True)
class ReportingConfig(AlgorithmConfig):
    top_features: bool = False


class ReportingAlgorithm(SupervisedAlgorithm):
    name = "reporting"
    config_type = ReportingConfig

    def preprocess_data(self, request):
        report_training("not_applicable")
        if self.config.top_features:
            report_top_features([("LAB//A", 0.5, 25)])
        return PayloadMetadata("reporting-test")

    def train_supervised(self, request):
        raise NotImplementedError

    def predict_supervised(self, request):
        raise NotImplementedError


def test_algorithm_reports_reach_the_runner_manifest(tmp_path):
    meds = tmp_path / "meds"
    meds.mkdir()
    output = tmp_path / "prepared"
    AlgorithmRepository({"supervised": ReportingAlgorithm}).run(
        "preprocess_data",
        {"external_meds_dir": str(meds), "output_data_dir": str(output)},
        profile="supervised",
    )
    assert read_manifest(output)["reported"] == {
        "training": {"status": "not_applicable", "n_iterations": None, "best_iteration": None}
    }


def test_hardware_is_coarse_and_carries_no_host_identity(tmp_path, monkeypatch):
    monkeypatch.setattr(resources.shutil, "which", lambda name: None)
    with publish(tmp_path / "artifact"):
        pass
    manifest = read_manifest(tmp_path / "artifact")
    hardware = manifest["resources"]["hardware"]
    assert set(hardware) == {"cpu_model", "logical_cpus", "memory_total_bytes", "gpus", "accelerator"}
    assert isinstance(hardware["logical_cpus"], int) and hardware["logical_cpus"] >= 1
    assert hardware["memory_total_bytes"] is None or hardware["memory_total_bytes"] > 0
    assert hardware["gpus"] == [] and hardware["accelerator"] in (None, "mps")
    assert manifest["resources"]["measurement"]["schema_version"] == "2"
    text = yaml.safe_dump(manifest["resources"])
    for identity in {platform.node(), platform.node().split(".")[0]} - {""}:
        assert identity not in text
    assert str(tmp_path) not in text


def test_nvidia_smi_gpus_follow_visible_devices_and_tolerate_absence(monkeypatch):
    output = (
        "0, GPU-aaaa1111, NVIDIA A100-SXM4-80GB, 81920\n"
        "1, GPU-bbbb2222, NVIDIA A100-SXM4-80GB, 81920\n"
        "2, GPU-cccc3333, Tesla V100-SXM2-32GB, 32768\n"
    )
    monkeypatch.setattr(resources.shutil, "which", lambda name: "/usr/bin/nvidia-smi")
    monkeypatch.setattr(
        resources.subprocess, "run", lambda *args, **kwargs: subprocess.CompletedProcess(args, 0, output, "")
    )
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    assert len(resources._nvidia_smi_gpus()) == 3
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,GPU-aaaa")
    assert resources._nvidia_smi_gpus() == [
        {"name": "Tesla V100-SXM2-32GB", "memory_total_bytes": 32768 * 1024 * 1024},
        {"name": "NVIDIA A100-SXM4-80GB", "memory_total_bytes": 81920 * 1024 * 1024},
    ]
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    assert resources._nvidia_smi_gpus() == []
    assert "GPU-" not in yaml.safe_dump(resources._nvidia_smi_gpus())

    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired(args, 5)

    monkeypatch.setattr(resources.subprocess, "run", timeout)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
    assert resources._nvidia_smi_gpus() == []
    monkeypatch.setattr(resources.shutil, "which", lambda name: None)
    assert resources._nvidia_smi_gpus() == []


def fake_torch(*, initialized=True):
    """A stand-in for an already-imported torch with two CUDA devices."""
    calls = []
    peaks = {0: (100, 200), 1: (30, 40)}
    cuda = types.SimpleNamespace(
        is_available=lambda: True,
        is_initialized=lambda: initialized,
        device_count=lambda: 2,
        reset_peak_memory_stats=lambda device: calls.append(("reset", device)),
        max_memory_allocated=lambda device: peaks[device][0],
        max_memory_reserved=lambda device: peaks[device][1],
        get_device_properties=lambda device: types.SimpleNamespace(
            name="NVIDIA A100-SXM4-80GB", total_memory=85_000_000_000
        ),
    )
    backends = types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: False))
    return types.SimpleNamespace(cuda=cuda, backends=backends), calls


def test_gpu_peaks_come_from_an_already_imported_torch(tmp_path, monkeypatch):
    torch, calls = fake_torch()
    monkeypatch.setitem(sys.modules, "torch", torch)
    with publish(tmp_path / "artifact"):
        pass
    resources_block = read_manifest(tmp_path / "artifact")["resources"]
    assert calls == [("reset", 0), ("reset", 1)]
    assert resources_block["gpu"] == {
        "peak_allocated_bytes": 130,
        "peak_reserved_bytes": 240,
        "source": "torch.cuda",
    }
    assert (
        resources_block["hardware"]["gpus"]
        == [{"name": "NVIDIA A100-SXM4-80GB", "memory_total_bytes": 85_000_000_000}] * 2
    )
    assert resources_block["hardware"]["accelerator"] == "cuda"


def test_gpu_measurement_never_imports_or_initializes_cuda(tmp_path, monkeypatch):
    torch, calls = fake_torch(initialized=False)
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setattr(resources.shutil, "which", lambda name: None)
    with publish(tmp_path / "uninitialized"):
        pass
    assert calls == []
    assert read_manifest(tmp_path / "uninitialized")["resources"]["gpu"]["source"] is None

    monkeypatch.delitem(sys.modules, "torch")
    with publish(tmp_path / "absent"):
        pass
    assert "torch" not in sys.modules
    assert read_manifest(tmp_path / "absent")["resources"]["gpu"] == {
        "peak_allocated_bytes": None,
        "peak_reserved_bytes": None,
        "source": None,
    }


def test_reporting_functions_are_public():
    for name in ("report_compute", "report_training", "report_top_features"):
        assert name in meds_algorithm.__all__
