from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

try:
    import resource
except ImportError:
    resource = None


def _rss_bytes(value: int) -> int:
    # Linux reports KiB; macOS reports bytes. sys.platform is deliberately avoided so unusual Unix
    # implementations can override/report their method rather than receiving a false portable claim.
    return value * 1024 if sys.platform != "darwin" else value


class _ProcessTreeMemorySampler:
    """Sample aggregate PSS/RSS for this process and its live descendants on Linux."""

    def __init__(self, interval_seconds: float = 0.25) -> None:
        self.interval_seconds = interval_seconds
        self.peak_pss_bytes: int | None = None
        self.peak_rss_bytes: int | None = None
        self.source = "linux_proc_smaps_rollup" if Path("/proc/self/smaps_rollup").is_file() else "getrusage"
        self.includes_descendants = self.source == "linux_proc_smaps_rollup"
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="meds-memory-sampler", daemon=True)

    def start(self) -> None:
        self._sample()
        self._thread.start()

    def stop(self) -> None:
        self._sample()
        self._stop.set()
        self._thread.join(timeout=max(1.0, self.interval_seconds * 4))
        self._sample()
        if self.peak_rss_bytes is None:
            self.includes_descendants = False
            if resource is not None:
                self.source = "getrusage"
                usage = resource.getrusage(resource.RUSAGE_SELF)
                self.peak_rss_bytes = _rss_bytes(usage.ru_maxrss)
            else:
                self.source = "unavailable"

    def _run(self) -> None:
        while not self._stop.wait(self.interval_seconds):
            self._sample()

    @staticmethod
    def _process_tree(root_pid: int) -> set[int]:
        found: set[int] = set()
        pending = [root_pid]
        while pending:
            pid = pending.pop()
            if pid in found:
                continue
            found.add(pid)
            try:
                tasks = list(Path(f"/proc/{pid}/task").iterdir())
            except OSError:
                continue
            for task in tasks:
                try:
                    pending.extend(int(value) for value in (task / "children").read_text().split())
                except (OSError, ValueError):
                    continue
        return found

    @staticmethod
    def _smaps(pid: int) -> tuple[int, int] | None:
        try:
            values = {}
            for line in Path(f"/proc/{pid}/smaps_rollup").read_text().splitlines():
                key, separator, rest = line.partition(":")
                if separator and key in {"Pss", "Rss"}:
                    values[key] = int(rest.split()[0]) * 1024
            return values["Pss"], values["Rss"]
        except (FileNotFoundError, KeyError, PermissionError, ProcessLookupError, ValueError):
            return None

    def _sample(self) -> None:
        if self.source != "linux_proc_smaps_rollup":
            return
        samples = [sample for pid in self._process_tree(os.getpid()) if (sample := self._smaps(pid))]
        if not samples:
            return
        if len(samples) != len(self._process_tree(os.getpid())):
            self.includes_descendants = False
        pss = sum(sample[0] for sample in samples)
        rss = sum(sample[1] for sample in samples)
        self.peak_pss_bytes = max(self.peak_pss_bytes or 0, pss)
        self.peak_rss_bytes = max(self.peak_rss_bytes or 0, rss)


def _loaded_torch():
    """torch only if the algorithm already imported it; never import it just to measure."""
    return sys.modules.get("torch")


def _cuda_initialized(torch) -> bool:
    # Querying an uninitialized CUDA runtime would create contexts (memory, fork safety) on the
    # algorithm's behalf, so only an already-initialized runtime is read.
    try:
        return bool(torch.cuda.is_available() and torch.cuda.is_initialized())
    except Exception:
        return False


class _GpuPeakMemory:
    """Peak CUDA allocator memory of this process during one command, summed over visible devices."""

    def __init__(self) -> None:
        self.peak_allocated_bytes: int | None = None
        self.peak_reserved_bytes: int | None = None
        self.source: str | None = None

    def start(self) -> None:
        torch = _loaded_torch()
        if torch is None or not _cuda_initialized(torch):
            return
        try:
            for device in range(torch.cuda.device_count()):
                torch.cuda.reset_peak_memory_stats(device)
        except Exception:
            return

    def stop(self) -> None:
        # If torch or CUDA started during the command, its peaks began at zero and no reset was needed.
        torch = _loaded_torch()
        if torch is None or not _cuda_initialized(torch):
            return
        try:
            devices = range(torch.cuda.device_count())
            allocated = sum(int(torch.cuda.max_memory_allocated(device)) for device in devices)
            reserved = sum(int(torch.cuda.max_memory_reserved(device)) for device in devices)
        except Exception:
            return
        self.peak_allocated_bytes, self.peak_reserved_bytes, self.source = allocated, reserved, "torch.cuda"

    def as_dict(self) -> dict[str, Any]:
        return {
            "peak_allocated_bytes": self.peak_allocated_bytes,
            "peak_reserved_bytes": self.peak_reserved_bytes,
            "source": self.source,
        }


def _cpu_model() -> str | None:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            key, separator, value = line.partition(":")
            if separator and key.strip() in {"model name", "Model"} and value.strip():
                return value.strip()
    except OSError:
        pass
    return platform.processor().strip() or None


def _logical_cpus() -> int | None:
    # CPUs this process may run on (a scheduler allocation), not the whole node, when the OS says.
    try:
        return len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return os.cpu_count()


def _memory_total_bytes() -> int | None:
    try:
        return int(os.sysconf("SC_PAGE_SIZE")) * int(os.sysconf("SC_PHYS_PAGES"))
    except (AttributeError, OSError, ValueError):
        pass
    if sys.platform == "win32":
        import ctypes

        class _MemoryStatus(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        status = _MemoryStatus()
        status.dwLength = ctypes.sizeof(_MemoryStatus)
        try:
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return int(status.ullTotalPhys)
        except Exception:
            return None
    return None


def _nvidia_smi_gpus() -> list[dict[str, Any]]:
    """GPU names and memory from nvidia-smi, restricted to CUDA_VISIBLE_DEVICES when it names them."""
    executable = shutil.which("nvidia-smi")
    if executable is None:
        return []
    try:
        output = subprocess.run(
            [executable, "--query-gpu=index,uuid,name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    wanted = None if visible is None else [item.strip() for item in visible.split(",") if item.strip()]
    rows = []
    for line in output.splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) != 4:
            continue
        index, uuid, name, memory_mib = fields
        rows.append((index, uuid, name, memory_mib))
    if wanted is not None:
        # Visible devices are integer indices or (prefixes of) UUIDs; the UUID is only matched, never written.
        selected = []
        for item in wanted:
            match = next(
                (
                    row
                    for row in rows
                    if item == row[0] or (item.startswith("GPU-") and row[1].startswith(item))
                ),
                None,
            )
            if match is None:
                break  # Invalid entries end CUDA's device list.
            selected.append(match)
        rows = selected
    gpus = []
    for _, _, name, memory_mib in rows:
        try:
            memory = int(float(memory_mib) * 1024 * 1024)
        except ValueError:
            memory = None
        gpus.append({"name": name, "memory_total_bytes": memory})
    return gpus


def _gpus(torch) -> list[dict[str, Any]]:
    if torch is not None and _cuda_initialized(torch):
        try:
            return [
                {
                    "name": str(properties.name),
                    "memory_total_bytes": int(properties.total_memory),
                }
                for properties in (
                    torch.cuda.get_device_properties(device) for device in range(torch.cuda.device_count())
                )
            ]
        except Exception:
            pass
    return _nvidia_smi_gpus()


def _mps_available(torch) -> bool:
    try:
        return bool(torch is not None and torch.backends.mps.is_available())
    except Exception:
        return False


def hardware_summary() -> dict[str, Any]:
    """Coarse hardware description safe to publish: no hostname, user, path or device identifiers."""
    torch = _loaded_torch()
    gpus = _gpus(torch)
    accelerator = "cuda" if gpus else "mps" if _mps_available(torch) else None
    return {
        "cpu_model": _cpu_model(),
        "logical_cpus": _logical_cpus(),
        "memory_total_bytes": _memory_total_bytes(),
        "gpus": gpus,
        "accelerator": accelerator,
    }
