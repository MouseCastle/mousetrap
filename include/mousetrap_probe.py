"""
mousetrap_probe.py — Zero-Dependency, Cross-Platform (Windows/Linux/macOS) Python Stage Probe
Emits the exact `===MOUSETRAP_METRICS_BEGIN===` JSON schema consumed by `mousetrap` and `mousetrap diff`,
plus an optional `torch.profiler` Kineto trace helper (`kineto_capture`).

Usage:
    import mousetrap_probe as mt

    run = mt.Run("TrainStep_Before", warmup_iters=4, measure_iters=20, work_items=1024)
    s_data = run.stage("CPU - DataPrep", "prepare_batch", thread="Main")
    s_step = run.stage("GPU - Forward",  "model_forward", thread="Main", memory_domain="device-vram")

    for i in range(24):
        if i == 4:
            run.mark_measure_start()
        active = i >= 4
        with s_data.work_scope(active, logical_bytes=4_000_000):
            batch = prepare_batch()
        with s_step.work_scope(active, logical_bytes=16_000_000):
            model_forward(batch)

    run.finish(True)
    mt.emit_json()
"""
from __future__ import annotations

import contextlib
import json
import sys
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


def _now_us() -> float:
    return time.perf_counter_ns() / 1000.0


@dataclass
class StageMeter:
    role: str
    fn: str
    thread: str = "T1"
    channel_out: str = ""
    memory_domain: str = "host-dram"
    numa_node: int = -1
    data_numa_node: int = -1
    compute_us: float = 0.0
    wait_us: float = 0.0
    host_launch_us: float = 0.0
    gpu_kernel_us: float = 0.0
    sync_wait_us: float = 0.0
    transfer_us: float = 0.0
    exposed_transfer_us: float = 0.0
    bytes_total: int = 0
    bar_bytes_total: int = 0
    flops_total: int = 0
    work_calls: int = 0
    wait_calls: int = 0
    has_wait: bool = False
    has_gpu_timing: bool = False
    has_transfer_timing: bool = False
    uses_tensor_core: bool = False

    def set_domain(self, domain: str) -> "StageMeter":
        self.memory_domain = domain
        return self

    def set_numa(self, exec_node: int, data_node: int = -1) -> "StageMeter":
        self.numa_node = exec_node
        self.data_numa_node = data_node if data_node >= 0 else exec_node
        if exec_node >= 0 and self.data_numa_node >= 0 and exec_node != self.data_numa_node and self.memory_domain == "host-dram":
            self.memory_domain = "numa-remote"
        return self

    @contextlib.contextmanager
    def work_scope(self, active: bool = True, logical_bytes: int = 0, bar_bytes: int = 0, flops: int = 0):
        if not active:
            yield
            return
        t0 = _now_us()
        try:
            yield
        finally:
            self.compute_us += _now_us() - t0
            self.bytes_total += int(logical_bytes)
            self.bar_bytes_total += int(bar_bytes)
            self.flops_total += int(flops)
            self.work_calls += 1

    @contextlib.contextmanager
    def wait_scope(self, active: bool = True):
        self.has_wait = True
        if not active:
            yield
            return
        t0 = _now_us()
        try:
            yield
        finally:
            self.wait_us += _now_us() - t0
            self.wait_calls += 1

    def record_gpu_launch(
        self,
        launch_us: float,
        kernel_us: float,
        sync_us: float = 0.0,
        logical_bytes: int = 0,
        flops: int = 0,
        tensor_core: bool = False,
    ) -> None:
        self.has_gpu_timing = True
        self.host_launch_us += launch_us
        self.gpu_kernel_us += kernel_us
        self.sync_wait_us += sync_us
        self.compute_us += launch_us + kernel_us + sync_us
        self.bytes_total += int(logical_bytes)
        self.flops_total += int(flops)
        self.uses_tensor_core = self.uses_tensor_core or bool(tensor_core)
        self.work_calls += 1

    def to_dict(self, measure_iters: int) -> Dict[str, Any]:
        inv = (1.0 / measure_iters) if measure_iters > 0 else 1.0
        d: Dict[str, Any] = {
            "id": self.fn,
            "role": self.role,
            "thread": self.thread,
            "us": round(self.compute_us * inv, 3),
        }
        if self.has_wait:
            d["waitUs"] = round(self.wait_us * inv, 3)
        if self.has_gpu_timing:
            d["hostLaunchUs"] = round(self.host_launch_us * inv, 3)
            d["gpuKernelUs"] = round(self.gpu_kernel_us * inv, 3)
            d["syncWaitUs"] = round(self.sync_wait_us * inv, 3)
        if self.has_transfer_timing:
            d["transferUs"] = round(self.transfer_us * inv, 3)
            d["exposedTransferUs"] = round(self.exposed_transfer_us * inv, 3)
        if self.bytes_total > 0:
            d["bytesPerIter"] = round(self.bytes_total * inv)
        if self.flops_total > 0:
            d["flopsPerIter"] = round(self.flops_total * inv)
        if self.uses_tensor_core:
            d["usesTensorCore"] = True
        if self.bar_bytes_total > 0:
            d["barBytesPerIter"] = round(self.bar_bytes_total * inv)
        if self.memory_domain != "host-dram":
            d["memoryDomain"] = self.memory_domain
        if self.numa_node >= 0:
            d["numaNode"] = self.numa_node
            d["dataNumaNode"] = self.data_numa_node
        if self.channel_out:
            d["channelOut"] = self.channel_out
        return d


class _Session:
    def __init__(self) -> None:
        self.runs: List[Dict[str, Any]] = []

    def add(self, run_dict: Dict[str, Any]) -> None:
        self.runs.append(run_dict)

    def clear(self) -> None:
        self.runs.clear()

    def emit_json(self, out=None) -> str:
        payload = json.dumps({"runs": self.runs}, indent=2)
        block = f"===MOUSETRAP_METRICS_BEGIN===\n{payload}\n===MOUSETRAP_METRICS_END===\n"
        stream = out if out is not None else sys.stdout
        stream.write(block)
        stream.flush()
        return block


_SESSION = _Session()


class Run:
    def __init__(self, run_id: str, warmup_iters: int = 0, measure_iters: int = 1, work_items: int = 0) -> None:
        self.id = run_id
        self.warmup_iters = int(warmup_iters)
        self.measure_iters = int(measure_iters)
        self.work_items = int(work_items)
        self._finished = False
        self._start_us = _now_us()
        self._meters: List[StageMeter] = []

    def stage(
        self,
        role: str,
        fn: str,
        thread: str = "T1",
        channel_out: str = "",
        memory_domain: str = "host-dram",
    ) -> StageMeter:
        m = StageMeter(role=role, fn=fn, thread=thread, channel_out=channel_out, memory_domain=memory_domain)
        self._meters.append(m)
        return m

    def mark_measure_start(self) -> None:
        self._start_us = _now_us()

    def finish(self, passed: bool = True) -> Dict[str, Any]:
        if self._finished:
            return _SESSION.runs[-1]
        self._finished = True
        total_wall = _now_us() - self._start_us
        wall_per_iter = (total_wall / self.measure_iters) if self.measure_iters > 0 else total_wall
        channels = [m.channel_out for m in self._meters if m.channel_out]
        snap = {
            "id": self.id,
            "pass": bool(passed),
            "warmupIters": self.warmup_iters,
            "measureIters": self.measure_iters,
            "workItems": self.work_items,
            "wallUs": round(wall_per_iter, 3),
            "threadCrossings": len(channels),
            "channels": channels,
            "stages": [m.to_dict(self.measure_iters) for m in self._meters],
        }
        _SESSION.add(snap)
        return snap


def emit_json(out=None) -> str:
    return _SESSION.emit_json(out=out)


def reset_session() -> None:
    _SESSION.clear()


@contextlib.contextmanager
def kineto_capture(trace_path: str, with_stack: bool = True, profile_memory: bool = True):
    """
    Optional PyTorch Kineto trace helper (requires `torch` only when invoked).
    Exports Chrome Trace JSON ready for: `node src/cli.mjs analyze model.py --kineto <trace_path>`.
    """
    import torch  # noqa: PLC0415

    activities = [torch.profiler.ProfilerActivity.CPU]
    if torch.cuda.is_available():
        activities.append(torch.profiler.ProfilerActivity.CUDA)
    with torch.profiler.profile(
        activities=activities,
        with_stack=with_stack,
        profile_memory=profile_memory,
        record_shapes=True,
    ) as prof:
        yield prof
    prof.export_chrome_trace(trace_path)


def cprofile_to_dict(profiler) -> Dict[str, Any]:
    """Convert a stdlib `cProfile.Profile` instance to `mousetrap-cprofile/1` JSON dict."""
    profiler.create_stats()
    entries: List[Dict[str, Any]] = []
    total_self_us = 0.0
    for (filename, lineno, funcname), (cc, nc, tt, ct, _callers) in profiler.stats.items():
        self_us = float(tt) * 1e6
        cum_us = float(ct) * 1e6
        total_self_us += self_us
        fn_str = str(filename or "")
        is_native = (
            fn_str in ("", "~")
            or funcname.startswith("{built-in")
            or funcname.startswith("{method ")
            or funcname.startswith("<built-in")
        )
        entries.append({
            "file": fn_str,
            "line": int(lineno or 0),
            "func": str(funcname or "<unknown>"),
            "calls": int(nc),
            "primCalls": int(cc),
            "selfUs": round(self_us, 3),
            "cumUs": round(cum_us, 3),
            "isNative": is_native,
        })
    entries.sort(key=lambda e: (-e["selfUs"], -e["cumUs"]))
    return {
        "schema": "mousetrap-cprofile/1",
        "totalWallUs": round(total_self_us, 3),
        "entries": entries,
    }


@contextlib.contextmanager
def cprofile_capture(out_path: str):
    """
    Zero-dependency CPU profiler helper using Python's stdlib `cProfile`.
    Exports `mousetrap-cprofile/1` JSON ready for:
      `node src/cli.mjs analyze script.py --cprofile <out_path>`
    """
    import cProfile  # noqa: PLC0415

    pr = cProfile.Profile()
    pr.enable()
    try:
        yield pr
    finally:
        pr.disable()
        payload = cprofile_to_dict(pr)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
