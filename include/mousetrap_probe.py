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

import asyncio
import contextlib
import copy
import hashlib
import json
import math
import sys
import threading
import time
import types
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple


def _now_us() -> float:
    return time.perf_counter_ns() / 1000.0


class _DualScope:
    """Supports both `with stage.work_scope():` and `async with stage.work_scope():` cleanly."""

    def __init__(self, active: bool, on_exit: Callable[[float], None]) -> None:
        self._active = bool(active)
        self._on_exit = on_exit
        self._t0 = 0.0

    def __enter__(self) -> "_DualScope":
        if self._active:
            self._t0 = _now_us()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self._active:
            self._on_exit(_now_us() - self._t0)

    async def __aenter__(self) -> "_DualScope":
        return self.__enter__()

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        self.__exit__(exc_type, exc_val, exc_tb)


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
    _lock: Any = field(default_factory=threading.Lock, repr=False, compare=False)

    def set_domain(self, domain: str) -> "StageMeter":
        self.memory_domain = domain
        return self

    def set_numa(self, exec_node: int, data_node: int = -1) -> "StageMeter":
        self.numa_node = exec_node
        self.data_numa_node = data_node if data_node >= 0 else exec_node
        if exec_node >= 0 and self.data_numa_node >= 0 and exec_node != self.data_numa_node and self.memory_domain == "host-dram":
            self.memory_domain = "numa-remote"
        return self

    def work_scope(self, active: bool = True, logical_bytes: int = 0, bar_bytes: int = 0, flops: int = 0) -> _DualScope:
        def _finish(dt_us: float) -> None:
            with self._lock:
                self.compute_us += dt_us
                self.bytes_total += int(logical_bytes)
                self.bar_bytes_total += int(bar_bytes)
                self.flops_total += int(flops)
                self.work_calls += 1

        return _DualScope(active, _finish)

    def wait_scope(self, active: bool = True) -> _DualScope:
        self.has_wait = True

        def _finish(dt_us: float) -> None:
            with self._lock:
                self.wait_us += dt_us
                self.wait_calls += 1

        return _DualScope(active, _finish)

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
        self._equivalence: Optional[Dict[str, Any]] = None

    def attach_equivalence(self, eq_report: Dict[str, Any]) -> "Run":
        """Attach a `verify_equivalence(...)` report to this Run for `mousetrap diff` SEMANTIC_DRIFT gating."""
        self._equivalence = dict(eq_report)
        return self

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
        eq_pass = True if self._equivalence is None else bool(self._equivalence.get("pass", False))
        snap = {
            "id": self.id,
            "pass": bool(passed) and eq_pass,
            "warmupIters": self.warmup_iters,
            "measureIters": self.measure_iters,
            "workItems": self.work_items,
            "wallUs": round(wall_per_iter, 3),
            "threadCrossings": len(channels),
            "channels": channels,
            "stages": [m.to_dict(self.measure_iters) for m in self._meters],
        }
        if self._equivalence is not None:
            snap["equivalence"] = self._equivalence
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


def cprofile_merge_to_dict(profilers: List[Any], extra_threads: int = 0) -> Dict[str, Any]:
    """Merge one or more stdlib `cProfile.Profile` instances (main + worker threads) to `mousetrap-cprofile/1` JSON."""
    merged: Dict[Tuple[str, int, str], List[float]] = {}
    for profiler in profilers:
        profiler.create_stats()
        for (filename, lineno, funcname), (cc, nc, tt, ct, _callers) in profiler.stats.items():
            key = (str(filename or ""), int(lineno or 0), str(funcname or "<unknown>"))
            rec = merged.get(key)
            if rec is None:
                merged[key] = [float(cc), float(nc), float(tt) * 1e6, float(ct) * 1e6]
            else:
                rec[0] += float(cc)
                rec[1] += float(nc)
                rec[2] += float(tt) * 1e6
                rec[3] += float(ct) * 1e6

    entries: List[Dict[str, Any]] = []
    total_self_us = 0.0
    for (fn_str, lineno, funcname), (cc, nc, self_us, cum_us) in merged.items():
        total_self_us += self_us
        is_native = (
            fn_str in ("", "~")
            or funcname.startswith("{built-in")
            or funcname.startswith("{method ")
            or funcname.startswith("<built-in")
        )
        entries.append({
            "file": fn_str,
            "line": lineno,
            "func": funcname,
            "calls": int(nc),
            "primCalls": int(cc),
            "selfUs": round(self_us, 3),
            "cumUs": round(cum_us, 3),
            "isNative": is_native,
        })
    entries.sort(key=lambda e: (-e["selfUs"], -e["cumUs"]))
    return {
        "schema": "mousetrap-cprofile/1",
        "threadsProfiled": max(1, len(profilers) + max(0, int(extra_threads))),
        "totalWallUs": round(total_self_us, 3),
        "entries": entries,
    }


def cprofile_to_dict(profiler) -> Dict[str, Any]:
    """Convert a single stdlib `cProfile.Profile` instance to `mousetrap-cprofile/1` JSON dict."""
    return cprofile_merge_to_dict([profiler])


_C_CALLABLE_TYPES = (
    types.BuiltinFunctionType,
    types.BuiltinMethodType,
    types.MethodDescriptorType,
)


class _ThreadStackState:
    __slots__ = ("stack", "stats", "active_depth", "in_cb")

    def __init__(self) -> None:
        self.stack: List[List[Any]] = []
        self.stats: Dict[Tuple[str, int, str], List[float]] = {}
        self.active_depth: Dict[Tuple[str, int, str], int] = {}
        self.in_cb: bool = False


class _PerThreadProfileRecorder:
    """
    Thread-safe per-thread call-stack profiler for Python 3.12+ PEP 669 (`sys.monitoring`).
    Unlike stdlib `cProfile` (`_lsprof`), which shares a single `currentProfilerContext`
    pointer across threads under `sys.monitoring` and can corrupt or drop concurrent worker
    frames, each thread maintains an isolated `threading.local()` stack and stats table
    with zero lock contention during execution.
    """

    def __init__(self) -> None:
        self._tls = threading.local()
        self._lock = threading.Lock()
        self._states: List[_ThreadStackState] = []
        self._clock = time.perf_counter_ns

    def _get_state(self) -> _ThreadStackState:
        st = getattr(self._tls, "st", None)
        if st is None:
            st = _ThreadStackState()
            st.in_cb = True
            self._tls.st = st
            try:
                with self._lock:
                    self._states.append(st)
            finally:
                st.in_cb = False
        return st

    def _record_exit(
        self,
        st: _ThreadStackState,
        key: Tuple[str, int, str],
        start_ns: int,
        child_ns: int,
        is_resume: bool,
        now_ns: int,
    ) -> None:
        dt = now_ns - start_ns
        if dt < 0:
            dt = 0
        self_ns = dt - child_ns
        if self_ns < 0:
            self_ns = 0
        if st.stack:
            st.stack[-1][2] += dt

        depth = st.active_depth.get(key, 1) - 1
        if depth <= 0:
            st.active_depth[key] = 0
            is_outer = True
        else:
            st.active_depth[key] = depth
            is_outer = False

        rec = st.stats.get(key)
        if rec is None:
            rec = [0.0, 0.0, 0.0, 0.0]
            st.stats[key] = rec
        if not is_resume:
            rec[1] += 1.0  # total calls
            if is_outer:
                rec[0] += 1.0  # primitive calls
        rec[2] += float(self_ns) * 1e-3  # selfUs
        if is_outer:
            rec[3] += float(dt) * 1e-3  # cumUs

    def _py_enter(self, code: Any, is_resume: bool) -> None:
        st = self._get_state()
        if st.in_cb:
            return
        st.in_cb = True
        try:
            key = (str(code.co_filename or ""), int(code.co_firstlineno or 0), str(code.co_name or "<unknown>"))
            st.active_depth[key] = st.active_depth.get(key, 0) + 1
            st.stack.append([key, self._clock(), 0, False, code, is_resume])
        finally:
            st.in_cb = False

    def _py_exit(self, code: Any) -> None:
        st = self._get_state()
        if st.in_cb:
            return
        st.in_cb = True
        try:
            stack = st.stack
            if not stack:
                return
            now = self._clock()
            idx = -1
            for i in range(len(stack) - 1, -1, -1):
                if (not stack[i][3]) and stack[i][4] is code:
                    idx = i
                    break
            if idx < 0:
                return
            # Unwind any orphaned C frames above this Python frame cleanly
            while len(stack) - 1 > idx:
                orphan = stack.pop()
                self._record_exit(st, orphan[0], orphan[1], orphan[2], orphan[5], now)
            frame = stack.pop()
            self._record_exit(st, frame[0], frame[1], frame[2], frame[5], now)
        finally:
            st.in_cb = False

    def on_py_start(self, code: Any, instruction_offset: int) -> None:
        self._py_enter(code, False)

    def on_py_resume(self, code: Any, instruction_offset: int) -> None:
        self._py_enter(code, True)

    def on_py_return(self, code: Any, instruction_offset: int, retval: Any) -> None:
        self._py_exit(code)

    def on_py_yield(self, code: Any, instruction_offset: int, retval: Any) -> None:
        self._py_exit(code)

    def on_py_unwind(self, code: Any, instruction_offset: int, exception: BaseException) -> None:
        self._py_exit(code)

    def on_call(self, code: Any, instruction_offset: int, callable_obj: Any, arg0: Any) -> None:
        if not isinstance(callable_obj, _C_CALLABLE_TYPES):
            return
        st = self._get_state()
        if st.in_cb:
            return
        st.in_cb = True
        try:
            cname = getattr(callable_obj, "__qualname__", None) or getattr(callable_obj, "__name__", None) or "c_call"
            cmod = getattr(callable_obj, "__module__", None)
            funcname = f"{{built-in method {cmod}.{cname}}}" if cmod else f"{{method '{cname}'}}"
            key = ("~", 0, funcname)
            st.active_depth[key] = st.active_depth.get(key, 0) + 1
            st.stack.append([key, self._clock(), 0, True, callable_obj, False])
        finally:
            st.in_cb = False

    def _c_exit(self, callable_obj: Any) -> None:
        st = self._get_state()
        if st.in_cb:
            return
        st.in_cb = True
        try:
            stack = st.stack
            if not stack:
                return
            top = stack[-1]
            if top[3] and top[4] is callable_obj:
                now = self._clock()
                stack.pop()
                self._record_exit(st, top[0], top[1], top[2], False, now)
        finally:
            st.in_cb = False

    def on_c_return(self, code: Any, instruction_offset: int, callable_obj: Any, arg0: Any) -> None:
        self._c_exit(callable_obj)

    def on_c_raise(self, code: Any, instruction_offset: int, callable_obj: Any, arg0: Any) -> None:
        self._c_exit(callable_obj)

    def to_dict(self) -> Dict[str, Any]:
        merged: Dict[Tuple[str, int, str], List[float]] = {}
        with self._lock:
            states_snap = list(self._states)
        for st in states_snap:
            for key, (cc, nc, self_us, cum_us) in st.stats.items():
                rec = merged.get(key)
                if rec is None:
                    merged[key] = [cc, nc, self_us, cum_us]
                else:
                    rec[0] += cc
                    rec[1] += nc
                    rec[2] += self_us
                    rec[3] += cum_us

        entries: List[Dict[str, Any]] = []
        total_self_us = 0.0
        for (fn_str, lineno, funcname), (cc, nc, self_us, cum_us) in merged.items():
            total_self_us += self_us
            is_native = (
                fn_str in ("", "~")
                or funcname.startswith("{built-in")
                or funcname.startswith("{method ")
                or funcname.startswith("<built-in")
            )
            entries.append({
                "file": fn_str,
                "line": lineno,
                "func": funcname,
                "calls": int(nc),
                "primCalls": int(cc),
                "selfUs": round(self_us, 3),
                "cumUs": round(cum_us, 3),
                "isNative": is_native,
            })
        entries.sort(key=lambda e: (-e["selfUs"], -e["cumUs"]))
        return {
            "schema": "mousetrap-cprofile/1",
            "threadsProfiled": max(1, len(states_snap)),
            "totalWallUs": round(total_self_us, 3),
            "entries": entries,
        }


@contextlib.contextmanager
def cprofile_capture(out_path: str, include_threads: bool = True):
    """
    Zero-dependency CPU profiler helper producing `mousetrap-cprofile/1` JSON.
    When `include_threads=True` (default), captures main + spawned worker threads safely:
      - Python 3.12+ (PEP 669 `sys.monitoring`): uses `_PerThreadProfileRecorder` with
        isolated `threading.local()` call stacks so concurrent worker threads never corrupt
        each other's timings (avoiding CPython `_lsprof`'s shared `currentProfilerContext`
        race and `ValueError('Another profiling tool is already active')`).
      - Python <= 3.11: attaches a per-thread `cProfile.Profile()` safely wrapped in
        `try/except ValueError` so profiler errors can never terminate user worker threads.
    Exports `mousetrap-cprofile/1` JSON ready for:
      `node src/cli.mjs analyze script.py --cprofile <out_path>`
    """
    use_pep669 = include_threads and sys.version_info >= (3, 12) and hasattr(sys, "monitoring")
    if use_pep669:
        mon = sys.monitoring
        ev = mon.events
        tool_id = None
        for cand in (getattr(mon, "PROFILER_ID", 2), 3, 4, 5):
            try:
                mon.use_tool_id(cand, "mousetrap_profile")
                tool_id = cand
                break
            except ValueError:
                continue

        if tool_id is not None:
            recorder = _PerThreadProfileRecorder()
            event_bindings = (
                (ev.PY_START, recorder.on_py_start),
                (ev.PY_RESUME, recorder.on_py_resume),
                (ev.PY_RETURN, recorder.on_py_return),
                (ev.PY_YIELD, recorder.on_py_yield),
                (ev.PY_UNWIND, recorder.on_py_unwind),
                (ev.CALL, recorder.on_call),
                (ev.C_RETURN, recorder.on_c_return),
                (ev.C_RAISE, recorder.on_c_raise),
            )
            mask = 0
            for e_flag, cb in event_bindings:
                mon.register_callback(tool_id, e_flag, cb)
                mask |= e_flag
            mon.set_events(tool_id, mask)
            try:
                yield recorder
            finally:
                mon.set_events(tool_id, 0)
                for e_flag, _ in event_bindings:
                    try:
                        mon.register_callback(tool_id, e_flag, None)
                    except Exception:
                        pass
                try:
                    mon.free_tool_id(tool_id)
                except Exception:
                    pass
                payload = recorder.to_dict()
                with open(out_path, "w", encoding="utf-8") as f:
                    json.dump(payload, f, indent=2)
            return

    import cProfile  # noqa: PLC0415

    pr = cProfile.Profile()
    worker_lock = threading.Lock()
    worker_profilers: List[Any] = []
    worker_threads_seen = 0
    orig_thread_run = threading.Thread.run
    use_pep669_fallback = sys.version_info >= (3, 12)

    if include_threads:
        if use_pep669_fallback:
            def _counted_thread_run(self_thread, *args, **kwargs):
                nonlocal worker_threads_seen
                with worker_lock:
                    worker_threads_seen += 1
                return orig_thread_run(self_thread, *args, **kwargs)

            threading.Thread.run = _counted_thread_run  # type: ignore[assignment]
        else:
            def _profiled_thread_run(self_thread, *args, **kwargs):
                tp = cProfile.Profile()
                enabled = False
                try:
                    tp.enable()
                    enabled = True
                except ValueError:
                    enabled = False
                try:
                    return orig_thread_run(self_thread, *args, **kwargs)
                finally:
                    if enabled:
                        tp.disable()
                        with worker_lock:
                            worker_profilers.append(tp)

            threading.Thread.run = _profiled_thread_run  # type: ignore[assignment]

    pr.enable()
    try:
        yield pr
    finally:
        pr.disable()
        if include_threads:
            threading.Thread.run = orig_thread_run  # type: ignore[assignment]
        with worker_lock:
            all_profs = [pr] + list(worker_profilers)
            extra_t = worker_threads_seen if use_pep669_fallback else 0
        payload = cprofile_merge_to_dict(all_profs, extra_threads=extra_t)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)


# =========================================================================
# Runtime Semantic Equivalence Gate (Duck-Typed, Zero Third-Party Imports)
# =========================================================================

def _object_meta(obj: Any) -> Dict[str, Any]:
    cls = type(obj)
    meta: Dict[str, Any] = {"type": f"{cls.__module__}.{cls.__qualname__}"}
    if hasattr(obj, "shape"):
        try:
            meta["shape"] = tuple(int(d) for d in obj.shape)
        except Exception:
            meta["shape"] = str(obj.shape)
    if hasattr(obj, "dtype"):
        meta["dtype"] = str(obj.dtype)
    if hasattr(obj, "device"):
        meta["device"] = str(obj.device)
    if hasattr(obj, "columns") and hasattr(obj, "to_dict"):
        try:
            meta["columns"] = list(obj.columns)
        except Exception:
            pass
    return meta


def _to_plain(obj: Any) -> Any:
    """Convert array/tensor/DataFrame-like objects to plain Python structures via duck-typing."""
    if obj is None or isinstance(obj, (bool, int, float, str, bytes)):
        return obj
    if isinstance(obj, dict):
        return {k: _to_plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_plain(v) for v in obj]
    # Tensor-like (detach -> cpu -> tolist)
    if hasattr(obj, "detach") and hasattr(obj, "tolist"):
        try:
            t = obj.detach()
            if hasattr(t, "cpu"):
                t = t.cpu()
            return t.tolist()
        except Exception:
            pass
    # DataFrame-like
    if hasattr(obj, "to_dict") and hasattr(obj, "columns"):
        try:
            return {"__df_cols__": list(obj.columns), "__df_rows__": obj.to_dict(orient="list")}
        except Exception:
            pass
    # ndarray / Series / array-like
    if hasattr(obj, "tolist"):
        try:
            return obj.tolist()
        except Exception:
            pass
    return obj


def _safe_clone(obj: Any) -> Any:
    if hasattr(obj, "clone") and callable(obj.clone):
        try:
            return obj.clone()
        except Exception:
            pass
    if hasattr(obj, "copy") and callable(obj.copy):
        try:
            return obj.copy()
        except Exception:
            pass
    try:
        return copy.deepcopy(obj)
    except Exception:
        return obj


def _snapshot_digest(obj: Any) -> str:
    h = hashlib.sha256()

    def feed(x: Any) -> None:
        h.update(repr(_object_meta(x)).encode("utf-8"))
        plain = _to_plain(x)
        if plain is None or isinstance(plain, (bool, int, float, str)):
            h.update(repr(plain).encode("utf-8"))
        elif isinstance(plain, bytes):
            h.update(plain)
        elif isinstance(plain, dict):
            h.update(b"{")
            for k, v in plain.items():
                h.update(repr(k).encode("utf-8"))
                h.update(b":")
                feed(v)
                h.update(b",")
            h.update(b"}")
        elif isinstance(plain, (list, tuple)):
            h.update(b"[")
            for it in plain:
                feed(it)
                h.update(b",")
            h.update(b"]")
        else:
            h.update(repr(plain).encode("utf-8"))

    feed(obj)
    return h.hexdigest()


def _flatten_floats(plain: Any, out: List[float]) -> bool:
    if isinstance(plain, bool):
        return False
    if isinstance(plain, (int, float)):
        out.append(float(plain))
        return True
    if isinstance(plain, (list, tuple)):
        for it in plain:
            if not _flatten_floats(it, out):
                return False
        return True
    return False


def _compare_values(base: Any, cand: Any, rtol: float, atol: float, path: str, stats: Dict[str, float]) -> Optional[Tuple[str, str]]:
    bm = _object_meta(base)
    cm = _object_meta(cand)
    # Check structural contract (type, shape, dtype, device, columns)
    if bm.get("type") != cm.get("type"):
        # Allow int vs int, float vs float; reject mismatched container/array/tensor types
        if not (isinstance(base, (int, float)) and not isinstance(base, bool) and isinstance(cand, (int, float)) and not isinstance(cand, bool)):
            return ("CONTRACT_MISMATCH", f"{path}: type changed {bm['type']} -> {cm['type']}")
    for k in ("shape", "dtype", "device", "columns"):
        if k in bm or k in cm:
            if bm.get(k) != cm.get(k):
                return ("CONTRACT_MISMATCH", f"{path}: {k} mismatch {bm.get(k)} -> {cm.get(k)}")

    bp = _to_plain(base)
    cp = _to_plain(cand)

    def cmp_plain(a: Any, b: Any, p: str) -> Optional[Tuple[str, str]]:
        if isinstance(a, bool) or isinstance(b, bool):
            if type(a) is not type(b) or a != b:
                return ("VALUE_DRIFT", f"{p}: bool mismatch {a!r} != {b!r}")
            return None
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            if isinstance(a, int) and isinstance(b, int):
                if a != b:
                    return ("VALUE_DRIFT", f"{p}: exact int mismatch {a} != {b}")
                return None
            fa, fb = float(a), float(b)
            if math.isnan(fa) or math.isnan(fb):
                if not (math.isnan(fa) and math.isnan(fb)):
                    return ("VALUE_DRIFT", f"{p}: NaN mismatch ({fa} vs {fb})")
                return None
            if math.isinf(fa) or math.isinf(fb):
                if fa != fb:
                    return ("VALUE_DRIFT", f"{p}: Inf mismatch ({fa} vs {fb})")
                return None
            abs_d = abs(fa - fb)
            rel_d = abs_d / max(abs(fa), 1e-12)
            if abs_d > stats["maxAbsDiff"]:
                stats["maxAbsDiff"] = abs_d
            if rel_d > stats["maxRelDiff"]:
                stats["maxRelDiff"] = rel_d
            if abs_d > atol + rtol * abs(fa):
                return ("VALUE_DRIFT", f"{p}: float drift |{fb} - {fa}| = {abs_d:.3e} > atol({atol}) + rtol({rtol})*|base|")
            return None
        if isinstance(a, dict) and isinstance(b, dict):
            ak, bk = list(a.keys()), list(b.keys())
            if ak != bk:
                return ("CONTRACT_MISMATCH", f"{p}: dict keys/order mismatch {ak} vs {bk}")
            for k in ak:
                err = cmp_plain(a[k], b[k], f"{p}[{k!r}]")
                if err:
                    return err
            return None
        if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
            if len(a) != len(b):
                return ("CONTRACT_MISMATCH", f"{p}: length mismatch {len(a)} vs {len(b)}")
            for idx, (ai, bi) in enumerate(zip(a, b)):
                err = cmp_plain(ai, bi, f"{p}[{idx}]")
                if err:
                    return err
            return None
        if a != b:
            return ("VALUE_DRIFT", f"{p}: value mismatch {a!r} != {b!r}")
        return None

    return cmp_plain(bp, cp, path)


def _unpack_case(case: Any) -> Tuple[Tuple[Any, ...], Dict[str, Any]]:
    if isinstance(case, tuple) and len(case) == 2 and isinstance(case[0], tuple) and isinstance(case[1], dict):
        return case[0], case[1]
    if isinstance(case, tuple):
        return case, {}
    return (case,), {}


def _canonicalize_unordered(obj: Any, unordered: bool, sort_key: Optional[Callable[[Any], Any]]) -> Any:
    if not unordered:
        return obj
    if isinstance(obj, list):
        if sort_key is not None:
            return sorted(obj, key=sort_key)
        return sorted(obj, key=lambda item: json.dumps(_to_plain(item), sort_keys=True, default=repr))
    return obj


def _evaluate_candidate_output(
    idx: int,
    rep_idx: int,
    base_out: Any,
    cand_out: Any,
    pre_digest: Optional[str],
    cand_args: Tuple[Any, ...],
    cand_kwargs: Dict[str, Any],
    *,
    rtol: float,
    atol: float,
    check_input_immutability: bool,
    downstream_fn: Optional[Callable[[Any], Any]],
    topk: Optional[int],
    unordered: bool,
    sort_key: Optional[Callable[[Any], Any]],
    stats: Dict[str, float],
    violations: List[Dict[str, Any]],
) -> Tuple[bool, int]:
    case_ok = True
    mut_inc = 0
    is_repeat = rep_idx > 0

    if check_input_immutability:
        post_digest = _snapshot_digest((cand_args, cand_kwargs))
        if post_digest != pre_digest:
            case_ok = False
            mut_inc = 1
            violations.append({
                "caseIndex": idx,
                "code": "INPUT_MUTATION_VIOLATION",
                "detail": "Candidate mutated caller input buffer(s) in-place; unsafe unless caller explicitly transfers ownership.",
            })

    b_cmp = _canonicalize_unordered(base_out, unordered, sort_key)
    c_cmp = _canonicalize_unordered(cand_out, unordered, sort_key)
    err = _compare_values(b_cmp, c_cmp, rtol, atol, "output", stats)
    if err:
        case_ok = False
        code = "CONCURRENCY_FLAKE" if is_repeat else err[0]
        detail = f"[repeat#{rep_idx}] {err[1]}" if is_repeat else err[1]
        violations.append({"caseIndex": idx, "code": code, "detail": detail})

    if topk and topk > 0:
        bf: List[float] = []
        cf: List[float] = []
        if _flatten_floats(_to_plain(b_cmp), bf) and _flatten_floats(_to_plain(c_cmp), cf) and len(bf) == len(cf) and len(bf) >= topk:
            b_top = sorted(range(len(bf)), key=lambda i: bf[i], reverse=True)[:topk]
            c_top = sorted(range(len(cf)), key=lambda i: cf[i], reverse=True)[:topk]
            if b_top != c_top:
                case_ok = False
                violations.append({
                    "caseIndex": idx,
                    "code": "CONCURRENCY_FLAKE" if is_repeat else "VALUE_DRIFT",
                    "detail": f"top-{topk} index order changed: {b_top} -> {c_top}",
                })

    if downstream_fn is not None:
        try:
            ds_base = downstream_fn(_safe_clone(b_cmp))
            ds_cand = downstream_fn(_safe_clone(c_cmp))
            ds_err = _compare_values(ds_base, ds_cand, rtol, atol, "downstream", stats)
            if ds_err:
                case_ok = False
                violations.append({"caseIndex": idx, "code": "DOWNSTREAM_DRIFT", "detail": ds_err[1]})
        except Exception as exc:
            case_ok = False
            violations.append({"caseIndex": idx, "code": "DOWNSTREAM_DRIFT", "detail": repr(exc)})

    return case_ok, mut_inc


def verify_equivalence(
    baseline_fn: Callable[..., Any],
    candidate_fn: Callable[..., Any],
    test_cases: Iterable[Any],
    *,
    rtol: float = 1e-5,
    atol: float = 1e-6,
    check_input_immutability: bool = True,
    downstream_fn: Optional[Callable[[Any], Any]] = None,
    topk: Optional[int] = None,
    unordered: bool = False,
    sort_key: Optional[Callable[[Any], Any]] = None,
    repeat_runs: int = 1,
) -> Dict[str, Any]:
    """
    Runtime Semantic Equivalence Gate for Fast-Route / In-place / Multi-thread / CPU-GPU optimizations.
    Verifies 4 data-delivery contracts (+ unordered completion & repeat-run race detection):
      1. Input immutability (INPUT_MUTATION_VIOLATION)
      2. Output structural/meta contract (CONTRACT_MISMATCH)
      3. Bit-exact / rtol+atol numerical equivalence + optional top-k rank agreement (VALUE_DRIFT)
      4. Optional downstream consumer contract (DOWNSTREAM_DRIFT) + multi-run flake detection (CONCURRENCY_FLAKE)
    """
    cases = list(test_cases)
    repeats = max(1, int(repeat_runs))
    violations: List[Dict[str, Any]] = []
    stats = {"maxAbsDiff": 0.0, "maxRelDiff": 0.0}
    cases_passed = 0
    input_mut_count = 0

    for idx, case in enumerate(cases):
        raw_args, raw_kwargs = _unpack_case(case)
        base_args = tuple(_safe_clone(a) for a in raw_args)
        base_kwargs = {k: _safe_clone(v) for k, v in raw_kwargs.items()}

        try:
            base_out = baseline_fn(*base_args, **base_kwargs)
        except Exception as exc:
            violations.append({"caseIndex": idx, "code": "BASELINE_ERROR", "detail": repr(exc)})
            continue

        all_repeats_ok = True
        for rep_idx in range(repeats):
            cand_args = tuple(_safe_clone(a) for a in raw_args)
            cand_kwargs = {k: _safe_clone(v) for k, v in raw_kwargs.items()}
            pre_digest = _snapshot_digest((cand_args, cand_kwargs)) if check_input_immutability else None
            try:
                cand_out = candidate_fn(*cand_args, **cand_kwargs)
            except Exception as exc:
                all_repeats_ok = False
                violations.append({"caseIndex": idx, "code": "CANDIDATE_ERROR", "detail": repr(exc)})
                break

            ok, mut_inc = _evaluate_candidate_output(
                idx, rep_idx, base_out, cand_out, pre_digest, cand_args, cand_kwargs,
                rtol=rtol, atol=atol, check_input_immutability=check_input_immutability,
                downstream_fn=downstream_fn, topk=topk, unordered=unordered, sort_key=sort_key,
                stats=stats, violations=violations,
            )
            input_mut_count += mut_inc
            if not ok:
                all_repeats_ok = False
                break

        if all_repeats_ok:
            cases_passed += 1

    return {
        "pass": len(cases) > 0 and len(violations) == 0,
        "casesTested": len(cases),
        "casesPassed": cases_passed,
        "repeatRuns": repeats,
        "unordered": bool(unordered),
        "rtol": rtol,
        "atol": atol,
        "inputImmutabilityChecked": bool(check_input_immutability),
        "inputMutationViolations": input_mut_count,
        "maxAbsDiff": float(f"{stats['maxAbsDiff']:.3e}"),
        "maxRelDiff": float(f"{stats['maxRelDiff']:.3e}"),
        "violations": violations,
    }


async def verify_equivalence_coro(
    baseline_coro_fn: Callable[..., Any],
    candidate_coro_fn: Callable[..., Any],
    test_cases: Iterable[Any],
    *,
    rtol: float = 1e-5,
    atol: float = 1e-6,
    check_input_immutability: bool = True,
    downstream_fn: Optional[Callable[[Any], Any]] = None,
    topk: Optional[int] = None,
    unordered: bool = False,
    sort_key: Optional[Callable[[Any], Any]] = None,
    repeat_runs: int = 1,
) -> Dict[str, Any]:
    """Async coroutine counterpart of `verify_equivalence()` for `async def` pipelines."""
    cases = list(test_cases)
    repeats = max(1, int(repeat_runs))
    violations: List[Dict[str, Any]] = []
    stats = {"maxAbsDiff": 0.0, "maxRelDiff": 0.0}
    cases_passed = 0
    input_mut_count = 0

    for idx, case in enumerate(cases):
        raw_args, raw_kwargs = _unpack_case(case)
        base_args = tuple(_safe_clone(a) for a in raw_args)
        base_kwargs = {k: _safe_clone(v) for k, v in raw_kwargs.items()}

        try:
            base_out = await baseline_coro_fn(*base_args, **base_kwargs)
        except Exception as exc:
            violations.append({"caseIndex": idx, "code": "BASELINE_ERROR", "detail": repr(exc)})
            continue

        all_repeats_ok = True
        for rep_idx in range(repeats):
            cand_args = tuple(_safe_clone(a) for a in raw_args)
            cand_kwargs = {k: _safe_clone(v) for k, v in raw_kwargs.items()}
            pre_digest = _snapshot_digest((cand_args, cand_kwargs)) if check_input_immutability else None
            try:
                cand_out = await candidate_coro_fn(*cand_args, **cand_kwargs)
            except Exception as exc:
                all_repeats_ok = False
                violations.append({"caseIndex": idx, "code": "CANDIDATE_ERROR", "detail": repr(exc)})
                break

            ok, mut_inc = _evaluate_candidate_output(
                idx, rep_idx, base_out, cand_out, pre_digest, cand_args, cand_kwargs,
                rtol=rtol, atol=atol, check_input_immutability=check_input_immutability,
                downstream_fn=downstream_fn, topk=topk, unordered=unordered, sort_key=sort_key,
                stats=stats, violations=violations,
            )
            input_mut_count += mut_inc
            if not ok:
                all_repeats_ok = False
                break

        if all_repeats_ok:
            cases_passed += 1

    return {
        "pass": len(cases) > 0 and len(violations) == 0,
        "casesTested": len(cases),
        "casesPassed": cases_passed,
        "repeatRuns": repeats,
        "unordered": bool(unordered),
        "rtol": rtol,
        "atol": atol,
        "inputImmutabilityChecked": bool(check_input_immutability),
        "inputMutationViolations": input_mut_count,
        "maxAbsDiff": float(f"{stats['maxAbsDiff']:.3e}"),
        "maxRelDiff": float(f"{stats['maxRelDiff']:.3e}"),
        "violations": violations,
    }


def verify_equivalence_async(
    baseline_coro_fn: Callable[..., Any],
    candidate_coro_fn: Callable[..., Any],
    test_cases: Iterable[Any],
    **kwargs: Any,
) -> Dict[str, Any]:
    """Synchronous `asyncio.run(...)` entrypoint for `verify_equivalence_coro(...)`."""
    return asyncio.run(verify_equivalence_coro(baseline_coro_fn, candidate_coro_fn, test_cases, **kwargs))
