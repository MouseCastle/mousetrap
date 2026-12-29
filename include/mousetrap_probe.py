"""
mousetrap_probe.py — Zero-Dependency, Cross-Platform (Windows/Linux/macOS) Python Stage Probe
Emits the exact `===MOUSETRAP_METRICS_BEGIN===` JSON schema consumed by `mousetrap` and `mousetrap diff`,
plus an optional Kineto trace helper (`kineto_capture`) and zero-probe CPU/layout/alias profiler.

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
import collections
import contextlib
import copy
import ctypes
import hashlib
import inspect
import json
import math
import os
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


def _safe_getattr(obj: Any, attr: str, default: Any = None) -> Any:
    try:
        return getattr(obj, attr, default)
    except Exception:
        return default


def _kineto_profile_signature_score(cand: Any) -> int:
    """Return 2 if cand.profile explicitly accepts `activities`, 1 for **kwargs fallback, 0 if incompatible."""
    if cand is None:
        return 0
    try:
        if not hasattr(cand, "ProfilerActivity"):
            return 0
        prof_fn = getattr(cand, "profile", None)
        if not callable(prof_fn):
            return 0
        sig = inspect.signature(prof_fn)
    except Exception:
        return 0
    if "activities" in sig.parameters:
        return 2
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return 1
    return 0


@contextlib.contextmanager
def kineto_capture(
    trace_path: str,
    with_stack: bool = True,
    profile_memory: bool = True,
    profiler_mod: Any = None,
):
    """
    Optional Kineto Chrome-trace helper (zero hardcoded framework imports).
    Uses `profiler_mod` if passed (either a framework root exposing `.profiler` or the
    `.profiler` module itself), or discovers an already-loaded module exposing a compatible
    `.profiler.profile(activities=...)` and `.profiler.ProfilerActivity` in `sys.modules`.
    Exports Chrome Trace JSON ready for: `node src/cli.mjs analyze model.py --kineto <trace_path>`.
    """
    prof_api = None
    cuda_mod = None
    if profiler_mod is not None:
        if _kineto_profile_signature_score(profiler_mod) > 0:
            prof_api = profiler_mod
            cuda_mod = _safe_getattr(profiler_mod, "cuda", None)
        else:
            nested = _safe_getattr(profiler_mod, "profiler", None)
            if _kineto_profile_signature_score(nested) > 0:
                prof_api = nested
                cuda_mod = _safe_getattr(profiler_mod, "cuda", None)
    else:
        best_rank = None
        for mod_name, mod in list(sys.modules.items()):
            if mod is None:
                continue
            cand = _safe_getattr(mod, "profiler", None)
            sig_score = _kineto_profile_signature_score(cand)
            if sig_score <= 0:
                continue
            name_str = str(mod_name or "")
            rank = (1 if "." not in name_str else 0, sig_score, -name_str.count("."))
            if best_rank is None or rank > best_rank:
                best_rank = rank
                prof_api = cand
                cuda_mod = _safe_getattr(mod, "cuda", None)
    if prof_api is None:
        raise RuntimeError(
            "kineto_capture requires an active profiler module exposing `.profiler.profile(activities=...)` "
            "(import your ML framework first or pass `profiler_mod=...`)."
        )

    if cuda_mod is None:
        prof_mod_name = str(_safe_getattr(prof_api, "__name__", "") or "")
        root_name = prof_mod_name.split(".", 1)[0] if prof_mod_name else ""
        if root_name:
            root_mod = sys.modules.get(root_name)
            if root_mod is not None:
                cuda_mod = _safe_getattr(root_mod, "cuda", None)

    activities = [prof_api.ProfilerActivity.CPU]
    cuda_is_avail = _safe_getattr(cuda_mod, "is_available", None) if cuda_mod is not None else None
    if callable(cuda_is_avail) and cuda_is_avail():
        if hasattr(prof_api.ProfilerActivity, "CUDA"):
            activities.append(prof_api.ProfilerActivity.CUDA)
    with prof_api.profile(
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


class _PyBufferHead(ctypes.Structure):
    """ABI-safe head of CPython `Py_buffer` (`void *buf` is always field 0)."""
    _fields_ = [
        ("buf", ctypes.c_void_p),
        ("_pad", ctypes.c_char * 128),
    ]


class _TensorLayoutSniffer:
    """
    Zero-touch runtime tensor/ndarray layout, pointer-alias & slot-clobber sniffer
    (strictly zero third-party imports or names; uses only Buffer Protocol, `__array_interface__`,
    `memoryview`, and duck-typed `.data_ptr()` / `.stride()`).
    Inspects layout metadata on calls #1-#2 and return-to-arg pointer aliasing / container
    slot collisions on calls #1-#6 per user code object (max 64 unique user functions),
    then fast-skips so hot-loop runtime overhead stays ~0%.
    Never copies, syncs, or calls `.item()` / `.cpu()` on GPU tensors.
    """

    def __init__(self, target_files: Optional[Iterable[str]] = None, max_funcs: int = 64) -> None:
        self._max_funcs = max_funcs
        self._max_calls_per_code = 6
        self._seen_counts: Dict[Any, int] = {}
        self._allowed_cache: Dict[Any, bool] = {}
        self._lock = threading.Lock()
        self._tls = threading.local()
        self._records: Dict[Tuple[str, int, str, str], Dict[str, Any]] = {}
        self._return_aliases: Dict[Tuple[str, int, str, int], Dict[str, Any]] = {}
        self._slot_clobbers: Dict[Tuple[str, int, str, str], Dict[str, Any]] = {}
        self._ptr_moves: Dict[Tuple[str, int, str, Any], Dict[str, Any]] = {}
        self._attr_rebind_warnings: Dict[Tuple[str, int, str, str], Dict[str, Any]] = {}
        self._attr_stability: Dict[Tuple[int, str], Dict[str, int]] = {}
        self._callsite_ret_ptrs: Dict[Tuple[str, int, str], Dict[int, int]] = {}
        self._ptr_to_alias_callees: Dict[int, set] = {}
        self._probe_file = os.path.normcase(os.path.abspath(__file__))
        self._target_files = set()
        self._target_dirs = set()
        if target_files:
            for tf in target_files:
                if not tf:
                    continue
                norm = os.path.normcase(os.path.abspath(str(tf)))
                self._target_files.add(norm)
                self._target_dirs.add(os.path.dirname(norm))

    def _pending_map(self) -> Dict[int, Dict[str, Any]]:
        pm = getattr(self._tls, "pending", None)
        if pm is None:
            pm = {}
            self._tls.pending = pm
        return pm

    def has_pending(self) -> bool:
        pm = getattr(self._tls, "pending", None)
        return bool(pm)

    def _is_user_code(self, code: Any) -> bool:
        cached = self._allowed_cache.get(code)
        if cached is not None:
            return cached
        fn = getattr(code, "co_filename", "") or ""
        if not fn or fn.startswith("<"):
            self._allowed_cache[code] = False
            return False
        norm = os.path.normcase(os.path.abspath(fn))
        if norm == self._probe_file:
            self._allowed_cache[code] = False
            return False
        low = norm.replace("\\", "/").lower()
        if "/site-packages/" in low or "/dist-packages/" in low or "/lib/python" in low or "/anaconda" in low and "/lib/" in low:
            # Allow explicit target files even if placed inside a weird dir
            if norm not in self._target_files:
                self._allowed_cache[code] = False
                return False
        if self._target_files:
            allowed = (norm in self._target_files) or (os.path.dirname(norm) in self._target_dirs)
        else:
            allowed = True
        self._allowed_cache[code] = allowed
        return allowed

    def should_inspect(self, code: Any) -> bool:
        cnt = self._seen_counts.get(code, 0)
        if cnt >= self._max_calls_per_code:
            return False
        if cnt == 0 and len(self._seen_counts) >= self._max_funcs:
            return False
        return self._is_user_code(code)

    @staticmethod
    def _extract_data_ptr(v: Any) -> int:
        """Extract raw physical buffer/data address with zero copy and zero third-party imports."""
        if v is None or isinstance(v, (int, float, bool, str, bytes, list, dict, tuple, set, types.FunctionType, types.MethodType, types.ModuleType)):
            return 0
        # 1. Duck-typed tensor `.data_ptr()` (never syncs or copies)
        try:
            dp = getattr(v, "data_ptr", None)
            if callable(dp):
                ptr = int(dp())
                return ptr if ptr > 0 else 0
        except Exception:
            pass
        # 2. Array interface `__array_interface__['data'][0]`
        try:
            iface = getattr(v, "__array_interface__", None)
            if isinstance(iface, dict):
                data_field = iface.get("data")
                if isinstance(data_field, tuple) and data_field:
                    ptr = int(data_field[0])
                    return ptr if ptr > 0 else 0
        except Exception:
            pass
        # 3. Python PEP 3118 Buffer Protocol (`bytearray`, `memoryview`, `array.array`, `mmap`, etc.)
        mv = None
        try:
            mv = v if isinstance(v, memoryview) else memoryview(v)
        except Exception:
            return 0
        try:
            if mv.nbytes <= 0:
                return 0
            if not mv.readonly:
                return int(ctypes.addressof(ctypes.c_char.from_buffer(mv)))
            # Read-only buffer: read `Py_buffer.buf` directly without copying
            pbuf = _PyBufferHead()
            rc = ctypes.pythonapi.PyObject_GetBuffer(ctypes.py_object(mv), ctypes.byref(pbuf), 0)
            if rc == 0:
                try:
                    return int(pbuf.buf or 0)
                finally:
                    ctypes.pythonapi.PyBuffer_Release(ctypes.byref(pbuf))
        except Exception:
            return 0
        finally:
            if mv is not None and mv is not v:
                try:
                    mv.release()
                except Exception:
                    pass
        return 0

    @staticmethod
    def _c_contiguous_strides(shape: List[int]) -> List[int]:
        if not shape:
            return []
        out = [1] * len(shape)
        acc = 1
        for i in range(len(shape) - 1, -1, -1):
            out[i] = acc
            dim = shape[i]
            acc *= (dim if dim > 0 else 1)
        return out

    @staticmethod
    def _check_c_contiguous(shape: List[int], elem_strides: List[int]) -> bool:
        if len(shape) != len(elem_strides):
            return True
        if len(shape) == 0:
            return True
        if any(d == 0 for d in shape):
            return True
        expected = 1
        for i in range(len(shape) - 1, -1, -1):
            dim = shape[i]
            if dim > 1:
                if elem_strides[i] != expected:
                    return False
                expected *= dim
        return True

    @staticmethod
    def _inner_stride(shape: List[int], elem_strides: List[int]) -> int:
        if not elem_strides or len(shape) != len(elem_strides):
            return 1
        for i in range(len(shape) - 1, -1, -1):
            if shape[i] > 1:
                return int(elem_strides[i])
        return int(elem_strides[-1])

    @classmethod
    def _extract_layout(cls, v: Any) -> Optional[Dict[str, Any]]:
        if v is None or isinstance(v, (int, float, bool, str, bytes, list, dict, tuple, set)):
            return None
        try:
            has_stride_fn = callable(getattr(v, "stride", None)) and hasattr(v, "shape")
        except Exception:
            has_stride_fn = False

        iface = None
        has_iface = False
        if not has_stride_fn:
            try:
                iface = getattr(v, "__array_interface__", None)
                has_iface = isinstance(iface, dict) and "shape" in iface
            except Exception:
                iface = None
                has_iface = False

        has_strides_attr = False
        if not has_stride_fn and not has_iface:
            try:
                has_strides_attr = hasattr(v, "strides") and hasattr(v, "shape")
            except Exception:
                has_strides_attr = False

        if not (has_stride_fn or has_iface or has_strides_attr):
            return None

        try:
            raw_shape = iface["shape"] if has_iface else v.shape
            shape = [int(d) for d in raw_shape]
        except Exception:
            return None
        if len(shape) == 0:
            return None

        itemsize = 0
        try:
            if callable(getattr(v, "element_size", None)):
                itemsize = int(v.element_size())
            elif hasattr(v, "itemsize"):
                itemsize = int(v.itemsize)
            elif has_iface and isinstance(iface.get("typestr"), str):
                ts = iface["typestr"]
                digits = "".join(ch for ch in ts[2:] if ch.isdigit())
                if digits:
                    itemsize = int(digits)
        except Exception:
            itemsize = 0

        elem_strides: Optional[List[int]] = None
        try:
            if has_stride_fn:
                elem_strides = [int(s) for s in v.stride()]
            elif has_iface:
                raw_st = iface.get("strides")
                if raw_st is None:
                    elem_strides = cls._c_contiguous_strides(shape)
                else:
                    div = itemsize if itemsize > 0 else 1
                    elem_strides = [int(s) // div for s in raw_st]
            elif has_strides_attr:
                raw_st = [int(s) for s in v.strides]
                is_buf_proto = isinstance(v, memoryview)
                if not is_buf_proto:
                    try:
                        _mv = memoryview(v)
                        _mv.release()
                        is_buf_proto = True
                    except Exception:
                        is_buf_proto = False
                if is_buf_proto:
                    div = itemsize if itemsize > 0 else 1
                    elem_strides = [s // div for s in raw_st]
                else:
                    # Pure-Python or custom tensor object: if itemsize > 1 and min nonzero stride >= itemsize
                    # and all divisible AND no `is_contiguous` method, treat as byte strides; else element strides.
                    nz = [abs(s) for s in raw_st if s != 0]
                    if (
                        itemsize > 1
                        and nz
                        and min(nz) >= itemsize
                        and all(s % itemsize == 0 for s in raw_st)
                        and not callable(getattr(v, "is_contiguous", None))
                        and not hasattr(v, "is_contiguous")
                    ):
                        elem_strides = [s // itemsize for s in raw_st]
                    else:
                        elem_strides = raw_st
        except Exception:
            return None

        if elem_strides is None or len(elem_strides) != len(shape):
            return None

        is_contig = True
        try:
            ic = getattr(v, "is_contiguous", None)
            if callable(ic):
                is_contig = bool(ic())
            elif isinstance(ic, bool):
                is_contig = ic
            else:
                is_contig = cls._check_c_contiguous(shape, elem_strides)
        except Exception:
            is_contig = cls._check_c_contiguous(shape, elem_strides)

        ptr_mod_128: Optional[int] = None
        try:
            dp = getattr(v, "data_ptr", None)
            if callable(dp):
                ptr_mod_128 = int(dp()) % 128
            elif has_iface and isinstance(iface.get("data"), tuple) and iface["data"]:
                ptr_mod_128 = int(iface["data"][0]) % 128
        except Exception:
            ptr_mod_128 = None

        device = "cpu"
        try:
            dev = getattr(v, "device", None)
            if dev is not None:
                device = str(dev)
        except Exception:
            device = "cpu"

        dtype_str = ""
        try:
            dt = getattr(v, "dtype", None)
            if dt is not None:
                dtype_str = str(dt)
            elif has_iface and iface.get("typestr"):
                dtype_str = str(iface["typestr"])
        except Exception:
            dtype_str = ""

        inner_stride = cls._inner_stride(shape, elem_strides)
        return {
            "shape": shape,
            "strides": elem_strides,
            "innerStride": inner_stride,
            "itemsize": itemsize,
            "is_contiguous": is_contig,
            "ptr_mod_128": ptr_mod_128,
            "device": device,
            "dtype": dtype_str,
        }

    def sniff_frame(self, code: Any, frame: Any) -> bool:
        """Inspect frame entry (layout on calls #1-#2, arg pointers on calls #1-#6). Returns True if return hook needed."""
        if not self.should_inspect(code):
            return False
        cnt = self._seen_counts.get(code, 0) + 1
        self._seen_counts[code] = cnt
        try:
            f_locals = frame.f_locals
        except Exception:
            return False
        if f_locals is None:
            return False

        fn_str = str(getattr(code, "co_filename", "") or "")
        lineno = int(getattr(code, "co_firstlineno", 0) or 0)
        funcname = str(getattr(code, "co_name", "<unknown>") or "<unknown>")

        # 1. Tensor/ndarray layout sniffing (calls #1-#2 only)
        if cnt <= 2 and f_locals:
            found_items = []
            for arg_name, val in list(f_locals.items())[:16]:
                if arg_name.startswith("__"):
                    continue
                try:
                    meta = self._extract_layout(val)
                except Exception:
                    continue
                if meta is not None:
                    found_items.append((arg_name, meta))

            if found_items:
                with self._lock:
                    for arg_name, meta in found_items:
                        rec_key = (fn_str, lineno, funcname, arg_name)
                        prev = self._records.get(rec_key)
                        if prev is None:
                            self._records[rec_key] = {
                                "file": fn_str,
                                "line": lineno,
                                "func": funcname,
                                "argName": arg_name,
                                **meta,
                                "dynamic_shape": False,
                                "samples": 1,
                            }
                        else:
                            if prev["shape"] != meta["shape"] or prev["strides"] != meta["strides"]:
                                prev["dynamic_shape"] = True
                            if not meta["is_contiguous"] and prev["is_contiguous"]:
                                prev["is_contiguous"] = False
                                prev["strides"] = meta["strides"]
                                prev["innerStride"] = meta["innerStride"]
                            prev["samples"] = int(prev.get("samples", 1)) + 1

        # 2. Capture entry argument buffer pointers AND object-attribute buffer pointers (calls #1-#6)
        arg_ptrs: List[Tuple[int, str, int, int, Any]] = []
        owner_attr_snaps: List[Tuple[int, str, int, Any, Dict[str, Tuple[int, int, int]]]] = []
        seen_owner_ids = set()

        def _snapshot_owner_attrs(arg_pos: int, arg_label: str, obj: Any) -> None:
            if obj is None or isinstance(
                obj,
                (int, float, bool, str, bytes, bytearray, memoryview, list, dict, tuple, set,
                 types.FunctionType, types.MethodType, types.ModuleType, type),
            ):
                return
            oid = id(obj)
            if oid in seen_owner_ids:
                return
            try:
                odict = getattr(obj, "__dict__", None)
            except Exception:
                return
            if not isinstance(odict, dict) or not odict:
                return
            seen_owner_ids.add(oid)
            snap: Dict[str, Tuple[int, int, int]] = {}
            for ak, av in list(odict.items())[:24]:
                if not isinstance(ak, str) or ak.startswith("__"):
                    continue
                try:
                    aptr = self._extract_data_ptr(av)
                except Exception:
                    aptr = 0
                if aptr > 0:
                    with self._lock:
                        st = self._attr_stability.get((oid, ak))
                        pre_hits = st["stableHits"] if (st is not None and st["lastPtr"] == aptr) else 0
                    snap[ak] = (id(av), aptr, pre_hits)
            if snap:
                owner_attr_snaps.append((arg_pos, arg_label, oid, obj, snap))

        try:
            n_params = int(getattr(code, "co_argcount", 0)) + int(getattr(code, "co_kwonlyargcount", 0))
            varnames = getattr(code, "co_varnames", ()) or ()
            param_names = list(varnames[:n_params])
            offset = 1 if (param_names and param_names[0] in ("self", "cls")) else 0
            if offset == 1 and param_names[0] in f_locals:
                _snapshot_owner_attrs(-1, param_names[0], f_locals[param_names[0]])
            for raw_idx, pname in enumerate(param_names[offset:]):
                if pname in f_locals:
                    arg_val = f_locals[pname]
                    try:
                        ptr = self._extract_data_ptr(arg_val)
                    except Exception:
                        ptr = 0
                    if ptr > 0:
                        arg_ptrs.append((raw_idx, pname, id(arg_val), ptr, arg_val))
                    else:
                        _snapshot_owner_attrs(raw_idx, pname, arg_val)
            # Also inspect *args / **kwargs if present
            flags = int(getattr(code, "co_flags", 0))
            extra_idx = n_params
            if flags & 0x04 and extra_idx < len(varnames):
                va_name = varnames[extra_idx]
                extra_idx += 1
                va_val = f_locals.get(va_name)
                if isinstance(va_val, tuple):
                    base_pos = max(0, n_params - offset)
                    for i, elem in enumerate(va_val[:8]):
                        try:
                            ptr = self._extract_data_ptr(elem)
                        except Exception:
                            ptr = 0
                        if ptr > 0:
                            arg_ptrs.append((base_pos + i, f"*{va_name}[{i}]", id(elem), ptr, elem))
                        else:
                            _snapshot_owner_attrs(base_pos + i, f"*{va_name}[{i}]", elem)
            if flags & 0x08 and extra_idx < len(varnames):
                kw_name = varnames[extra_idx]
                kw_val = f_locals.get(kw_name)
                if isinstance(kw_val, dict):
                    base_pos = max(0, n_params - offset)
                    for i, (k, elem) in enumerate(list(kw_val.items())[:8]):
                        try:
                            ptr = self._extract_data_ptr(elem)
                        except Exception:
                            ptr = 0
                        if ptr > 0:
                            arg_ptrs.append((base_pos + i, str(k), id(elem), ptr, elem))
                        else:
                            _snapshot_owner_attrs(base_pos + i, str(k), elem)
        except Exception:
            arg_ptrs = []
            owner_attr_snaps = []

        pm = self._pending_map()
        if len(pm) < 128:
            pm[id(frame)] = {
                "file": fn_str,
                "line": lineno,
                "func": funcname,
                "arg_ptrs": arg_ptrs,
                "owner_attr_snaps": owner_attr_snaps,
            }
        return True

    def _check_container_collisions(
        self,
        fn_str: str,
        lineno: int,
        funcname: str,
        container_name: str,
        seq: Any,
    ) -> None:
        try:
            n = len(seq)
        except Exception:
            return
        if n < 2:
            return
        seen_ptr_idx: Dict[int, int] = {}
        limit = min(n, 32)
        for idx in range(limit):
            try:
                elem = seq[idx]
            except Exception:
                break
            try:
                ptr = self._extract_data_ptr(elem)
            except Exception:
                ptr = 0
            if ptr <= 0:
                continue
            prev_idx = seen_ptr_idx.get(ptr)
            if prev_idx is not None:
                with self._lock:
                    callees = sorted(self._ptr_to_alias_callees.get(ptr, set()))
                    ckey = (fn_str, lineno, funcname, container_name)
                    if ckey not in self._slot_clobbers:
                        self._slot_clobbers[ckey] = {
                            "file": fn_str,
                            "line": lineno,
                            "func": funcname,
                            "container": container_name,
                            "dataPtr": hex(ptr),
                            "collidingIndices": [prev_idx, idx],
                            "sampledLen": n,
                            "repeatedReturnCallees": callees,
                        }
                    elif callees:
                        existing = set(self._slot_clobbers[ckey].get("repeatedReturnCallees") or [])
                        existing.update(callees)
                        self._slot_clobbers[ckey]["repeatedReturnCallees"] = sorted(existing)
                return
            seen_ptr_idx[ptr] = idx

    def sniff_return(self, code: Any, frame: Any, retval: Any) -> None:
        pm = self._pending_map()
        entry = pm.pop(id(frame), None)
        if entry is None:
            return
        fn_str = entry["file"]
        lineno = entry["line"]
        funcname = entry["func"]

        # 1. Pointer-Stability Violation check (`exit_data_ptr != entry_data_ptr` on same object id)
        for pos_idx, param_name, _obj_id, entry_ptr, arg_obj in entry["arg_ptrs"]:
            try:
                exit_ptr = self._extract_data_ptr(arg_obj)
            except Exception:
                exit_ptr = 0
            if exit_ptr > 0 and exit_ptr != entry_ptr:
                with self._lock:
                    mkey = (fn_str, lineno, funcname, pos_idx)
                    if mkey not in self._ptr_moves:
                        self._ptr_moves[mkey] = {
                            "file": fn_str,
                            "line": lineno,
                            "callee": funcname,
                            "kind": "arg_inplace_realloc",
                            "argPosition": pos_idx,
                            "argName": param_name,
                            "entryPtr": hex(entry_ptr),
                            "exitPtr": hex(exit_ptr),
                        }

        # 1B. Object-Attribute Pointer Rebind check (`self.<attr>` / `obj.<attr>`)
        for arg_pos, arg_label, oid, owner_obj, entry_snap in entry.get("owner_attr_snaps") or ():
            try:
                exit_dict = getattr(owner_obj, "__dict__", None)
            except Exception:
                exit_dict = None
            if not isinstance(exit_dict, dict):
                continue
            pinned_siblings: List[str] = []
            changed_attrs: List[Tuple[str, int, int, int]] = []
            for ak, (_entry_vid, entry_ptr, pre_hits) in entry_snap.items():
                if ak not in exit_dict:
                    continue
                try:
                    exit_ptr = self._extract_data_ptr(exit_dict[ak])
                except Exception:
                    exit_ptr = 0
                if exit_ptr <= 0:
                    continue
                if exit_ptr == entry_ptr:
                    pinned_siblings.append(ak)
                    with self._lock:
                        prev_st = self._attr_stability.get((oid, ak))
                        if prev_st is not None and prev_st["lastPtr"] == entry_ptr:
                            prev_st["stableHits"] += 1
                        else:
                            self._attr_stability[(oid, ak)] = {"lastPtr": entry_ptr, "stableHits": 1}
                else:
                    changed_attrs.append((ak, entry_ptr, exit_ptr, pre_hits))
                    with self._lock:
                        self._attr_stability[(oid, ak)] = {"lastPtr": exit_ptr, "stableHits": 0}

            for ak, entry_ptr, exit_ptr, pre_hits in changed_attrs:
                attr_full = f"{arg_label}.{ak}"
                if pre_hits >= 2:
                    with self._lock:
                        mkey = (fn_str, lineno, funcname, attr_full)
                        if mkey not in self._ptr_moves:
                            self._ptr_moves[mkey] = {
                                "file": fn_str,
                                "line": lineno,
                                "callee": funcname,
                                "kind": "attr_ptr_rebind_after_stable",
                                "argPosition": arg_pos,
                                "argName": attr_full,
                                "attrName": ak,
                                "stableHits": pre_hits,
                                "entryPtr": hex(entry_ptr),
                                "exitPtr": hex(exit_ptr),
                            }
                elif pinned_siblings:
                    with self._lock:
                        wkey = (fn_str, lineno, funcname, attr_full)
                        if wkey not in self._attr_rebind_warnings:
                            self._attr_rebind_warnings[wkey] = {
                                "file": fn_str,
                                "line": lineno,
                                "callee": funcname,
                                "kind": "partial_sibling_attr_rebind",
                                "argPosition": arg_pos,
                                "argName": attr_full,
                                "attrName": ak,
                                "pinnedSiblings": sorted(pinned_siblings)[:6],
                                "entryPtr": hex(entry_ptr),
                                "exitPtr": hex(exit_ptr),
                            }

        # 2. Return-to-Arg Address Aliasing (`ret_ptr == arg_ptr`)
        try:
            ret_ptr = self._extract_data_ptr(retval)
        except Exception:
            ret_ptr = 0
        if ret_ptr > 0:
            for pos_idx, param_name, _obj_id, arg_ptr, arg_obj in entry["arg_ptrs"]:
                try:
                    cur_arg_ptr = self._extract_data_ptr(arg_obj) or arg_ptr
                except Exception:
                    cur_arg_ptr = arg_ptr
                if ret_ptr == arg_ptr or ret_ptr == cur_arg_ptr:
                    with self._lock:
                        rkey = (fn_str, lineno, funcname, pos_idx)
                        if rkey not in self._return_aliases:
                            self._return_aliases[rkey] = {
                                "file": fn_str,
                                "line": lineno,
                                "callee": funcname,
                                "matchedArgPosition": pos_idx,
                                "matchedArgName": param_name,
                                "dataPtr": hex(ret_ptr),
                                "isInPlaceAlias": True,
                            }
                        self._ptr_to_alias_callees.setdefault(ret_ptr, set()).add(funcname)
                    break
            with self._lock:
                cs_key = (fn_str, lineno, funcname)
                ptr_counts = self._callsite_ret_ptrs.setdefault(cs_key, {})
                ptr_counts[ret_ptr] = ptr_counts.get(ret_ptr, 0) + 1

        # 2. Cross-Iteration Address Collision inside retained sequences (`list`, `deque`, `tuple`)
        if isinstance(retval, (list, tuple, collections.deque)):
            self._check_container_collisions(fn_str, lineno, funcname, "<return>", retval)
        try:
            f_locals = frame.f_locals
        except Exception:
            f_locals = None
        if f_locals:
            for var_name, val in list(f_locals.items())[:24]:
                if var_name.startswith("__"):
                    continue
                if isinstance(val, (list, collections.deque)):
                    self._check_container_collisions(fn_str, lineno, funcname, var_name, val)

    def drop_frame(self, frame: Any) -> None:
        pm = getattr(self._tls, "pending", None)
        if pm is not None:
            pm.pop(id(frame), None)

    def to_list(self) -> List[Dict[str, Any]]:
        with self._lock:
            items = list(self._records.values())
        items.sort(key=lambda r: (r["is_contiguous"], -r["innerStride"], r["file"], r["line"], r["argName"]))
        return items

    def return_aliases(self) -> List[Dict[str, Any]]:
        with self._lock:
            items = list(self._return_aliases.values())
        items.sort(key=lambda r: (r["file"], r["line"], r["callee"], r["matchedArgPosition"]))
        return items

    def slot_clobbers(self) -> List[Dict[str, Any]]:
        with self._lock:
            items = list(self._slot_clobbers.values())
        items.sort(key=lambda r: (r["file"], r["line"], r["func"], r["container"]))
        return items

    def ptr_moves(self) -> List[Dict[str, Any]]:
        with self._lock:
            items = list(self._ptr_moves.values())
        items.sort(key=lambda r: (r["file"], r["line"], r["callee"], str(r.get("argName") or r.get("argPosition"))))
        return items

    def attr_rebind_warnings(self) -> List[Dict[str, Any]]:
        with self._lock:
            items = list(self._attr_rebind_warnings.values())
        items.sort(key=lambda r: (r["file"], r["line"], r["callee"], str(r.get("argName") or "")))
        return items


class _PerThreadProfileRecorder:
    """
    Thread-safe per-thread call-stack profiler for Python 3.12+ PEP 669 (`sys.monitoring`).
    Unlike stdlib `cProfile` (`_lsprof`), which shares a single `currentProfilerContext`
    pointer across threads under `sys.monitoring` and can corrupt or drop concurrent worker
    frames, each thread maintains an isolated `threading.local()` stack and stats table
    with zero lock contention during execution.
    """

    def __init__(self, sniffer: Optional[_TensorLayoutSniffer] = None) -> None:
        self._tls = threading.local()
        self._lock = threading.Lock()
        self._states: List[_ThreadStackState] = []
        self._clock = time.perf_counter_ns
        self._sniffer = sniffer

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
        if self._sniffer is not None and self._sniffer.should_inspect(code):
            st = self._get_state()
            if not st.in_cb:
                st.in_cb = True
                try:
                    fr = sys._getframe(1)
                    if fr.f_code is code:
                        self._sniffer.sniff_frame(code, fr)
                except Exception:
                    pass
                finally:
                    st.in_cb = False
        self._py_enter(code, False)

    def on_py_resume(self, code: Any, instruction_offset: int) -> None:
        self._py_enter(code, True)

    def on_py_return(self, code: Any, instruction_offset: int, retval: Any) -> None:
        if self._sniffer is not None and self._sniffer.has_pending():
            st = self._get_state()
            if not st.in_cb:
                st.in_cb = True
                try:
                    fr = sys._getframe(1)
                    if fr.f_code is code:
                        self._sniffer.sniff_return(code, fr, retval)
                except Exception:
                    pass
                finally:
                    st.in_cb = False
        self._py_exit(code)

    def on_py_yield(self, code: Any, instruction_offset: int, retval: Any) -> None:
        self._py_exit(code)

    def on_py_unwind(self, code: Any, instruction_offset: int, exception: BaseException) -> None:
        if self._sniffer is not None and self._sniffer.has_pending():
            st = self._get_state()
            if not st.in_cb:
                st.in_cb = True
                try:
                    fr = sys._getframe(1)
                    if fr.f_code is code:
                        self._sniffer.drop_frame(fr)
                except Exception:
                    pass
                finally:
                    st.in_cb = False
        self._py_exit(code)

    def on_call(self, code: Any, instruction_offset: int, callable_obj: Any, arg0: Any) -> None:
        # In CPython 3.12+ PEP 669, pure Python functions and bound methods trigger PY_START/PY_RETURN;
        # all other callables (builtins, C method/wrapper descriptors, C-extension callable objects such as
        # array dispatchers/ufuncs, functools.partial, operator.itemgetter, C types) trigger C_RETURN/C_RAISE.
        if isinstance(callable_obj, (types.FunctionType, types.MethodType)):
            return
        st = self._get_state()
        if st.in_cb:
            return
        st.in_cb = True
        try:
            cname = (
                getattr(callable_obj, "__qualname__", None)
                or getattr(callable_obj, "__name__", None)
                or getattr(type(callable_obj), "__qualname__", None)
                or "c_call"
            )
            cmod = getattr(callable_obj, "__module__", None) or getattr(type(callable_obj), "__module__", None)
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
            "sniffLayoutsEnabled": self._sniffer is not None,
            "totalWallUs": round(total_self_us, 3),
            "entries": entries,
            "tensorLayouts": self._sniffer.to_list() if self._sniffer is not None else [],
            "returnAliases": self._sniffer.return_aliases() if self._sniffer is not None else [],
            "runtimeSlotClobbers": self._sniffer.slot_clobbers() if self._sniffer is not None else [],
            "runtimePtrMoves": self._sniffer.ptr_moves() if self._sniffer is not None else [],
            "runtimeAttrRebindWarnings": self._sniffer.attr_rebind_warnings() if self._sniffer is not None else [],
        }


@contextlib.contextmanager
def cprofile_capture(
    out_path: str,
    include_threads: bool = True,
    target_files: Optional[Iterable[str]] = None,
    sniff_layouts: bool = True,
):
    """
    Zero-dependency CPU profiler helper producing `mousetrap-cprofile/1` JSON.
    When `include_threads=True` (default), captures main + spawned worker threads safely:
      - Python 3.12+ (PEP 669 `sys.monitoring`): uses `_PerThreadProfileRecorder` with
        isolated `threading.local()` call stacks so concurrent worker threads never corrupt
        each other's timings (avoiding CPython `_lsprof`'s shared `currentProfilerContext`
        race and `ValueError('Another profiling tool is already active')`).
      - Python <= 3.11: attaches a per-thread `cProfile.Profile()` safely wrapped in
        `try/except ValueError` so profiler errors can never terminate user worker threads.
    When `sniff_layouts=True`, also runs a 1-shot zero-touch `_TensorLayoutSniffer` on calls
    #1 and #2 of user functions (max 64 functions, ~0% hot-loop overhead) to capture runtime
    tensor/ndarray shapes, strides, contiguity, alignment, and dynamic_shape without modifying
    user code.
    Exports `mousetrap-cprofile/1` JSON ready for:
      `node src/cli.mjs analyze script.py --cprofile <out_path>`
    """
    sniffer = _TensorLayoutSniffer(target_files=target_files) if sniff_layouts else None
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
            recorder = _PerThreadProfileRecorder(sniffer=sniffer)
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

    prev_trace = sys.gettrace() if sniffer is not None else None

    def _return_only_trace(frame, event, arg):
        if event == "return" and sniffer is not None:
            try:
                sniffer.sniff_return(frame.f_code, frame, arg)
            except Exception:
                pass
        return None

    def _call_only_trace(frame, event, arg):
        if event == "call" and sniffer is not None:
            try:
                want_ret = sniffer.sniff_frame(frame.f_code, frame)
                if want_ret:
                    try:
                        frame.f_trace_lines = False
                    except Exception:
                        pass
                    return _return_only_trace
            except Exception:
                pass
        return None  # Disable per-line tracing -> 0% loop body overhead

    if include_threads:
        if use_pep669_fallback:
            def _counted_thread_run(self_thread, *args, **kwargs):
                nonlocal worker_threads_seen
                with worker_lock:
                    worker_threads_seen += 1
                if sniffer is not None:
                    sys.settrace(_call_only_trace)
                try:
                    return orig_thread_run(self_thread, *args, **kwargs)
                finally:
                    if sniffer is not None:
                        sys.settrace(None)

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
                if sniffer is not None:
                    sys.settrace(_call_only_trace)
                try:
                    return orig_thread_run(self_thread, *args, **kwargs)
                finally:
                    if sniffer is not None:
                        sys.settrace(None)
                    if enabled:
                        tp.disable()
                        with worker_lock:
                            worker_profilers.append(tp)

            threading.Thread.run = _profiled_thread_run  # type: ignore[assignment]

    if sniffer is not None:
        sys.settrace(_call_only_trace)
    pr.enable()
    try:
        yield pr
    finally:
        pr.disable()
        if sniffer is not None:
            sys.settrace(prev_trace)
        if include_threads:
            threading.Thread.run = orig_thread_run  # type: ignore[assignment]
        with worker_lock:
            all_profs = [pr] + list(worker_profilers)
            extra_t = worker_threads_seen if use_pep669_fallback else 0
        payload = cprofile_merge_to_dict(all_profs, extra_threads=extra_t)
        payload["sniffLayoutsEnabled"] = sniffer is not None
        if sniffer is not None:
            payload["tensorLayouts"] = sniffer.to_list()
            payload["returnAliases"] = sniffer.return_aliases()
            payload["runtimeSlotClobbers"] = sniffer.slot_clobbers()
            payload["runtimePtrMoves"] = sniffer.ptr_moves()
            payload["runtimeAttrRebindWarnings"] = sniffer.attr_rebind_warnings()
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
