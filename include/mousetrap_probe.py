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
import copy
import hashlib
import json
import math
import sys
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple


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
) -> Dict[str, Any]:
    """
    Runtime Semantic Equivalence Gate for Fast-Route / In-place / CPU-GPU optimizations.
    Verifies 4 data-delivery contracts across every test case:
      1. Input immutability (catches unsafe in-place mutation of caller buffers: INPUT_MUTATION_VIOLATION)
      2. Output structural/meta contract (type, shape, dtype, device, dict keys: CONTRACT_MISMATCH)
      3. Bit-exact / rtol+atol numerical equivalence + optional top-k rank agreement (VALUE_DRIFT)
      4. Optional downstream consumer contract (DOWNSTREAM_DRIFT)
    """
    cases = list(test_cases)
    violations: List[Dict[str, Any]] = []
    stats = {"maxAbsDiff": 0.0, "maxRelDiff": 0.0}
    cases_passed = 0
    input_mut_count = 0

    for idx, case in enumerate(cases):
        if isinstance(case, tuple) and len(case) == 2 and isinstance(case[0], tuple) and isinstance(case[1], dict):
            raw_args, raw_kwargs = case
        elif isinstance(case, tuple):
            raw_args, raw_kwargs = case, {}
        else:
            raw_args, raw_kwargs = (case,), {}

        base_args = tuple(_safe_clone(a) for a in raw_args)
        base_kwargs = {k: _safe_clone(v) for k, v in raw_kwargs.items()}
        cand_args = tuple(_safe_clone(a) for a in raw_args)
        cand_kwargs = {k: _safe_clone(v) for k, v in raw_kwargs.items()}

        pre_digest = _snapshot_digest((cand_args, cand_kwargs)) if check_input_immutability else None

        try:
            base_out = baseline_fn(*base_args, **base_kwargs)
        except Exception as exc:
            violations.append({"caseIndex": idx, "code": "BASELINE_ERROR", "detail": repr(exc)})
            continue

        try:
            cand_out = candidate_fn(*cand_args, **cand_kwargs)
        except Exception as exc:
            violations.append({"caseIndex": idx, "code": "CANDIDATE_ERROR", "detail": repr(exc)})
            continue

        case_ok = True

        if check_input_immutability:
            post_digest = _snapshot_digest((cand_args, cand_kwargs))
            if post_digest != pre_digest:
                case_ok = False
                input_mut_count += 1
                violations.append({
                    "caseIndex": idx,
                    "code": "INPUT_MUTATION_VIOLATION",
                    "detail": "Candidate mutated caller input buffer(s) in-place; unsafe unless caller explicitly transfers ownership.",
                })

        err = _compare_values(base_out, cand_out, rtol, atol, "output", stats)
        if err:
            case_ok = False
            violations.append({"caseIndex": idx, "code": err[0], "detail": err[1]})

        if topk and topk > 0:
            bf: List[float] = []
            cf: List[float] = []
            if _flatten_floats(_to_plain(base_out), bf) and _flatten_floats(_to_plain(cand_out), cf) and len(bf) == len(cf) and len(bf) >= topk:
                b_top = sorted(range(len(bf)), key=lambda i: bf[i], reverse=True)[:topk]
                c_top = sorted(range(len(cf)), key=lambda i: cf[i], reverse=True)[:topk]
                if b_top != c_top:
                    case_ok = False
                    violations.append({
                        "caseIndex": idx,
                        "code": "VALUE_DRIFT",
                        "detail": f"top-{topk} index order changed: {b_top} -> {c_top}",
                    })

        if downstream_fn is not None:
            try:
                ds_base = downstream_fn(_safe_clone(base_out))
                ds_cand = downstream_fn(_safe_clone(cand_out))
                ds_err = _compare_values(ds_base, ds_cand, rtol, atol, "downstream", stats)
                if ds_err:
                    case_ok = False
                    violations.append({"caseIndex": idx, "code": "DOWNSTREAM_DRIFT", "detail": ds_err[1]})
            except Exception as exc:
                case_ok = False
                violations.append({"caseIndex": idx, "code": "DOWNSTREAM_DRIFT", "detail": repr(exc)})

        if case_ok:
            cases_passed += 1

    return {
        "pass": len(cases) > 0 and len(violations) == 0,
        "casesTested": len(cases),
        "casesPassed": cases_passed,
        "rtol": rtol,
        "atol": atol,
        "inputImmutabilityChecked": bool(check_input_immutability),
        "inputMutationViolations": input_mut_count,
        "maxAbsDiff": float(f"{stats['maxAbsDiff']:.3e}"),
        "maxRelDiff": float(f"{stats['maxRelDiff']:.3e}"),
        "violations": violations,
    }
