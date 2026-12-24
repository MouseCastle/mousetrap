#!/usr/bin/env python3
"""
mousetrap · Zero-Dependency Cross-Platform Library-Agnostic Python AST Scanner
Uses Python's built-in `ast` module to extract purely structural Python facts:
  - imports, imported top-level modules, wildcard imports
  - classes and base classes
  - function/method spans, decorators, enclosing class bases
  - per-function method calls by receiver variable (for contextual rules)
  - call sites (resolved callee, attr, owner, kwargs, args, loopDepth, inBranch, activeWith)
  - subscript sites (owner, attr, sliceKind: compare_mask | subscript, loopDepth)
  - for-loop sites (iter callee, isRangeLen, hasSubscriptArith)
  - augmented assignment sites inside loops (op, target, value, loopDepth)

Contains ZERO hardcoded third-party library names; all library/project rules live
in external declarative LUT JSON files (`mousetrap-lut/1`).
Works identically on Windows, Linux, and macOS (UTF-8 enforced).
"""
import ast
import json
import re
import sys

OBS_STDLIB_PREFIXES = ("logging.", "warnings.", "pprint.", "traceback.", "sys.stdout.", "sys.stderr.")
OBS_DIRECT_CALLS = {"print", "pprint", "warnings.warn", "traceback.print_exc", "traceback.print_stack"}
OBS_LOGGER_METHODS = {"trace", "debug", "info", "warning", "warn", "error", "critical", "exception", "log", "fatal"}
RETENTION_METHODS = {"append", "extend", "insert", "setdefault", "put", "put_nowait", "send", "appendleft", "add"}
RETENTION_CONTAINER_RE = re.compile(
    r"(?:^|_)(?:frame|frames|saved|ring|history|archive|snapshot|snapshots|cache|replay|record|records|trace|traces|dump|buffer|buf|queue|q)(?:$|_)",
    re.I,
)
GUARD_FLAG_RE = re.compile(
    r"(?:^|_)(?:debug|trace|dump|log|logging|verbose|profile|profiling|record|recording|save_frames|save_history|save_debug|isEnabledFor|__debug__|enabled)(?:$|_)",
    re.I,
)
COLLECTOR_CALL_NAMES = {"list", "dict", "set", "deque", "collections.deque", "defaultdict", "collections.defaultdict"}
MUTABLE_BUFFER_CONSTRUCTORS = {"bytearray", "memoryview", "array.array", "array"}
STDLIB_COPY_METHODS = {"copy", "deepcopy", "tolist"}
STDLIB_COPY_BUILTINS = {"bytes", "bytearray", "list", "tuple", "dict", "set", "copy.copy", "copy.deepcopy"}
NON_OPAQUE_BUILTINS = {
    "len", "range", "enumerate", "zip", "min", "max", "sum", "abs", "int", "float", "str", "bool",
    "type", "isinstance", "issubclass", "id", "hash", "repr", "print", "bytes", "bytearray",
    "list", "tuple", "dict", "set", "memoryview", "sorted", "reversed", "any", "all", "iter",
    "next", "map", "filter", "round", "format", "getattr", "hasattr", "callable", "open",
    "super", "object", "slice", "chr", "ord", "divmod", "pow", "hex", "bin", "oct",
    "copy.copy", "copy.deepcopy",
}


def is_scalar_const_expr(node):
    if isinstance(node, ast.Constant):
        return True
    if isinstance(node, ast.UnaryOp) and isinstance(node.operand, ast.Constant):
        return True
    return False


def is_stdlib_copy_call(node, imports):
    if isinstance(node, ast.Await):
        node = node.value
    if not isinstance(node, ast.Call):
        return False
    if isinstance(node.func, ast.Attribute) and node.func.attr in STDLIB_COPY_METHODS:
        return True
    raw = dotted_name(node.func) or ""
    resolved = resolve_callee(raw, imports) if raw else ""
    return raw in STDLIB_COPY_BUILTINS or resolved in STDLIB_COPY_BUILTINS


def extract_arg_var_info(expr):
    """Return (var_name, is_indexed) for an expression passed as a call arg or escaped value."""
    if isinstance(expr, ast.Name):
        return (expr.id, False)
    if isinstance(expr, ast.Subscript) and isinstance(expr.value, ast.Name):
        sl = expr.slice
        is_whole_slice = (
            isinstance(sl, ast.Slice)
            and sl.lower is None
            and sl.upper is None
            and sl.step is None
        )
        return (expr.value.id, not is_whole_slice)
    return (None, False)


def is_observability_call(raw_callee, resolved_callee, owner="", attr="", is_void_expr=False):
    rc = (resolved_callee or raw_callee or "").strip()
    raw = (raw_callee or "").strip()
    if rc in OBS_DIRECT_CALLS or raw in OBS_DIRECT_CALLS:
        return True
    if rc.startswith(OBS_STDLIB_PREFIXES) or raw.startswith(OBS_STDLIB_PREFIXES):
        return True
    owner_leaf = (owner or "").split(".")[-1].lower()
    if owner_leaf in {"logger", "log", "logging"}:
        return True
    if is_void_expr and attr in OBS_LOGGER_METHODS:
        return True
    if owner_leaf.endswith("logger") and attr in OBS_LOGGER_METHODS:
        return True
    return False


def is_empty_collector_expr(node):
    if isinstance(node, (ast.List, ast.Set)):
        return len(node.elts) == 0
    if isinstance(node, ast.Dict):
        return len(node.keys) == 0
    if isinstance(node, ast.Call):
        fn = dotted_name(node.func) or ""
        if fn in COLLECTOR_CALL_NAMES or fn.endswith(".deque"):
            return len(node.args) == 0 and len(node.keywords) == 0
    return False


def is_mutable_buffer_ctor_expr(node, imports):
    if not isinstance(node, ast.Call):
        return (False, None)
    raw = dotted_name(node.func) or ""
    resolved = resolve_callee(raw, imports) if raw else ""
    callee = resolved or raw or None
    is_mut = raw in MUTABLE_BUFFER_CONSTRUCTORS or resolved in MUTABLE_BUFFER_CONSTRUCTORS
    return (is_mut, callee)


def _stmt_is_unconditional_exit(stmt):
    if isinstance(stmt, (ast.Raise, ast.Return, ast.Break)):
        return True
    if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
        fn = dotted_name(stmt.value.func) or ""
        if fn in {"sys.exit", "os._exit", "exit", "quit"}:
            return True
    return False


def classify_if_guard(if_node):
    """Classify enclosing `if` guard as `'error-exit'`, `'periodic'`, `'flag'`, or `None`."""
    if not isinstance(if_node, ast.If):
        return None
    if if_node.body and _stmt_is_unconditional_exit(if_node.body[-1]):
        return "error-exit"
    test = if_node.test
    # Periodic modulo (`step % N == 0`) or bitmask (`(idx & mask) == 0`)
    for child in ast.walk(test):
        if isinstance(child, ast.BinOp) and isinstance(child.op, (ast.Mod, ast.BitAnd)):
            return "periodic"
    # Debug / trace / dump / log / verbose / profile / record / save_frames / isEnabledFor / __debug__
    for child in ast.walk(test):
        if isinstance(child, ast.Name) and GUARD_FLAG_RE.search(child.id):
            return "flag"
        if isinstance(child, ast.Attribute) and GUARD_FLAG_RE.search(child.attr):
            return "flag"
    return None


def root_var_name(node):
    cur = node
    while isinstance(cur, (ast.Attribute, ast.Subscript)):
        cur = cur.value
    return cur.id if isinstance(cur, ast.Name) else None


def is_retention_target_expr(tgt, pre_loop_collectors, params):
    if isinstance(tgt, ast.Attribute):
        root = root_var_name(tgt)
        if root in {"self", "cls"}:
            return True
        if root and RETENTION_CONTAINER_RE.search(root):
            return True
        return False
    if isinstance(tgt, ast.Subscript):
        root = root_var_name(tgt)
        if root in {"self", "cls"}:
            return True
        if root in pre_loop_collectors:
            return True
        if root and RETENTION_CONTAINER_RE.search(root):
            return True
        return False
    return False


def is_retention_call_expr(expr, pre_loop_collectors):
    if isinstance(expr, ast.Await):
        expr = expr.value
    if not isinstance(expr, ast.Call) or not isinstance(expr.func, ast.Attribute):
        return False
    attr = expr.func.attr
    if attr not in RETENTION_METHODS:
        return False
    owner = dotted_name(expr.func.value) or ""
    root = root_var_name(expr.func.value)
    if root in {"self", "cls"} or root in pre_loop_collectors:
        return True
    if root and RETENTION_CONTAINER_RE.search(root):
        return True
    if owner and RETENTION_CONTAINER_RE.search(owner.split(".")[-1]):
        return True
    return False


def literal_preview(node):
    if node is None:
        return None
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (str, int, float, bool)):
            return str(node.value)
        return None
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = literal_preview(node.value)
        return f"{base}.{node.attr}" if base else node.attr
    return None


def dotted_name(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        left = dotted_name(node.value)
        return f"{left}.{node.attr}" if left else node.attr
    return None


def resolve_callee(raw, imports):
    if not raw:
        return ""
    parts = raw.split(".")
    head = parts[0]
    if head in imports:
        return ".".join([imports[head]] + parts[1:])
    return raw


def with_expr_name(expr, imports):
    if isinstance(expr, ast.Call):
        raw = dotted_name(expr.func) or ""
        resolved = resolve_callee(raw, imports)
        # Preserve bool arg preview when present (e.g. set_grad_enabled(False))
        if expr.args and isinstance(expr.args[0], ast.Constant) and isinstance(expr.args[0].value, bool):
            return f"{resolved or raw}({expr.args[0].value})"
        return resolved or raw
    raw = dotted_name(expr) or ""
    return resolve_callee(raw, imports) or raw


def is_range_len_call(node):
    if not isinstance(node, ast.Call):
        return False
    fn_name = dotted_name(node.func) or ""
    if fn_name != "range" or not node.args:
        return False
    for arg in node.args:
        if isinstance(arg, ast.Call) and (dotted_name(arg.func) or "") == "len":
            return True
        if isinstance(arg, ast.Attribute) and arg.attr == "shape":
            return True
    return False


def has_subscript_arithmetic(stmts, loop_var):
    """Return True if loop body performs arithmetic on subscripted elements indexed by loop_var."""
    if not loop_var:
        return False

    def uses_loop_var_subscript(node):
        for child in ast.walk(node):
            if isinstance(child, ast.Subscript):
                for sub in ast.walk(child.slice):
                    if isinstance(sub, ast.Name) and sub.id == loop_var:
                        return True
        return False

    for st in stmts:
        for child in ast.walk(st):
            if isinstance(child, ast.AugAssign) and isinstance(child.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Pow)):
                if uses_loop_var_subscript(child.value) or uses_loop_var_subscript(child.target):
                    return True
            elif isinstance(child, ast.BinOp) and isinstance(child.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Pow)):
                if uses_loop_var_subscript(child.left) or uses_loop_var_subscript(child.right):
                    return True
    return False


def collect_func_receiver_methods(node):
    """Map receiver variable name -> sorted list of zero/any-arg method attrs called on it in this function."""
    methods_by_owner = {}
    for child in ast.walk(node):
        if isinstance(child, ast.Call) and isinstance(child.func, ast.Attribute):
            owner = dotted_name(child.func.value)
            if owner:
                methods_by_owner.setdefault(owner, set()).add(child.func.attr)
    return {k: sorted(v) for k, v in methods_by_owner.items()}


def aug_op_name(op):
    mapping = {
        ast.Add: "+=",
        ast.Sub: "-=",
        ast.Mult: "*=",
        ast.Div: "/=",
        ast.FloorDiv: "//=",
        ast.Mod: "%=",
        ast.Pow: "**=",
    }
    for cls, sym in mapping.items():
        if isinstance(op, cls):
            return sym
    return type(op).__name__


def extract_ordered_calls(expr, imports):
    """Extract calls in inner-to-outer execution order for chained expressions like a.b().c()."""
    ordered = []

    def walk(node, awaited=False):
        if isinstance(node, ast.Await):
            walk(node.value, awaited=True)
            return
        if isinstance(node, ast.Call):
            # Visit receiver/args first (evaluated before this call executes)
            if isinstance(node.func, ast.Attribute):
                walk(node.func.value, awaited=False)
            arg_vars = []
            call_args = []
            for idx, a in enumerate(node.args):
                walk(a, awaited=False)
                arg_vars.extend(collect_load_names(a))
                vn, is_idx = extract_arg_var_info(a)
                call_args.append({
                    "index": idx,
                    "kwName": None,
                    "varName": vn,
                    "isIndexed": is_idx,
                })
            for kw in node.keywords:
                walk(kw.value, awaited=False)
                arg_vars.extend(collect_load_names(kw.value))
                if kw.arg is not None:
                    vn, is_idx = extract_arg_var_info(kw.value)
                    call_args.append({
                        "index": None,
                        "kwName": kw.arg,
                        "varName": vn,
                        "isIndexed": is_idx,
                    })
            raw = dotted_name(node.func) or ""
            attr = node.func.attr if isinstance(node.func, ast.Attribute) else ""
            owner = dotted_name(node.func.value) if isinstance(node.func, ast.Attribute) else (raw if not attr else "")
            resolved = resolve_callee(raw, imports) if raw else (f".{attr}" if attr else "")
            ordered.append({
                "rawCallee": raw or (f".{attr}" if attr else ""),
                "resolvedCallee": resolved,
                "owner": owner or "",
                "attr": attr,
                "argVars": sorted(set(arg_vars)),
                "callArgs": call_args,
                "isCopyCall": is_stdlib_copy_call(node, imports),
                "isAwaited": bool(awaited),
                "line": node.lineno,
            })
        else:
            for child in ast.iter_child_nodes(node):
                walk(child, awaited=False)

    walk(expr, awaited=False)
    return ordered


def collect_load_names(expr):
    """Return sorted list of top-level variable names read (Load) inside an expression."""
    names = set()
    for child in ast.walk(expr):
        if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Load):
            names.add(child.id)
    return sorted(names)


def extract_func_dataflow(fn_node, imports, lines):
    """Extract library-agnostic Def-Use steps and variable alias/liveness/escape facts for one function."""
    params = []
    if hasattr(fn_node, "args") and fn_node.args:
        for a in list(getattr(fn_node.args, "posonlyargs", [])) + list(fn_node.args.args) + list(fn_node.args.kwonlyargs):
            if a.arg != "self" and a.arg != "cls":
                params.append(a.arg)
        if fn_node.args.vararg:
            params.append(fn_node.args.vararg.arg)
        if fn_node.args.kwarg:
            params.append(fn_node.args.kwarg.arg)

    var_uses = {}

    def ensure_var(name):
        if name not in var_uses:
            var_uses[name] = {
                "isParam": name in params,
                "definedLines": [],
                "readLines": [],
                "escaped": False,
                "escapeReasons": [],
                "aliases": [],
            }
        return var_uses[name]

    for p in params:
        v = ensure_var(p)
        v["definedLines"].append(fn_node.lineno)

    steps = []
    pre_loop_collectors = set()
    return_vars = set()
    out_param_vars = set()
    has_explicit_output = False

    def mark_escape(name, reason):
        if not name:
            return
        v = ensure_var(name)
        v["escaped"] = True
        if reason not in v["escapeReasons"]:
            v["escapeReasons"].append(reason)

    def record_reads(expr, lineno):
        for nm in collect_load_names(expr):
            v = ensure_var(nm)
            if lineno not in v["readLines"]:
                v["readLines"].append(lineno)

    def code_at(ln):
        return lines[ln - 1].strip() if 1 <= ln <= len(lines) else ""

    def active_guard(guard_stack):
        for g in reversed(guard_stack):
            if g:
                return g
        return None

    def expr_is_obs_call(expr, is_void_expr=False):
        if isinstance(expr, ast.Await):
            expr = expr.value
        if not isinstance(expr, ast.Call):
            return False
        raw = dotted_name(expr.func) or ""
        attr = expr.func.attr if isinstance(expr.func, ast.Attribute) else ""
        owner = dotted_name(expr.func.value) if isinstance(expr.func, ast.Attribute) else ""
        resolved = resolve_callee(raw, imports) if raw else (f".{attr}" if attr else "")
        return is_observability_call(raw, resolved, owner, attr, is_void_expr=is_void_expr)

    def walk_stmts(stmts, loop_depth, guard_stack):
        nonlocal has_explicit_output
        g_kind = active_guard(guard_stack)
        for st in stmts:
            if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if isinstance(st, (ast.For, ast.AsyncFor)):
                record_reads(st.iter, st.lineno)
                if isinstance(st.target, ast.Name):
                    v = ensure_var(st.target.id)
                    v["definedLines"].append(st.lineno)
                walk_stmts(st.body, loop_depth + 1, guard_stack)
                walk_stmts(st.orelse, loop_depth, guard_stack)
            elif isinstance(st, ast.While):
                record_reads(st.test, st.lineno)
                walk_stmts(st.body, loop_depth + 1, guard_stack)
                walk_stmts(st.orelse, loop_depth, guard_stack)
            elif isinstance(st, (ast.With, ast.AsyncWith)):
                for it in st.items:
                    record_reads(it.context_expr, st.lineno)
                walk_stmts(st.body, loop_depth, guard_stack)
            elif isinstance(st, ast.If):
                record_reads(st.test, st.lineno)
                ig = classify_if_guard(st)
                walk_stmts(st.body, loop_depth, guard_stack + [ig])
                walk_stmts(st.orelse, loop_depth, guard_stack)
            elif isinstance(st, ast.Try):
                walk_stmts(st.body, loop_depth, guard_stack)
                for h in st.handlers:
                    walk_stmts(h.body, loop_depth, guard_stack)
                walk_stmts(st.orelse, loop_depth, guard_stack)
                walk_stmts(st.finalbody, loop_depth, guard_stack)
            elif isinstance(st, ast.Return):
                if st.value is not None:
                    has_explicit_output = True
                    record_reads(st.value, st.lineno)
                    in_vars = collect_load_names(st.value)
                    for nm in in_vars:
                        return_vars.add(nm)
                        mark_escape(nm, f"returned at line {st.lineno}")
                    calls = extract_ordered_calls(st.value, imports)
                    if calls:
                        steps.append({
                            "line": st.lineno,
                            "targetVar": None,
                            "inputVars": in_vars,
                            "calls": calls,
                            "isAliasAssign": False,
                            "writesExternal": False,
                            "writesRetentionState": False,
                            "isReturnExpr": True,
                            "isObservabilityCall": expr_is_obs_call(st.value),
                            "guardKind": g_kind,
                            "loopDepth": loop_depth,
                            "code": code_at(st.lineno),
                        })
            elif isinstance(st, ast.Assign):
                record_reads(st.value, st.lineno)
                in_vars = collect_load_names(st.value)
                calls = extract_ordered_calls(st.value, imports)
                is_alias = isinstance(st.value, ast.Name)
                alias_src = st.value.id if is_alias else None
                writes_ext = False
                writes_ret = False
                writes_out_param = False
                target_var = None
                for tgt in st.targets:
                    if isinstance(tgt, ast.Name):
                        target_var = tgt.id
                        v = ensure_var(tgt.id)
                        v["definedLines"].append(st.lineno)
                        if loop_depth == 0 and is_empty_collector_expr(st.value):
                            pre_loop_collectors.add(tgt.id)
                        if is_alias and alias_src:
                            src_v = ensure_var(alias_src)
                            if tgt.id not in src_v["aliases"]:
                                src_v["aliases"].append(tgt.id)
                    elif isinstance(tgt, (ast.Attribute, ast.Subscript)):
                        writes_ext = True
                        if is_retention_target_expr(tgt, pre_loop_collectors, params):
                            writes_ret = True
                        elif isinstance(tgt, ast.Subscript):
                            rname = root_var_name(tgt)
                            if rname in params:
                                writes_out_param = True
                                has_explicit_output = True
                                out_param_vars.add(rname)
                                for nm in in_vars:
                                    out_param_vars.add(nm)
                        for nm in in_vars:
                            mark_escape(nm, f"stored externally at line {st.lineno}")
                steps.append({
                    "line": st.lineno,
                    "targetVar": target_var,
                    "inputVars": in_vars,
                    "calls": calls,
                    "isAliasAssign": is_alias,
                    "writesExternal": writes_ext,
                    "writesRetentionState": writes_ret,
                    "writesOutputParam": writes_out_param,
                    "isObservabilityCall": expr_is_obs_call(st.value),
                    "guardKind": g_kind,
                    "loopDepth": loop_depth,
                    "code": code_at(st.lineno),
                })
            elif isinstance(st, ast.AnnAssign) and st.value is not None:
                record_reads(st.value, st.lineno)
                in_vars = collect_load_names(st.value)
                calls = extract_ordered_calls(st.value, imports)
                target_var = st.target.id if isinstance(st.target, ast.Name) else None
                writes_ext = isinstance(st.target, (ast.Attribute, ast.Subscript))
                writes_ret = is_retention_target_expr(st.target, pre_loop_collectors, params) if writes_ext else False
                writes_out_param = False
                if target_var:
                    ensure_var(target_var)["definedLines"].append(st.lineno)
                    if loop_depth == 0 and is_empty_collector_expr(st.value):
                        pre_loop_collectors.add(target_var)
                elif writes_ext:
                    if not writes_ret and isinstance(st.target, ast.Subscript):
                        rname = root_var_name(st.target)
                        if rname in params:
                            writes_out_param = True
                            has_explicit_output = True
                            out_param_vars.add(rname)
                            for nm in in_vars:
                                out_param_vars.add(nm)
                    for nm in in_vars:
                        mark_escape(nm, f"stored externally at line {st.lineno}")
                steps.append({
                    "line": st.lineno,
                    "targetVar": target_var,
                    "inputVars": in_vars,
                    "calls": calls,
                    "isAliasAssign": isinstance(st.value, ast.Name),
                    "writesExternal": writes_ext,
                    "writesRetentionState": writes_ret,
                    "writesOutputParam": writes_out_param,
                    "isObservabilityCall": expr_is_obs_call(st.value),
                    "guardKind": g_kind,
                    "loopDepth": loop_depth,
                    "code": code_at(st.lineno),
                })
            elif isinstance(st, ast.AugAssign):
                record_reads(st.value, st.lineno)
                in_vars = collect_load_names(st.value)
                target_var = st.target.id if isinstance(st.target, ast.Name) else None
                writes_ext = isinstance(st.target, (ast.Attribute, ast.Subscript))
                writes_ret = is_retention_target_expr(st.target, pre_loop_collectors, params) if writes_ext else False
                if target_var:
                    record_reads(st.target, st.lineno)
                    ensure_var(target_var)["definedLines"].append(st.lineno)
                steps.append({
                    "line": st.lineno,
                    "targetVar": target_var,
                    "inputVars": sorted(set(in_vars + ([target_var] if target_var else []))),
                    "calls": extract_ordered_calls(st.value, imports),
                    "isAliasAssign": False,
                    "writesExternal": writes_ext,
                    "writesRetentionState": writes_ret,
                    "isObservabilityCall": False,
                    "guardKind": g_kind,
                    "loopDepth": loop_depth,
                    "code": code_at(st.lineno),
                })
            elif isinstance(st, ast.Expr):
                record_reads(st.value, st.lineno)
                if isinstance(st.value, (ast.Yield, ast.YieldFrom)) and st.value.value is not None:
                    has_explicit_output = True
                    for nm in collect_load_names(st.value.value):
                        return_vars.add(nm)
                        mark_escape(nm, f"yielded at line {st.lineno}")
                else:
                    calls = extract_ordered_calls(st.value, imports)
                    if calls:
                        is_obs = expr_is_obs_call(st.value, is_void_expr=True)
                        writes_ret = (not is_obs) and is_retention_call_expr(st.value, pre_loop_collectors)
                        steps.append({
                            "line": st.lineno,
                            "targetVar": None,
                            "inputVars": collect_load_names(st.value),
                            "calls": calls,
                            "isAliasAssign": False,
                            "writesExternal": writes_ret,
                            "writesRetentionState": writes_ret,
                            "isObservabilityCall": is_obs,
                            "guardKind": g_kind,
                            "loopDepth": loop_depth,
                            "code": code_at(st.lineno),
                        })

    walk_stmts(fn_node.body, 0, [])

    # Backward Def-Use output slice (`spineVars`) from return/yield + mutated output params
    spine_vars = set(return_vars) | set(out_param_vars)
    changed = True
    while changed:
        changed = False
        for step in reversed(steps):
            if step.get("isObservabilityCall") or step.get("writesRetentionState"):
                continue
            tv = step.get("targetVar")
            if (tv and tv in spine_vars) or step.get("isReturnExpr") or step.get("writesOutputParam"):
                for iv in step.get("inputVars", []):
                    if iv not in spine_vars:
                        spine_vars.add(iv)
                        changed = True

    # Classify `dataflowRole` on every step
    for step in steps:
        g_kind = step.get("guardKind")
        if step.get("isObservabilityCall"):
            step["dataflowRole"] = "observability-guarded" if g_kind else "observability-unguarded"
        elif g_kind:
            step["dataflowRole"] = "observability-guarded"
        elif step.get("writesRetentionState"):
            step["dataflowRole"] = "state-retention"
        else:
            step["dataflowRole"] = "compute-spine"

    # Finalize lastReadLine for every variable
    for v in var_uses.values():
        v["readLines"] = sorted(set(v["readLines"]))
        v["lastReadLine"] = v["readLines"][-1] if v["readLines"] else 0

    return {
        "params": params,
        "spineVars": sorted(spine_vars),
        "preLoopCollectors": sorted(pre_loop_collectors),
        "hasExplicitOutput": has_explicit_output,
        "varUses": var_uses,
        "steps": steps,
    }


def build_func_param_summary(fn_node, params):
    """Name-agnostic intra-module summary: which param indices are subscript-mutated and/or returned."""
    alias_to_idx = {p: idx for idx, p in enumerate(params)}
    mutated = set()
    returned = set()
    intra_calls = []  # (call_node, target_var_names, is_return)
    return_var_names = set()
    mutated_var_names = set()

    def walk_body(stmts):
        for st in stmts:
            if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if isinstance(st, ast.Assign):
                src_idx = None
                if isinstance(st.value, ast.Name) and st.value.id in alias_to_idx:
                    src_idx = alias_to_idx[st.value.id]
                elif isinstance(st.value, ast.Call):
                    fn_raw = dotted_name(st.value.func) or ""
                    if fn_raw == "memoryview" and st.value.args and isinstance(st.value.args[0], ast.Name):
                        src_idx = alias_to_idx.get(st.value.args[0].id)
                for tgt in st.targets:
                    if isinstance(tgt, ast.Name) and src_idx is not None:
                        alias_to_idx[tgt.id] = src_idx
                    elif isinstance(tgt, ast.Subscript):
                        rname = root_var_name(tgt)
                        if rname:
                            mutated_var_names.add(rname)
                            if rname in alias_to_idx:
                                mutated.add(alias_to_idx[rname])
                if isinstance(st.value, ast.Call):
                    intra_calls.append((st.value, [t.id for t in st.targets if isinstance(t, ast.Name)], False))
            elif isinstance(st, ast.AnnAssign) and st.value is not None:
                if isinstance(st.target, ast.Name) and isinstance(st.value, ast.Name) and st.value.id in alias_to_idx:
                    alias_to_idx[st.target.id] = alias_to_idx[st.value.id]
                elif isinstance(st.target, ast.Subscript):
                    rname = root_var_name(st.target)
                    if rname:
                        mutated_var_names.add(rname)
                        if rname in alias_to_idx:
                            mutated.add(alias_to_idx[rname])
                if isinstance(st.value, ast.Call):
                    intra_calls.append((st.value, [st.target.id] if isinstance(st.target, ast.Name) else [], False))
            elif isinstance(st, ast.AugAssign):
                if isinstance(st.target, ast.Subscript):
                    rname = root_var_name(st.target)
                    if rname:
                        mutated_var_names.add(rname)
                        if rname in alias_to_idx:
                            mutated.add(alias_to_idx[rname])
            elif isinstance(st, ast.Expr) and isinstance(st.value, ast.Call):
                intra_calls.append((st.value, [], False))
            elif isinstance(st, ast.Return) and st.value is not None:
                rv = st.value.value if isinstance(st.value, ast.Await) else st.value
                if isinstance(rv, ast.Name):
                    return_var_names.add(rv.id)
                    if rv.id in alias_to_idx:
                        returned.add(alias_to_idx[rv.id])
                elif isinstance(rv, ast.Call):
                    intra_calls.append((rv, [], True))
                elif isinstance(rv, (ast.Tuple, ast.List)):
                    for elt in rv.elts:
                        if isinstance(elt, ast.Name):
                            return_var_names.add(elt.id)
                            if elt.id in alias_to_idx:
                                returned.add(alias_to_idx[elt.id])
                        elif isinstance(elt, ast.Call):
                            intra_calls.append((elt, [], True))
                elif isinstance(rv, ast.Subscript) and isinstance(rv.value, ast.Name):
                    vn, is_idx = extract_arg_var_info(rv)
                    if vn and not is_idx:
                        return_var_names.add(vn)
                        if vn in alias_to_idx:
                            returned.add(alias_to_idx[vn])
            elif isinstance(st, (ast.For, ast.AsyncFor, ast.While)):
                walk_body(st.body)
                walk_body(st.orelse)
            elif isinstance(st, (ast.If, ast.With, ast.AsyncWith)):
                walk_body(st.body)
                if hasattr(st, "orelse"):
                    walk_body(st.orelse)
            elif isinstance(st, ast.Try):
                walk_body(st.body)
                for h in st.handlers:
                    walk_body(h.body)
                walk_body(st.orelse)
                walk_body(st.finalbody)

    walk_body(fn_node.body)
    summary = {
        "paramNames": list(params),
        "mutatedParamIndices": sorted(mutated),
        "returnedParamIndices": sorted(returned),
    }
    internal = {
        "alias_to_idx": alias_to_idx,
        "mutated": mutated,
        "returned": returned,
        "intra_calls": intra_calls,
        "return_var_names": return_var_names,
        "mutated_var_names": mutated_var_names,
    }
    return summary, internal


def _resolve_call_summary(call_node, imports, module_summaries, current_class=None, unambiguous_methods=None):
    """Look up an intra-module function/method summary for a call AST node."""
    raw = dotted_name(call_node.func) or ""
    if not raw:
        return None
    if raw in module_summaries:
        return module_summaries[raw]
    if isinstance(call_node.func, ast.Attribute):
        owner = dotted_name(call_node.func.value) or ""
        attr = call_node.func.attr
        if current_class and owner in {"self", "cls"}:
            q = f"{current_class}.{attr}"
            if q in module_summaries:
                return module_summaries[q]
        if unambiguous_methods and attr in unambiguous_methods:
            return unambiguous_methods[attr]
    resolved = resolve_callee(raw, imports)
    if resolved in module_summaries:
        return module_summaries[resolved]
    return None


def _match_call_arg_index(summary, idx, kw_name):
    if idx is not None:
        return idx if 0 <= idx < len(summary["paramNames"]) else None
    if kw_name is not None and kw_name in summary["paramNames"]:
        return summary["paramNames"].index(kw_name)
    return None


def _is_non_opaque_builtin_call(call_node, imports):
    raw = dotted_name(call_node.func) or ""
    resolved = resolve_callee(raw, imports) if raw else ""
    if raw in NON_OPAQUE_BUILTINS or resolved in NON_OPAQUE_BUILTINS:
        return True
    if is_stdlib_copy_call(call_node, imports):
        return True
    attr = call_node.func.attr if isinstance(call_node.func, ast.Attribute) else ""
    owner = dotted_name(call_node.func.value) if isinstance(call_node.func, ast.Attribute) else ""
    if is_observability_call(raw, resolved, owner, attr, is_void_expr=False):
        return True
    if attr in RETENTION_METHODS:
        return True
    return False


def analyze_loop_buffer_events(fn_node, fn_info, module_summaries, imports, lines, unambiguous_methods=None):
    """Detect name-agnostic pre-loop non-indexed buffer reuse & slot-clobber events inside loops."""
    df = fn_info.get("dataflow") or {}
    params = list(df.get("params") or [])
    pre_loop_collectors = set(df.get("preLoopCollectors") or [])
    var_uses = df.get("varUses") or {}
    current_class = fn_info.get("className")

    def code_at(ln):
        return lines[ln - 1].strip() if 1 <= ln <= len(lines) else ""

    # Collect variables defined at loop_depth == 0 (excluding empty collectors and scalar constants)
    pre_loop_vars = set(params)
    pre_loop_var_def_line = {p: fn_node.lineno for p in params}
    pre_loop_mutable_buf_vars = set()
    pre_loop_init_callee = {}  # varName -> init call callee (for optional LUT buffer-allocator checks)

    def collect_pre_loop_defs(stmts):
        for st in stmts:
            if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.For, ast.AsyncFor, ast.While)):
                continue
            if isinstance(st, ast.Assign):
                if not is_empty_collector_expr(st.value) and not is_scalar_const_expr(st.value):
                    is_mut_ctor, init_callee = is_mutable_buffer_ctor_expr(st.value, imports)
                    for tgt in st.targets:
                        if isinstance(tgt, ast.Name) and tgt.id not in pre_loop_collectors:
                            pre_loop_vars.add(tgt.id)
                            pre_loop_var_def_line.setdefault(tgt.id, st.lineno)
                            if is_mut_ctor:
                                pre_loop_mutable_buf_vars.add(tgt.id)
                            if init_callee:
                                pre_loop_init_callee[tgt.id] = init_callee
            elif isinstance(st, ast.AnnAssign) and st.value is not None:
                if not is_empty_collector_expr(st.value) and not is_scalar_const_expr(st.value):
                    is_mut_ctor, init_callee = is_mutable_buffer_ctor_expr(st.value, imports)
                    if isinstance(st.target, ast.Name) and st.target.id not in pre_loop_collectors:
                        pre_loop_vars.add(st.target.id)
                        pre_loop_var_def_line.setdefault(st.target.id, st.lineno)
                        if is_mut_ctor:
                            pre_loop_mutable_buf_vars.add(st.target.id)
                        if init_callee:
                            pre_loop_init_callee[st.target.id] = init_callee
            elif isinstance(st, (ast.If, ast.With, ast.AsyncWith)):
                collect_pre_loop_defs(st.body)
                if hasattr(st, "orelse"):
                    collect_pre_loop_defs(st.orelse)
            elif isinstance(st, ast.Try):
                collect_pre_loop_defs(st.body)
                for h in st.handlers:
                    collect_pre_loop_defs(h.body)
                collect_pre_loop_defs(st.orelse)
                collect_pre_loop_defs(st.finalbody)

    collect_pre_loop_defs(fn_node.body)
    if not pre_loop_vars:
        return []

    events = []

    def inspect_loop(loop_node):
        direct_mutated = {}       # varName -> { mutLine, mutCode }
        callee_mutated = {}       # varName -> list of recs
        opaque_passed = {}        # varName -> list of recs
        alias_to_root = {}        # localVar -> (rootVar, sourceKind, rec)
        uncopied_escapes = {}     # rootVar -> list of escape recs
        copied_escapes = {}       # rootVar -> list of escape recs

        def resolve_non_indexed_root(expr):
            vn, is_idx = extract_arg_var_info(expr)
            if not vn or is_idx:
                return (None, None)
            if vn in pre_loop_vars:
                return (vn, None)
            if vn in alias_to_root:
                return (alias_to_root[vn][0], vn)
            return (None, None)

        def inspect_call_for_reuse(call_node, target_var=None):
            """Classify a call inside a loop for Case 2 (intra-module summary) or Case 3 (opaque)."""
            if isinstance(call_node, ast.Await):
                call_node = call_node.value
            if not isinstance(call_node, ast.Call):
                return []
            if _is_non_opaque_builtin_call(call_node, imports):
                return []
            raw = dotted_name(call_node.func) or ""
            resolved = resolve_callee(raw, imports) if raw else ""
            callee_label = resolved or raw or "<call>"
            summary = _resolve_call_summary(
                call_node, imports, module_summaries,
                current_class=current_class,
                unambiguous_methods=unambiguous_methods,
            )
            matched_returns = []

            arg_entries = []
            for idx, a in enumerate(call_node.args):
                arg_entries.append((idx, None, a))
            for kw in call_node.keywords:
                if kw.arg is not None:
                    arg_entries.append((None, kw.arg, kw.value))

            for idx, kw_name, a_expr in arg_entries:
                root_v, alias_v = resolve_non_indexed_root(a_expr)
                if not root_v:
                    continue
                if summary is not None:
                    pidx = _match_call_arg_index(summary, idx, kw_name)
                    if pidx is None:
                        continue
                    is_mut = pidx in summary["mutatedParamIndices"]
                    is_ret = pidx in summary["returnedParamIndices"]
                    if is_mut or is_ret:
                        rec = {
                            "varName": root_v,
                            "callee": callee_label,
                            "argIndex": pidx,
                            "kwName": kw_name,
                            "callLine": call_node.lineno,
                            "inLoopMutatedArg": is_mut,
                            "returnsArgAlias": is_ret,
                        }
                        if is_mut:
                            callee_mutated.setdefault(root_v, []).append(rec)
                        if is_ret:
                            matched_returns.append(("callee_return", rec))
                            if target_var:
                                alias_to_root[target_var] = (root_v, "callee_return", rec)
                else:
                    rec = {
                        "varName": root_v,
                        "callee": callee_label,
                        "argIndex": idx,
                        "kwName": kw_name,
                        "callLine": call_node.lineno,
                        "inLoopMutatedArg": False,
                        "returnsArgAlias": False,
                    }
                    opaque_passed.setdefault(root_v, []).append(rec)
                    matched_returns.append(("opaque_return", rec))
                    if target_var:
                        alias_to_root[target_var] = (root_v, "opaque_return", rec)
            return matched_returns

        def record_escape_expr(expr, line_no, escape_kind):
            if isinstance(expr, ast.Await):
                expr = expr.value
            if is_stdlib_copy_call(expr, imports):
                # Snapshot copy guards the escape; record under copied_escapes
                sub_exprs = []
                if isinstance(expr.func, ast.Attribute):
                    sub_exprs.append(expr.func.value)
                sub_exprs.extend(expr.args)
                for se in sub_exprs:
                    rv, av = resolve_non_indexed_root(se)
                    if rv:
                        copied_escapes.setdefault(rv, []).append({
                            "aliasVar": av,
                            "escapeLine": line_no,
                            "escapeKind": escape_kind,
                            "escapeCode": code_at(line_no),
                            "escapeCallCallee": dotted_name(expr.func) or "",
                        })
                return
            if isinstance(expr, ast.Call):
                # Check inline call whose return value directly escapes (e.g. frames.append(fill(s, buf)))
                inline_rets = inspect_call_for_reuse(expr, target_var=None)
                if inline_rets:
                    for _, rec in inline_rets:
                        uncopied_escapes.setdefault(rec["varName"], []).append({
                            "aliasVar": None,
                            "isDirectVar": False,
                            "isInlineCallReturn": True,
                            "escapeLine": line_no,
                            "escapeKind": escape_kind,
                            "escapeCode": code_at(line_no),
                            "escapeCallCallee": None,
                        })
                    return
                # Non-stdlib method call on a pre-loop var (e.g. frames.append(buf.clone()))
                # Record escapeCallCallee so JS analyzer can check external LUT for alloc_copy/sink_copy
                if isinstance(expr.func, ast.Attribute):
                    rv, av = resolve_non_indexed_root(expr.func.value)
                    if rv:
                        raw_c = dotted_name(expr.func) or ""
                        res_c = resolve_callee(raw_c, imports) if raw_c else ""
                        uncopied_escapes.setdefault(rv, []).append({
                            "aliasVar": av,
                            "isDirectVar": False,
                            "isInlineCallReturn": True,
                            "escapeLine": line_no,
                            "escapeKind": escape_kind,
                            "escapeCode": code_at(line_no),
                            "escapeCallCallee": res_c or raw_c or f".{expr.func.attr}",
                            "escapeCallAttr": expr.func.attr,
                        })
                return
            if isinstance(expr, (ast.Tuple, ast.List)):
                for elt in expr.elts:
                    record_escape_expr(elt, line_no, escape_kind)
                return
            rv, av = resolve_non_indexed_root(expr)
            if rv:
                uncopied_escapes.setdefault(rv, []).append({
                    "aliasVar": av,
                    "isDirectVar": av is None,
                    "isInlineCallReturn": False,
                    "escapeLine": line_no,
                    "escapeKind": escape_kind,
                    "escapeCode": code_at(line_no),
                    "escapeCallCallee": None,
                })

        def walk_loop_stmts(stmts):
            for st in stmts:
                if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    continue
                if isinstance(st, ast.Assign):
                    target_name = st.targets[0].id if len(st.targets) == 1 and isinstance(st.targets[0], ast.Name) else None
                    # Direct subscript mutation on a pre-loop var (e.g. buf[:] = src, buf[0] = v)
                    for tgt in st.targets:
                        if isinstance(tgt, ast.Subscript) and isinstance(tgt.value, ast.Name):
                            troot = tgt.value.id
                            if troot in pre_loop_vars:
                                direct_mutated.setdefault(troot, {"mutLine": st.lineno, "mutCode": code_at(st.lineno)})
                            elif troot in alias_to_root:
                                rv = alias_to_root[troot][0]
                                direct_mutated.setdefault(rv, {"mutLine": st.lineno, "mutCode": code_at(st.lineno)})
                        elif isinstance(tgt, ast.Name) and isinstance(st.value, ast.Name):
                            rv, _ = resolve_non_indexed_root(st.value)
                            if rv:
                                alias_to_root[tgt.id] = (rv, "alias", None)
                        # Retention/external store target (e.g. self.last = buf, saved[i] = buf)
                        # Exclude slice byte-copies (`buf[:] = src`) so source is not treated as reference-stored
                        if isinstance(tgt, ast.Attribute) or (isinstance(tgt, ast.Subscript) and not isinstance(tgt.slice, ast.Slice)):
                            record_escape_expr(st.value, st.lineno, "store")
                    if isinstance(st.value, ast.Call):
                        inspect_call_for_reuse(st.value, target_var=target_name)
                elif isinstance(st, ast.AnnAssign) and st.value is not None:
                    target_name = st.target.id if isinstance(st.target, ast.Name) else None
                    if isinstance(st.target, ast.Subscript) and isinstance(st.target.value, ast.Name):
                        troot = st.target.value.id
                        if troot in pre_loop_vars:
                            direct_mutated.setdefault(troot, {"mutLine": st.lineno, "mutCode": code_at(st.lineno)})
                    elif isinstance(st.target, ast.Name) and isinstance(st.value, ast.Name):
                        rv, _ = resolve_non_indexed_root(st.value)
                        if rv:
                            alias_to_root[st.target.id] = (rv, "alias", None)
                    if isinstance(st.value, ast.Call):
                        inspect_call_for_reuse(st.value, target_var=target_name)
                elif isinstance(st, ast.AugAssign):
                    if isinstance(st.target, ast.Subscript) and isinstance(st.target.value, ast.Name):
                        troot = st.target.value.id
                        if troot in pre_loop_vars:
                            direct_mutated.setdefault(troot, {"mutLine": st.lineno, "mutCode": code_at(st.lineno)})
                elif isinstance(st, ast.Expr):
                    val = st.value.value if isinstance(st.value, ast.Await) else st.value
                    if isinstance(val, (ast.Yield, ast.YieldFrom)) and val.value is not None:
                        record_escape_expr(val.value, st.lineno, "yield")
                    elif isinstance(val, ast.Call):
                        if is_retention_call_expr(val, pre_loop_collectors) or (
                            isinstance(val.func, ast.Attribute) and val.func.attr in RETENTION_METHODS
                        ):
                            for a in val.args:
                                record_escape_expr(a, st.lineno, val.func.attr)
                        else:
                            inspect_call_for_reuse(val, target_var=None)
                elif isinstance(st, ast.Return) and st.value is not None:
                    record_escape_expr(st.value, st.lineno, "return")
                elif isinstance(st, (ast.For, ast.AsyncFor, ast.While)):
                    walk_loop_stmts(st.body)
                    walk_loop_stmts(st.orelse)
                elif isinstance(st, (ast.If, ast.With, ast.AsyncWith)):
                    walk_loop_stmts(st.body)
                    if hasattr(st, "orelse"):
                        walk_loop_stmts(st.orelse)
                elif isinstance(st, ast.Try):
                    walk_loop_stmts(st.body)
                    for h in st.handlers:
                        walk_loop_stmts(h.body)
                    walk_loop_stmts(st.orelse)
                    walk_loop_stmts(st.finalbody)

        walk_loop_stmts(loop_node.body)

        candidate_vars = set(direct_mutated.keys()) | set(callee_mutated.keys()) | set(opaque_passed.keys())
        for vn in sorted(candidate_vars):
            un_list = uncopied_escapes.get(vn, [])
            cp_list = copied_escapes.get(vn, [])
            if not un_list and not cp_list:
                continue
            copied_on_escape = len(un_list) == 0 and len(cp_list) > 0
            esc = un_list[0] if un_list else cp_list[0]

            if vn in direct_mutated:
                dm = direct_mutated[vn]
                events.append({
                    "caseKind": "direct_mutation_escape",
                    "varName": vn,
                    "aliasVar": esc["aliasVar"],
                    "callee": None,
                    "argIndex": None,
                    "kwName": None,
                    "callLine": dm["mutLine"],
                    "mutCode": dm["mutCode"],
                    "inLoopMutatedArg": True,
                    "returnsArgAlias": False,
                    "escapeLine": esc["escapeLine"],
                    "escapeKind": esc["escapeKind"],
                    "escapeCode": esc["escapeCode"],
                    "escapeCallCallee": esc.get("escapeCallCallee"),
                    "escapeCallAttr": esc.get("escapeCallAttr"),
                    "copiedOnEscape": copied_on_escape,
                    "loopLine": loop_node.lineno,
                })
            elif vn in callee_mutated:
                cm = callee_mutated[vn][0]
                events.append({
                    "caseKind": "callee_mutation_escape",
                    "varName": vn,
                    "aliasVar": esc["aliasVar"],
                    "callee": cm["callee"],
                    "argIndex": cm["argIndex"],
                    "kwName": cm["kwName"],
                    "callLine": cm["callLine"],
                    "inLoopMutatedArg": True,
                    "returnsArgAlias": cm["returnsArgAlias"],
                    "escapeLine": esc["escapeLine"],
                    "escapeKind": esc["escapeKind"],
                    "escapeCode": esc["escapeCode"],
                    "escapeCallCallee": esc.get("escapeCallCallee"),
                    "escapeCallAttr": esc.get("escapeCallAttr"),
                    "copiedOnEscape": copied_on_escape,
                    "loopLine": loop_node.lineno,
                })
            elif vn in opaque_passed:
                op = opaque_passed[vn][0]
                loop_end_line = getattr(loop_node, "end_lineno", loop_node.lineno)
                v_read_lines = (var_uses.get(vn) or {}).get("readLines") or []
                live_out_after_loop = any(ln > loop_end_line for ln in v_read_lines)
                self_escapes_in_loop = any(e.get("isDirectVar") for e in un_list)
                has_copy_guard = len(cp_list) > 0
                is_mutable_buf = vn in pre_loop_mutable_buf_vars
                init_callee = pre_loop_init_callee.get(vn)
                has_concrete_reuse_signal = bool(
                    self_escapes_in_loop
                    or live_out_after_loop
                    or has_copy_guard
                    or is_mutable_buf
                )
                if not has_concrete_reuse_signal and not init_callee:
                    continue
                events.append({
                    "caseKind": "opaque_arg_reuse",
                    "varName": vn,
                    "aliasVar": esc["aliasVar"],
                    "callee": op["callee"],
                    "argIndex": op["argIndex"],
                    "kwName": op["kwName"],
                    "callLine": op["callLine"],
                    "inLoopMutatedArg": False,
                    "returnsArgAlias": False,
                    "hasConcreteReuseSignal": has_concrete_reuse_signal,
                    "isMutableBufInit": is_mutable_buf,
                    "initCallee": init_callee,
                    "opaqueLoopArgReuse": {
                        "varName": vn,
                        "argIndex": op["argIndex"],
                        "kwName": op["kwName"],
                        "callLine": op["callLine"],
                    },
                    "escapeLine": esc["escapeLine"],
                    "escapeKind": esc["escapeKind"],
                    "escapeCode": esc["escapeCode"],
                    "escapeCallCallee": esc.get("escapeCallCallee"),
                    "escapeCallAttr": esc.get("escapeCallAttr"),
                    "copiedOnEscape": copied_on_escape,
                    "loopLine": loop_node.lineno,
                })

    def find_top_loops(stmts):
        for st in stmts:
            if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if isinstance(st, (ast.For, ast.AsyncFor, ast.While)):
                inspect_loop(st)
            elif isinstance(st, (ast.If, ast.With, ast.AsyncWith)):
                find_top_loops(st.body)
                if hasattr(st, "orelse"):
                    find_top_loops(st.orelse)
            elif isinstance(st, ast.Try):
                find_top_loops(st.body)
                for h in st.handlers:
                    find_top_loops(h.body)
                find_top_loops(st.orelse)
                find_top_loops(st.finalbody)

    find_top_loops(fn_node.body)
    return events


class Scanner(ast.NodeVisitor):
    def __init__(self, lines):
        self.lines = lines
        self.imports = {}
        self.imported_libs = set()
        self.wildcard_libs = set()
        self.class_bases_all = set()
        self.functions = []
        self._func_nodes = []
        self.sites = []
        self.class_stack = []
        self.fn_stack = []
        self.loop_depth = 0
        self.in_branch_test = False
        self.with_stack = []
        self.guard_stack = []
        self.obs_call_depth = 0
        self.retention_depth = 0
        self.void_expr_call_ids = set()
        self.awaited_call_ids = set()

    def _active_guard(self):
        for g in reversed(self.guard_stack):
            if g:
                return g
        return None

    def _current_collectors(self):
        fn = self._current_fn()
        if fn and fn.get("dataflow"):
            collectors = set(fn["dataflow"].get("preLoopCollectors", []))
            spine = set(fn["dataflow"].get("spineVars", []))
            return collectors - spine
        return set()

    def _compute_site_role(self, is_obs_call=False):
        g = self._active_guard()
        if is_obs_call or self.obs_call_depth > 0:
            return "observability-guarded" if g else "observability-unguarded"
        if g:
            return "observability-guarded"
        if self.retention_depth > 0:
            return "state-retention"
        return "compute-spine"

    def _current_fn(self):
        return self.fn_stack[-1] if self.fn_stack else None

    def _current_class_bases(self):
        bases = []
        for c in self.class_stack:
            bases.extend(c["bases"])
        return bases

    def _active_contexts(self):
        fn = self._current_fn()
        ctxs = list(self.with_stack)
        if fn and fn.get("resolvedDecorators"):
            ctxs.extend(fn["resolvedDecorators"])
        return ctxs

    def _code_at(self, lineno):
        if 1 <= lineno <= len(self.lines):
            return self.lines[lineno - 1].strip()
        return ""

    def visit_Import(self, node):
        for alias in node.names:
            top = alias.name.split(".")[0]
            self.imported_libs.add(top)
            asname = alias.asname or alias.name
            self.imports[asname] = alias.name
        self.generic_visit(node)

    def visit_ImportFrom(self, node):
        mod = node.module or ""
        top = mod.split(".")[0] if mod else ""
        if top:
            self.imported_libs.add(top)
        for alias in node.names:
            if alias.name == "*":
                if top:
                    self.wildcard_libs.add(top)
                continue
            asname = alias.asname or alias.name
            full = f"{mod}.{alias.name}" if mod else alias.name
            self.imports[asname] = full
        self.generic_visit(node)

    def visit_ClassDef(self, node):
        bases = []
        for b in node.bases:
            bname = dotted_name(b) or ""
            if bname:
                resolved = resolve_callee(bname, self.imports)
                bases.append(bname)
                if resolved and resolved != bname:
                    bases.append(resolved)
                self.class_bases_all.add(bname)
                self.class_bases_all.add(bname.split(".")[-1])
                if resolved:
                    self.class_bases_all.add(resolved)
        self.class_stack.append({"name": node.name, "bases": bases})
        self.generic_visit(node)
        self.class_stack.pop()

    def _visit_func(self, node, is_async=False):
        cls_prefix = ".".join(c["name"] for c in self.class_stack)
        qualname = f"{cls_prefix}.{node.name}" if cls_prefix else node.name
        kind = "method" if self.class_stack else "func"
        raw_decs = [literal_preview(d) or "" for d in node.decorator_list]
        resolved_decs = [with_expr_name(d, self.imports) for d in node.decorator_list]
        receiver_methods = collect_func_receiver_methods(node)
        dataflow = extract_func_dataflow(node, self.imports, self.lines)
        param_summary, param_internal = build_func_param_summary(node, dataflow.get("params", []))
        fn_info = {
            "name": node.name,
            "qualname": qualname,
            "kind": kind,
            "isAsync": is_async,
            "className": cls_prefix or None,
            "classBases": self._current_class_bases(),
            "decorators": [d for d in raw_decs if d],
            "resolvedDecorators": [d for d in resolved_decs if d],
            "receiverMethods": receiver_methods,
            "dataflow": dataflow,
            "paramSummary": param_summary,
            "startLine": node.lineno,
            "endLine": getattr(node, "end_lineno", node.lineno),
        }
        self.functions.append(fn_info)
        self._func_nodes.append((node, fn_info, param_internal))
        self.fn_stack.append(fn_info)
        self.generic_visit(node)
        self.fn_stack.pop()

    def finalize_module_analysis(self):
        module_summaries = {}
        method_by_attr = {}
        for _, fn_info, _ in self._func_nodes:
            ps = fn_info.get("paramSummary")
            if not ps:
                continue
            module_summaries[fn_info["qualname"]] = ps
            if fn_info["kind"] == "func" and fn_info["name"] not in module_summaries:
                module_summaries[fn_info["name"]] = ps
            if fn_info["kind"] == "method":
                method_by_attr.setdefault(fn_info["name"], []).append(ps)
        unambiguous_methods = {
            attr: lst[0] for attr, lst in method_by_attr.items() if len(lst) == 1
        }

        # Bounded fixed-point interprocedural propagation (up to 6 passes) for multi-hop wrappers
        for _ in range(6):
            changed = False
            for _, fn_info, internal in self._func_nodes:
                ps = fn_info.get("paramSummary")
                if not ps or not internal:
                    continue
                alias_to_idx = internal["alias_to_idx"]
                mutated = internal["mutated"]
                returned = internal["returned"]
                cur_cls = fn_info.get("className")
                for call_node, target_vars, is_ret_call in internal["intra_calls"]:
                    sub_sum = _resolve_call_summary(
                        call_node, self.imports, module_summaries,
                        current_class=cur_cls,
                        unambiguous_methods=unambiguous_methods,
                    )
                    if sub_sum is None:
                        continue
                    arg_entries = [(idx, None, a) for idx, a in enumerate(call_node.args)]
                    for kw in call_node.keywords:
                        if kw.arg is not None:
                            arg_entries.append((None, kw.arg, kw.value))
                    for idx, kw_name, a_expr in arg_entries:
                        vn, is_idx = extract_arg_var_info(a_expr)
                        if not vn or is_idx or vn not in alias_to_idx:
                            continue
                        caller_pidx = alias_to_idx[vn]
                        callee_pidx = _match_call_arg_index(sub_sum, idx, kw_name)
                        if callee_pidx is None:
                            continue
                        if callee_pidx in sub_sum["mutatedParamIndices"] and caller_pidx not in mutated:
                            mutated.add(caller_pidx)
                            changed = True
                        if callee_pidx in sub_sum["returnedParamIndices"]:
                            if is_ret_call and caller_pidx not in returned:
                                returned.add(caller_pidx)
                                changed = True
                            for tv in target_vars:
                                if tv not in alias_to_idx:
                                    alias_to_idx[tv] = caller_pidx
                                    changed = True
                                if tv in internal["return_var_names"] and caller_pidx not in returned:
                                    returned.add(caller_pidx)
                                    changed = True
                                if tv in internal["mutated_var_names"] and caller_pidx not in mutated:
                                    mutated.add(caller_pidx)
                                    changed = True
                new_mut = sorted(mutated)
                new_ret = sorted(returned)
                if new_mut != ps["mutatedParamIndices"]:
                    ps["mutatedParamIndices"] = new_mut
                    changed = True
                if new_ret != ps["returnedParamIndices"]:
                    ps["returnedParamIndices"] = new_ret
                    changed = True
            if not changed:
                break

        for fn_node, fn_info, _ in self._func_nodes:
            df = fn_info.get("dataflow")
            if df is not None:
                df["loopBufferEvents"] = analyze_loop_buffer_events(
                    fn_node, fn_info, module_summaries, self.imports, self.lines,
                    unambiguous_methods=unambiguous_methods,
                )

    def visit_FunctionDef(self, node):
        self._visit_func(node, is_async=False)

    def visit_AsyncFunctionDef(self, node):
        self._visit_func(node, is_async=True)

    def _visit_with(self, node):
        pushed = []
        for it in node.items:
            name = with_expr_name(it.context_expr, self.imports)
            if name:
                self.with_stack.append(name)
                pushed.append(name)
        self.generic_visit(node)
        for _ in pushed:
            self.with_stack.pop()

    def visit_With(self, node):
        self._visit_with(node)

    def visit_AsyncWith(self, node):
        self._visit_with(node)

    def _visit_loop(self, node):
        fn = self._current_fn()
        active_guard = self._active_guard()
        if isinstance(node, (ast.For, ast.AsyncFor)):
            iter_raw = dotted_name(node.iter.func) if isinstance(node.iter, ast.Call) else dotted_name(node.iter)
            iter_resolved = resolve_callee(iter_raw, self.imports) if iter_raw else ""
            loop_var = node.target.id if isinstance(node.target, ast.Name) else None
            range_len = is_range_len_call(node.iter)
            sub_arith = range_len and has_subscript_arithmetic(node.body, loop_var)
            self.sites.append({
                "nodeType": "for_loop",
                "line": node.lineno,
                "endLine": getattr(node, "end_lineno", node.lineno),
                "func": fn["qualname"] if fn else "<module>",
                "funcName": fn["name"] if fn else "<module>",
                "classBases": fn["classBases"] if fn else [],
                "loopDepth": self.loop_depth + 1,
                "inBranch": bool(active_guard),
                "guardKind": active_guard,
                "activeContexts": self._active_contexts(),
                "rawCallee": iter_raw or "",
                "resolvedCallee": iter_resolved,
                "owner": "",
                "attr": "",
                "keywords": {},
                "posArg0": loop_var,
                "argCount": 0,
                "isRangeLen": range_len,
                "hasSubscriptArith": sub_arith,
                "code": self._code_at(node.lineno),
            })
        self.loop_depth += 1
        self.generic_visit(node)
        self.loop_depth -= 1

    def visit_For(self, node):
        self._visit_loop(node)

    def visit_AsyncFor(self, node):
        self._visit_loop(node)

    def visit_While(self, node):
        fn = self._current_fn()
        active_guard = self._active_guard()
        self.sites.append({
            "nodeType": "while_loop",
            "line": node.lineno,
            "endLine": getattr(node, "end_lineno", node.lineno),
            "func": fn["qualname"] if fn else "<module>",
            "funcName": fn["name"] if fn else "<module>",
            "classBases": fn["classBases"] if fn else [],
            "loopDepth": self.loop_depth + 1,
            "inBranch": bool(active_guard),
            "guardKind": active_guard,
            "activeContexts": self._active_contexts(),
            "rawCallee": "",
            "resolvedCallee": "",
            "owner": "",
            "attr": "",
            "keywords": {},
            "posArg0": None,
            "argCount": 0,
            "code": self._code_at(node.lineno),
        })
        prev_branch = self.in_branch_test
        self.in_branch_test = True
        self.visit(node.test)
        self.in_branch_test = prev_branch
        self.loop_depth += 1
        for stmt in node.body:
            self.visit(stmt)
        for stmt in node.orelse:
            self.visit(stmt)
        self.loop_depth -= 1

    def _visit_comp(self, node):
        fn = self._current_fn()
        active_guard = self._active_guard()
        self.sites.append({
            "nodeType": "comprehension",
            "line": node.lineno,
            "endLine": getattr(node, "end_lineno", node.lineno),
            "func": fn["qualname"] if fn else "<module>",
            "funcName": fn["name"] if fn else "<module>",
            "classBases": fn["classBases"] if fn else [],
            "loopDepth": self.loop_depth + 1,
            "inBranch": bool(active_guard),
            "guardKind": active_guard,
            "activeContexts": self._active_contexts(),
            "rawCallee": "",
            "resolvedCallee": "",
            "owner": "",
            "attr": "",
            "keywords": {},
            "posArg0": None,
            "argCount": 0,
            "code": self._code_at(node.lineno),
        })
        # Outermost generator's iter expression executes ONCE before the comprehension loop begins
        if node.generators:
            self.visit(node.generators[0].iter)
        self.loop_depth += 1
        for i, gen in enumerate(node.generators):
            self.visit(gen.target)
            if i > 0:
                self.visit(gen.iter)
            for cond in gen.ifs:
                self.visit(cond)
        if isinstance(node, ast.DictComp):
            self.visit(node.key)
            self.visit(node.value)
        else:
            self.visit(node.elt)
        self.loop_depth -= 1

    def visit_ListComp(self, node):
        self._visit_comp(node)

    def visit_DictComp(self, node):
        self._visit_comp(node)

    def visit_SetComp(self, node):
        self._visit_comp(node)

    def visit_GeneratorExp(self, node):
        self._visit_comp(node)

    def visit_If(self, node):
        prev_branch = self.in_branch_test
        self.in_branch_test = True
        self.visit(node.test)
        self.in_branch_test = prev_branch
        ig = classify_if_guard(node)
        self.guard_stack.append(ig)
        for stmt in node.body:
            self.visit(stmt)
        self.guard_stack.pop()
        for stmt in node.orelse:
            self.visit(stmt)

    def visit_Assign(self, node):
        collectors = self._current_collectors()
        fn = self._current_fn()
        params = fn["dataflow"].get("params", []) if fn and fn.get("dataflow") else []
        is_ret = any(is_retention_target_expr(t, collectors, params) for t in node.targets)
        for t in node.targets:
            self.visit(t)
        if is_ret:
            self.retention_depth += 1
        self.visit(node.value)
        if is_ret:
            self.retention_depth -= 1

    def visit_AnnAssign(self, node):
        collectors = self._current_collectors()
        fn = self._current_fn()
        params = fn["dataflow"].get("params", []) if fn and fn.get("dataflow") else []
        is_ret = is_retention_target_expr(node.target, collectors, params)
        self.visit(node.target)
        if node.annotation is not None:
            self.visit(node.annotation)
        if node.value is not None:
            if is_ret:
                self.retention_depth += 1
            self.visit(node.value)
            if is_ret:
                self.retention_depth -= 1

    def visit_AugAssign(self, node):
        if self.loop_depth >= 1:
            fn = self._current_fn()
            rhs_name = dotted_name(node.value) or ""
            lhs_name = dotted_name(node.target) or ""
            self.sites.append({
                "nodeType": "aug_assign",
                "line": node.lineno,
                "endLine": getattr(node, "end_lineno", node.lineno),
                "func": fn["qualname"] if fn else "<module>",
                "funcName": fn["name"] if fn else "<module>",
                "classBases": fn["classBases"] if fn else [],
                "loopDepth": self.loop_depth,
                "inBranch": self.in_branch_test,
                "activeContexts": self._active_contexts(),
                "rawCallee": lhs_name,
                "resolvedCallee": lhs_name,
                "owner": lhs_name,
                "attr": aug_op_name(node.op),
                "keywords": {},
                "posArg0": rhs_name or None,
                "argCount": 1 if rhs_name else 0,
                "code": self._code_at(node.lineno),
            })
        self.generic_visit(node)

    def visit_Expr(self, node):
        val = node.value.value if isinstance(node.value, ast.Await) else node.value
        if isinstance(val, ast.Call):
            self.void_expr_call_ids.add(id(val))
        self.generic_visit(node)

    def visit_Assert(self, node):
        self.obs_call_depth += 1
        self.visit(node.test)
        if node.msg is not None:
            self.visit(node.msg)
        self.obs_call_depth -= 1

    def visit_Await(self, node):
        if isinstance(node.value, ast.Call):
            self.awaited_call_ids.add(id(node.value))
        self.generic_visit(node)

    def visit_Call(self, node):
        fn = self._current_fn()
        raw = dotted_name(node.func) or ""
        attr = node.func.attr if isinstance(node.func, ast.Attribute) else ""
        owner = dotted_name(node.func.value) if isinstance(node.func, ast.Attribute) else (raw if not attr else "")
        resolved = resolve_callee(raw, self.imports) if raw else (f".{attr}" if attr else "")
        kwargs = {}
        for kw in node.keywords:
            if kw.arg:
                kwargs[kw.arg] = literal_preview(kw.value)
        pos0 = literal_preview(node.args[0]) if node.args else None
        is_void_expr = id(node) in self.void_expr_call_ids
        is_obs = is_observability_call(raw, resolved, owner, attr, is_void_expr=is_void_expr)
        in_obs_arg = self.obs_call_depth > 0
        is_ret_call = (not is_obs) and is_retention_call_expr(node, self._current_collectors())
        guard_kind = self._active_guard()
        role = self._compute_site_role(is_obs_call=is_obs)
        if is_ret_call and role == "compute-spine":
            role = "state-retention"
        self.sites.append({
            "nodeType": "call",
            "line": node.lineno,
            "endLine": getattr(node, "end_lineno", node.lineno),
            "func": fn["qualname"] if fn else "<module>",
            "funcName": fn["name"] if fn else "<module>",
            "inAsyncFunc": bool(fn["isAsync"]) if fn else False,
            "isAwaited": id(node) in self.awaited_call_ids,
            "classBases": fn["classBases"] if fn else [],
            "loopDepth": self.loop_depth,
            "inBranch": self.in_branch_test,
            "guardKind": guard_kind,
            "isObservabilityCall": is_obs,
            "inObservabilityArg": in_obs_arg,
            "writesRetentionState": bool(is_ret_call or self.retention_depth > 0),
            "dataflowRole": role,
            "activeContexts": self._active_contexts(),
            "rawCallee": raw or (f".{attr}" if attr else ""),
            "resolvedCallee": resolved,
            "owner": owner or "",
            "attr": attr,
            "keywords": kwargs,
            "posArg0": pos0,
            "argCount": len(node.args),
            "code": self._code_at(node.lineno),
        })
        self.visit(node.func)
        if is_obs:
            self.obs_call_depth += 1
        elif is_ret_call:
            self.retention_depth += 1
        for a in node.args:
            self.visit(a)
        for kw in node.keywords:
            self.visit(kw.value)
        if is_obs:
            self.obs_call_depth -= 1
        elif is_ret_call:
            self.retention_depth -= 1

    def visit_Subscript(self, node):
        fn = self._current_fn()
        sl = node.slice
        val_name = dotted_name(node.value) or ""
        val_attr = node.value.attr if isinstance(node.value, ast.Attribute) else ""
        # Boolean mask slice: comparison (x[x > 0]), BoolOp (x[a and b]), or bitwise/logical invert (x[~mask])
        # Never matches negative integer index x[-1] (UnaryOp with USub)
        is_compare_mask = isinstance(sl, (ast.Compare, ast.BoolOp)) or (
            isinstance(sl, ast.UnaryOp) and isinstance(sl.op, (ast.Invert, ast.Not))
        )
        if is_compare_mask or (val_attr and self.loop_depth >= 1):
            self.sites.append({
                "nodeType": "subscript",
                "line": node.lineno,
                "endLine": getattr(node, "end_lineno", node.lineno),
                "func": fn["qualname"] if fn else "<module>",
                "funcName": fn["name"] if fn else "<module>",
                "classBases": fn["classBases"] if fn else [],
                "loopDepth": self.loop_depth,
                "inBranch": self.in_branch_test,
                "activeContexts": self._active_contexts(),
                "rawCallee": val_name,
                "resolvedCallee": resolve_callee(val_name, self.imports) if val_name else "",
                "owner": val_name,
                "attr": val_attr,
                "sliceKind": "compare_mask" if is_compare_mask else "index",
                "keywords": {},
                "posArg0": None,
                "argCount": 0,
                "code": self._code_at(node.lineno),
            })
        self.generic_visit(node)


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if len(sys.argv) < 2:
        sys.stderr.write("Usage: py_ast_scan.py <source.py>\n")
        sys.exit(2)
    src_path = sys.argv[1]
    with open(src_path, "r", encoding="utf-8-sig") as f:
        text = f.read()
    lines = text.splitlines()
    try:
        tree = ast.parse(text, filename=src_path)
    except SyntaxError as e:
        print(json.dumps({
            "ok": False,
            "error": f"Python SyntaxError at line {e.lineno}: {e.msg}",
            "parser": "python-ast",
            "pythonVersion": ".".join(map(str, sys.version_info[:3])),
        }))
        sys.exit(0)
    scanner = Scanner(lines)
    scanner.visit(tree)
    scanner.finalize_module_analysis()
    print(json.dumps({
        "ok": True,
        "parser": "python-ast",
        "pythonVersion": ".".join(map(str, sys.version_info[:3])),
        "lineCount": len(lines),
        "imports": scanner.imports,
        "importedLibs": sorted(scanner.imported_libs),
        "wildcardLibs": sorted(scanner.wildcard_libs),
        "classBases": sorted(scanner.class_bases_all),
        "functions": scanner.functions,
        "sites": scanner.sites,
    }))


if __name__ == "__main__":
    main()
