#!/usr/bin/env python3
"""
mousetrap · Zero-Dependency Cross-Platform Python AST Scanner
Uses Python's built-in `ast` module to extract import aliases, wildcard imports,
class inheritance, function/method spans, no_grad/inference_mode context,
loop depths, call sites, boolean-mask subscripts, scalar index loops,
and data-dependent branch conditions as JSON.
Works identically on Windows, Linux, and macOS (UTF-8 enforced).
"""
import ast
import json
import sys


TORCH_MODULE_BASES = {
    "Module",
    "LightningModule",
    "PreTrainedModel",
    "ModelMixin",
    "ScriptModule",
}

NO_GRAD_NAMES = {
    "no_grad",
    "inference_mode",
    "torch.no_grad",
    "torch.inference_mode",
    "torch.autograd.no_grad",
}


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


def is_no_grad_expr(expr, imports):
    if isinstance(expr, ast.Call):
        raw = dotted_name(expr.func) or ""
        resolved = resolve_callee(raw, imports)
        if raw in NO_GRAD_NAMES or resolved in NO_GRAD_NAMES:
            return True
        if raw.endswith(".no_grad") or raw.endswith(".inference_mode"):
            return True
        if resolved.endswith("set_grad_enabled") and expr.args:
            if isinstance(expr.args[0], ast.Constant) and expr.args[0].value is False:
                return True
        return False
    raw = dotted_name(expr) or ""
    resolved = resolve_callee(raw, imports)
    return raw in NO_GRAD_NAMES or resolved in NO_GRAD_NAMES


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
    found_arith_sub = False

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
                    found_arith_sub = True
                    break
            elif isinstance(child, ast.BinOp) and isinstance(child.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Pow)):
                if uses_loop_var_subscript(child.left) or uses_loop_var_subscript(child.right):
                    found_arith_sub = True
                    break
        if found_arith_sub:
            break
    return found_arith_sub


class Scanner(ast.NodeVisitor):
    def __init__(self, lines):
        self.lines = lines
        self.imports = {}
        self.imported_libs = set()
        self.wildcard_libs = set()
        self.has_torch_module_class = False
        self.functions = []
        self.sites = []
        self.class_stack = []
        self.fn_stack = []
        self.loop_depth = 0
        self.in_branch_test = False
        self.no_grad_depth = 0

    def _current_fn(self):
        return self.fn_stack[-1] if self.fn_stack else None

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
        is_ml_module = False
        for b in node.bases:
            bname = dotted_name(b) or ""
            if bname:
                bases.append(bname)
                tail = bname.split(".")[-1]
                if tail in TORCH_MODULE_BASES:
                    is_ml_module = True
                    self.has_torch_module_class = True
        self.class_stack.append({"name": node.name, "bases": bases, "isMlModule": is_ml_module})
        self.generic_visit(node)
        self.class_stack.pop()

    def _analyze_fn_patterns(self, node, fn_info, has_no_grad_decorator):
        """Detect AST-exact beginner PyTorch traps inside a single function body:
        1. `model.eval()` followed by a loop calling `model(...)` without `no_grad`/`inference_mode`.
        2. `<loss>.backward()` in same function + loop accumulating `<loss>` (`+= loss` or `.append(loss)`) without `.detach()`/`.item()`.
        """
        eval_models = set()
        eval_line = None
        backward_vars = set()

        for child in ast.walk(node):
            if isinstance(child, ast.Call) and isinstance(child.func, ast.Attribute):
                if child.func.attr == "eval" and len(child.args) == 0:
                    owner = dotted_name(child.func.value)
                    if owner:
                        eval_models.add(owner)
                        if eval_line is None:
                            eval_line = child.lineno
                elif child.func.attr == "backward":
                    owner = dotted_name(child.func.value)
                    if owner:
                        backward_vars.add(owner)

        if not eval_models and not backward_vars:
            return

        # Walk statements tracking with-no_grad depth and loop depth locally
        def walk_block(stmts, l_depth, ng_depth):
            for st in stmts:
                if isinstance(st, (ast.With, ast.AsyncWith)):
                    enters_ng = any(is_no_grad_expr(it.context_expr, self.imports) for it in st.items)
                    walk_block(st.body, l_depth, ng_depth + (1 if enters_ng else 0))
                elif isinstance(st, (ast.For, ast.AsyncFor, ast.While)):
                    walk_block(st.body, l_depth + 1, ng_depth)
                    walk_block(st.orelse, l_depth, ng_depth)
                elif isinstance(st, ast.If):
                    walk_block(st.body, l_depth, ng_depth)
                    walk_block(st.orelse, l_depth, ng_depth)
                elif isinstance(st, ast.Try):
                    walk_block(st.body, l_depth, ng_depth)
                    for h in st.handlers:
                        walk_block(h.body, l_depth, ng_depth)
                    walk_block(st.orelse, l_depth, ng_depth)
                    walk_block(st.finalbody, l_depth, ng_depth)
                else:
                    if l_depth >= 1 and ng_depth == 0 and eval_models and not backward_vars:
                        for sub in ast.walk(st):
                            if isinstance(sub, ast.Call):
                                callee = dotted_name(sub.func) or ""
                                if callee in eval_models:
                                    self.sites.append({
                                        "nodeType": "eval_without_nograd",
                                        "line": sub.lineno,
                                        "endLine": getattr(sub, "end_lineno", sub.lineno),
                                        "func": fn_info["qualname"],
                                        "inForward": bool(fn_info["isForward"]),
                                        "loopDepth": l_depth,
                                        "inBranch": False,
                                        "inNoGrad": False,
                                        "rawCallee": f"{callee}()",
                                        "resolvedCallee": f"torch.eval_no_grad.{callee}",
                                        "attr": "eval_without_nograd",
                                        "keywords": {},
                                        "posArg0": None,
                                        "argCount": len(sub.args),
                                        "code": self._code_at(sub.lineno),
                                    })
                                    break
                    if l_depth >= 1 and backward_vars:
                        if isinstance(st, ast.AugAssign) and isinstance(st.op, ast.Add):
                            rhs = dotted_name(st.value)
                            if rhs in backward_vars:
                                self.sites.append({
                                    "nodeType": "grad_graph_retention",
                                    "line": st.lineno,
                                    "endLine": getattr(st, "end_lineno", st.lineno),
                                    "func": fn_info["qualname"],
                                    "inForward": bool(fn_info["isForward"]),
                                    "loopDepth": l_depth,
                                    "inBranch": False,
                                    "inNoGrad": ng_depth > 0,
                                    "rawCallee": f"+= {rhs}",
                                    "resolvedCallee": f"torch.autograd.retain.{rhs}",
                                    "attr": "grad_graph_retention",
                                    "keywords": {},
                                    "posArg0": rhs,
                                    "argCount": 1,
                                    "code": self._code_at(st.lineno),
                                })
                        for sub in ast.walk(st):
                            if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute) and sub.func.attr == "append" and len(sub.args) == 1:
                                arg_name = dotted_name(sub.args[0])
                                if arg_name in backward_vars:
                                    self.sites.append({
                                        "nodeType": "grad_graph_retention",
                                        "line": sub.lineno,
                                        "endLine": getattr(sub, "end_lineno", sub.lineno),
                                        "func": fn_info["qualname"],
                                        "inForward": bool(fn_info["isForward"]),
                                        "loopDepth": l_depth,
                                        "inBranch": False,
                                        "inNoGrad": ng_depth > 0,
                                        "rawCallee": f".append({arg_name})",
                                        "resolvedCallee": f"torch.autograd.retain.{arg_name}",
                                        "attr": "grad_graph_retention",
                                        "keywords": {},
                                        "posArg0": arg_name,
                                        "argCount": 1,
                                        "code": self._code_at(sub.lineno),
                                    })

        walk_block(node.body, 0, 1 if has_no_grad_decorator else 0)

    def _visit_func(self, node, is_async=False):
        cls_prefix = ".".join(c["name"] for c in self.class_stack)
        qualname = f"{cls_prefix}.{node.name}" if cls_prefix else node.name
        kind = "method" if self.class_stack else "func"
        decorators = [literal_preview(d) or "" for d in node.decorator_list]
        has_ng_dec = any(is_no_grad_expr(d, self.imports) for d in node.decorator_list)
        in_ml_class = any(c["isMlModule"] for c in self.class_stack)
        # Only treat `forward` (or `__call__` on an nn.Module/ML subclass) as PyTorch forward pass
        is_forward = (node.name == "forward") or (node.name == "__call__" and in_ml_class)
        fn_info = {
            "name": node.name,
            "qualname": qualname,
            "kind": kind,
            "isAsync": is_async,
            "isForward": is_forward,
            "decorators": [d for d in decorators if d],
            "startLine": node.lineno,
            "endLine": getattr(node, "end_lineno", node.lineno),
        }
        self.functions.append(fn_info)
        self.fn_stack.append(fn_info)
        if has_ng_dec:
            self.no_grad_depth += 1
        self._analyze_fn_patterns(node, fn_info, has_ng_dec)
        self.generic_visit(node)
        if has_ng_dec:
            self.no_grad_depth -= 1
        self.fn_stack.pop()

    def visit_FunctionDef(self, node):
        self._visit_func(node, is_async=False)

    def visit_AsyncFunctionDef(self, node):
        self._visit_func(node, is_async=True)

    def _visit_with(self, node):
        enters_ng = any(is_no_grad_expr(it.context_expr, self.imports) for it in node.items)
        if enters_ng:
            self.no_grad_depth += 1
        self.generic_visit(node)
        if enters_ng:
            self.no_grad_depth -= 1

    def visit_With(self, node):
        self._visit_with(node)

    def visit_AsyncWith(self, node):
        self._visit_with(node)

    def _visit_loop(self, node):
        fn = self._current_fn()
        if isinstance(node, (ast.For, ast.AsyncFor)):
            iter_raw = dotted_name(node.iter.func) if isinstance(node.iter, ast.Call) else dotted_name(node.iter)
            iter_resolved = resolve_callee(iter_raw, self.imports) if iter_raw else ""
            self.sites.append({
                "nodeType": "for_loop",
                "line": node.lineno,
                "endLine": getattr(node, "end_lineno", node.lineno),
                "func": fn["qualname"] if fn else "<module>",
                "inForward": bool(fn["isForward"]) if fn else False,
                "loopDepth": self.loop_depth + 1,
                "inBranch": False,
                "inNoGrad": self.no_grad_depth > 0,
                "rawCallee": iter_raw or "",
                "resolvedCallee": iter_resolved,
                "attr": "",
                "keywords": {},
                "posArg0": None,
                "argCount": 0,
                "code": self._code_at(node.lineno),
            })
            loop_var = node.target.id if isinstance(node.target, ast.Name) else None
            if is_range_len_call(node.iter) and has_subscript_arithmetic(node.body, loop_var):
                self.sites.append({
                    "nodeType": "scalar_index_loop",
                    "line": node.lineno,
                    "endLine": getattr(node, "end_lineno", node.lineno),
                    "func": fn["qualname"] if fn else "<module>",
                    "inForward": bool(fn["isForward"]) if fn else False,
                    "loopDepth": self.loop_depth + 1,
                    "inBranch": False,
                    "inNoGrad": self.no_grad_depth > 0,
                    "rawCallee": "range(len(...))",
                    "resolvedCallee": "python.scalar_index_loop",
                    "attr": "scalar_index_loop",
                    "keywords": {},
                    "posArg0": loop_var,
                    "argCount": 1,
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
        for stmt in node.body:
            self.visit(stmt)
        for stmt in node.orelse:
            self.visit(stmt)

    def visit_Call(self, node):
        fn = self._current_fn()
        raw = dotted_name(node.func) or ""
        attr = node.func.attr if isinstance(node.func, ast.Attribute) else ""
        resolved = resolve_callee(raw, self.imports) if raw else (f".{attr}" if attr else "")
        kwargs = {}
        for kw in node.keywords:
            if kw.arg:
                kwargs[kw.arg] = literal_preview(kw.value)
        pos0 = literal_preview(node.args[0]) if node.args else None
        self.sites.append({
            "nodeType": "call",
            "line": node.lineno,
            "endLine": getattr(node, "end_lineno", node.lineno),
            "func": fn["qualname"] if fn else "<module>",
            "inForward": bool(fn["isForward"]) if fn else False,
            "loopDepth": self.loop_depth,
            "inBranch": self.in_branch_test,
            "inNoGrad": self.no_grad_depth > 0,
            "rawCallee": raw or (f".{attr}" if attr else ""),
            "resolvedCallee": resolved,
            "attr": attr,
            "keywords": kwargs,
            "posArg0": pos0,
            "argCount": len(node.args),
            "code": self._code_at(node.lineno),
        })
        self.generic_visit(node)

    def visit_Subscript(self, node):
        fn = self._current_fn()
        sl = node.slice
        # Flag boolean-mask indexing (x[x > 0], x[~mask], x[a & b]) — NEVER negative integer index x[-1]!
        val_name = dotted_name(node.value) or ""
        is_compare_mask = isinstance(sl, (ast.Compare, ast.BoolOp)) or (
            isinstance(sl, ast.UnaryOp) and isinstance(sl.op, (ast.Invert, ast.Not))
        )
        is_pandas_idx = val_name.endswith(".iloc") or val_name.endswith(".loc") or val_name.endswith(".iat") or val_name.endswith(".at")
        if is_compare_mask or (is_pandas_idx and self.loop_depth >= 1):
            self.sites.append({
                "nodeType": "subscript",
                "line": node.lineno,
                "endLine": getattr(node, "end_lineno", node.lineno),
                "func": fn["qualname"] if fn else "<module>",
                "inForward": bool(fn["isForward"]) if fn else False,
                "loopDepth": self.loop_depth,
                "inBranch": self.in_branch_test,
                "inNoGrad": self.no_grad_depth > 0,
                "rawCallee": val_name,
                "resolvedCallee": resolve_callee(val_name, self.imports) if val_name else "",
                "attr": "compare_mask" if is_compare_mask else val_name.split(".")[-1],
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
    print(json.dumps({
        "ok": True,
        "parser": "python-ast",
        "pythonVersion": ".".join(map(str, sys.version_info[:3])),
        "lineCount": len(lines),
        "imports": scanner.imports,
        "importedLibs": sorted(scanner.imported_libs),
        "wildcardLibs": sorted(scanner.wildcard_libs),
        "hasTorchModuleClass": scanner.has_torch_module_class,
        "functions": scanner.functions,
        "sites": scanner.sites,
    }))


if __name__ == "__main__":
    main()
