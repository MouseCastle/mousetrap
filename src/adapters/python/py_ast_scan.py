#!/usr/bin/env python3
"""
mousetrap · Zero-Dependency Cross-Platform Python AST Scanner
Uses Python's built-in `ast` module to extract import aliases, function/method spans,
loop depths, call sites, subscript masks, and data-dependent branch conditions as JSON.
Works identically on Windows, Linux, and macOS (UTF-8 enforced).
"""
import ast
import json
import sys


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


class Scanner(ast.NodeVisitor):
    def __init__(self, lines):
        self.lines = lines
        self.imports = {}
        self.imported_libs = set()
        self.functions = []
        self.sites = []
        self.class_stack = []
        self.fn_stack = []
        self.loop_depth = 0
        self.in_branch_test = False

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
        if mod:
            self.imported_libs.add(mod.split(".")[0])
        for alias in node.names:
            if alias.name == "*":
                continue
            asname = alias.asname or alias.name
            full = f"{mod}.{alias.name}" if mod else alias.name
            self.imports[asname] = full
        self.generic_visit(node)

    def visit_ClassDef(self, node):
        self.class_stack.append(node.name)
        self.generic_visit(node)
        self.class_stack.pop()

    def _visit_func(self, node, is_async=False):
        cls_prefix = ".".join(self.class_stack)
        qualname = f"{cls_prefix}.{node.name}" if cls_prefix else node.name
        kind = "method" if self.class_stack else "func"
        decorators = [literal_preview(d) or "" for d in node.decorator_list]
        is_forward = node.name in ("forward", "__call__")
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
        self.generic_visit(node)
        self.fn_stack.pop()

    def visit_FunctionDef(self, node):
        self._visit_func(node, is_async=False)

    def visit_AsyncFunctionDef(self, node):
        self._visit_func(node, is_async=True)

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
                "rawCallee": iter_raw or "",
                "resolvedCallee": iter_resolved,
                "attr": "",
                "keywords": {},
                "posArg0": None,
                "argCount": 0,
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

    def visit_ListComp(self, node):
        self.loop_depth += 1
        self.generic_visit(node)
        self.loop_depth -= 1

    def visit_DictComp(self, node):
        self.loop_depth += 1
        self.generic_visit(node)
        self.loop_depth -= 1

    def visit_SetComp(self, node):
        self.loop_depth += 1
        self.generic_visit(node)
        self.loop_depth -= 1

    def visit_GeneratorExp(self, node):
        self.loop_depth += 1
        self.generic_visit(node)
        self.loop_depth -= 1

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
        # Flag boolean-mask indexing (e.g. x[x > 0], x[mask]) or pandas iloc/loc inside loops
        val_name = dotted_name(node.value) or ""
        is_compare_mask = isinstance(sl, (ast.Compare, ast.BoolOp, ast.UnaryOp))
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
        "functions": scanner.functions,
        "sites": scanner.sites,
    }))


if __name__ == "__main__":
    main()
