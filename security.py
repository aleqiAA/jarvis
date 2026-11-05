"""Jarvis security: AST sandbox, path jail, and shared column/state helpers."""
import os
import re
import ast
import math
import difflib
import unicodedata
import builtins as _bi

import numpy as np
import pandas as pd

from state import BASE_DIR, EXTRA_ROOTS, S

# ---------------------------------------------------------------- sandbox
_FORBIDDEN_NAMES = {
    "eval", "exec", "compile", "open", "__import__", "input", "getattr", "setattr", "delattr",
    "globals", "locals", "vars", "breakpoint", "help", "exit", "quit", "memoryview", "type",
    "os", "sys", "subprocess", "shutil", "socket", "importlib", "builtins", "pathlib", "requests"}
_FORBIDDEN_ATTRS = {
    "system", "popen", "remove", "unlink", "rmdir", "rmtree", "rename", "mkdir", "makedirs", "open",
    "eval", "exec", "read_csv", "read_excel", "read_pickle", "read_json", "read_sql", "read_parquet",
    "read_html", "read_clipboard", "read_feather", "read_table", "read_fwf", "read_hdf", "read_xml",
    "to_csv", "to_excel", "to_pickle", "to_json", "to_sql", "to_parquet", "to_html", "to_clipboard",
    "to_feather", "to_hdf", "to_xml", "to_latex", "save", "savetxt", "savez", "load", "loadtxt",
    "fromfile", "tofile", "urlopen", "get", "post"}
_SAFE_BUILTINS = {n: getattr(_bi, n) for n in (
    "abs", "all", "any", "bool", "dict", "divmod", "enumerate", "filter", "float", "int", "isinstance",
    "len", "list", "map", "max", "min", "pow", "print", "range", "reversed", "round", "set", "slice",
    "sorted", "str", "sum", "tuple", "zip", "repr")}


class _Guard(ast.NodeVisitor):
    def __init__(self, savefig_path=None):
        self.problems = []
        self.savefig_path = savefig_path

    def bad(self, msg):
        if msg not in self.problems:
            self.problems.append(msg)

    def visit_Import(self, node):
        self.bad("imports are not allowed")

    visit_ImportFrom = visit_Import

    def visit_Global(self, node):
        self.bad("global/nonlocal statements are not allowed")

    visit_Nonlocal = visit_Global

    def visit_Name(self, node):
        if node.id in _FORBIDDEN_NAMES or node.id.startswith("__"):
            self.bad(f"use of '{node.id}' is not allowed")

    def visit_Attribute(self, node):
        if node.attr.startswith("__"):
            self.bad(f"access to '{node.attr}' is not allowed")
        elif node.attr in _FORBIDDEN_ATTRS:
            self.bad(f"'.{node.attr}' (file, shell or network access) is not allowed")
        elif node.attr == "savefig":
            ok = (self.savefig_path is not None and isinstance(getattr(node, "_call_arg0", None), str)
                  and os.path.normcase(os.path.normpath(node._call_arg0)) ==
                  os.path.normcase(os.path.normpath(self.savefig_path)))
            if not ok:
                self.bad("saving files is only allowed to Jarvis's own chart path")
        self.generic_visit(node)

    def visit_Call(self, node):
        if isinstance(node.func, ast.Attribute) and node.func.attr == "savefig":
            arg = node.args[0] if node.args else None
            node.func._call_arg0 = arg.value if isinstance(arg, ast.Constant) and isinstance(arg.value, str) else None
        self.generic_visit(node)


def safe_code(code, savefig_path=None):
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return False, [f"syntax error: {e.msg}"]
    guard = _Guard(savefig_path)
    guard.visit(tree)
    return (not guard.problems), guard.problems


def run_sandboxed(code, namespace):
    ns = dict(namespace)
    ns["__builtins__"] = dict(_SAFE_BUILTINS)
    exec(code, ns)
    return ns


# ---------------------------------------------------------------- path jail
def clean_input_path(path):
    return path.replace("<", "").replace(">", "").strip(" '\"")


class PathJailError(PermissionError):
    pass


def _inside(path, root):
    p = os.path.normcase(os.path.realpath(path))
    r = os.path.normcase(os.path.realpath(root))
    try:
        return os.path.commonpath([p, r]) == r
    except ValueError:
        return False


def resolve(path):
    p = clean_input_path(path)
    if "\x00" in p:
        raise PathJailError("invalid file name")
    full = os.path.normpath(p if os.path.isabs(p) else os.path.join(BASE_DIR, p))
    roots = [BASE_DIR] + EXTRA_ROOTS
    if not any(_inside(full, r) for r in roots):
        raise PathJailError(
            f"'{full}' is outside Jarvis's allowed folder(s): {', '.join(roots)}. "
            f"Copy the file into {BASE_DIR}, or set JARVIS_EXTRA_ROOTS to another folder.")
    return full


def safe_exists(path):
    try:
        return os.path.exists(resolve(path))
    except (PathJailError, OSError, ValueError):
        return False


# ---------------------------------------------------------------- shared helpers
def norm(s):
    t = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "_", t.lower()).strip("_")


def is_num(s):
    return pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)


def _is_text(s):
    return s.dtype == object or pd.api.types.is_string_dtype(s)


def is_id_col(name):
    return bool(re.search(r"(^|[_\s])id$|^id([_\s]|$)", str(name).lower()))


def find_col(name, cols=None):
    cols = list(S.df.columns if cols is None else cols)
    n = norm(name)
    if not n:
        return None
    for c in cols:
        if norm(c) == n:
            return c
    for c in cols:
        if norm(c).rstrip("s") == n.rstrip("s"):
            return c
    cand = [c for c in cols if n in norm(c) or norm(c) in n]
    if len(cand) == 1:
        return cand[0]
    m = difflib.get_close_matches(n, [norm(c) for c in cols], n=1, cutoff=0.8)
    if m:
        return next(c for c in cols if norm(c) == m[0])
    return None


def need_df():
    from cleaning import to_numeric_cols
    if S.df is None:
        print("❌ No dataset loaded. Use: load <file> or dclean <file>")
        return False
    if not S.df.attrs.get("typed"):
        S.df = to_numeric_cols(S.df)
        S.df.attrs["typed"] = True
    return True


def snap():
    if S.df is not None:
        S.history.append(S.df.copy())
        del S.history[:-10]


def _derived(d, c):
    return bool(re.search(r"_(min|max)$", c)) and _base(c) + "_mid" in d.columns


def _base(c):
    return re.sub(r"_(min|max|mid)$", "", c)
