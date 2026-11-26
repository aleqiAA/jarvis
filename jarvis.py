"""Jarvis v3: a local data-analyst assistant (pandas + DuckDB + Ollama).

Load / clean / profile / visualise / analyse messy CSV and Excel files.
Run `help` inside Jarvis for the command list.
"""
import os
import re
import io
import ast
import csv
import json
import gzip
import math
import difflib
import textwrap
import functools
import warnings
import unicodedata
import sys
from collections import Counter
from dataclasses import dataclass, field
from typing import List, Optional

import requests

# Force UTF-8 output on Windows to avoid emoji encoding errors
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # save plots to file, never open a window
import matplotlib.pyplot as plt
from bs4 import BeautifulSoup
from markdownify import markdownify as md

try:  # optional: gives p-values in insights
    from scipy import stats as _st
except Exception:  # pragma: no cover
    _st = None

# ---------------------------------------------------------------- config
BASE_DIR = os.environ.get("JARVIS_HOME", "C:\\Jarvis")
EXTRA_ROOTS = [p for p in os.environ.get("JARVIS_EXTRA_ROOTS", "").split(os.pathsep) if p]
OUT_DIR = os.path.join(BASE_DIR, "output")
OLLAMA = "http://localhost:11434/api/chat"
CODE_MODEL = "qwen2.5-coder:3b"
TALK_MODEL = CODE_MODEL
TEXT_EXTS = (".md", ".txt", ".log")
ENCODINGS = ("utf-8-sig", "utf-8", "cp1252", "latin-1")

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)
csv.field_size_limit(10 ** 7)

# ---------------------------------------------------------------- state
@dataclass
class JarvisState:
    """Everything Jarvis remembers between commands (replaces module-level globals)."""
    df: Optional[pd.DataFrame] = None                       # current dataset
    last: Optional[pd.DataFrame] = None                     # last query result
    history: List[pd.DataFrame] = field(default_factory=list)  # undo snapshots (newest last)
    skip_rows: Optional[int] = None                         # None = auto-detect header row
    sheet_name: Optional[str] = None                        # None = first Excel sheet
    chart_mode: str = "both"                                # interactive | png | both


S = JarvisState()


# ================================================================ basic helpers
def chat(model, system, user):
    try:
        r = requests.post(OLLAMA, timeout=300, json={
            "model": model, "stream": False, "keep_alive": "30m",
            "options": {"temperature": 0, "num_ctx": 4096, "num_predict": 500},
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
        })
        r.raise_for_status()
        return r.json()["message"]["content"]
    except Exception as e:
        print(f"❌ Ollama connection error: {e}")
        return ""


def extract_code(text):
    m = re.search(r"```(?:python|sql)?\n(.*?)```", text, re.S)
    return (m.group(1) if m else text).strip()


_FORBIDDEN_NAMES = {
    "eval", "exec", "compile", "open", "__import__", "input", "getattr", "setattr", "delattr",
    "globals", "locals", "vars", "breakpoint", "help", "exit", "quit", "memoryview", "type",
    "os", "sys", "subprocess", "shutil", "socket", "importlib", "builtins", "pathlib", "requests"}
_FORBIDDEN_ATTRS = {
    # anything that touches the disk, the shell or the network
    "system", "popen", "remove", "unlink", "rmdir", "rmtree", "rename", "mkdir", "makedirs", "open",
    "eval", "exec", "read_csv", "read_excel", "read_pickle", "read_json", "read_sql", "read_parquet",
    "read_html", "read_clipboard", "read_feather", "read_table", "read_fwf", "read_hdf", "read_xml",
    "to_csv", "to_excel", "to_pickle", "to_json", "to_sql", "to_parquet", "to_html", "to_clipboard",
    "to_feather", "to_hdf", "to_xml", "to_latex", "save", "savetxt", "savez", "load", "loadtxt",
    "fromfile", "tofile", "urlopen", "get", "post"}
import builtins as _bi
_SAFE_BUILTINS = {n: getattr(_bi, n) for n in (
    "abs", "all", "any", "bool", "dict", "divmod", "enumerate", "filter", "float", "int", "isinstance",
    "len", "list", "map", "max", "min", "pow", "print", "range", "reversed", "round", "set", "slice",
    "sorted", "str", "sum", "tuple", "zip", "repr")}


class _Guard(ast.NodeVisitor):
    """Walks the syntax tree of model-written code and records anything that is not plain data analysis."""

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
    """Return (ok, problems). Replaces the old substring blacklist with a real syntax-tree check."""
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return False, [f"syntax error: {e.msg}"]
    guard = _Guard(savefig_path)
    guard.visit(tree)
    return (not guard.problems), guard.problems


def run_sandboxed(code, namespace):
    """Execute checked code with a minimal set of builtins (no open, import, eval...)."""
    ns = dict(namespace)
    ns["__builtins__"] = dict(_SAFE_BUILTINS)
    exec(code, ns)
    return ns


def clean_input_path(path):
    return path.replace("<", "").replace(">", "").strip(" '\"")


class PathJailError(PermissionError):
    pass


def _inside(path, root):
    p = os.path.normcase(os.path.realpath(path))
    r = os.path.normcase(os.path.realpath(root))
    try:
        return os.path.commonpath([p, r]) == r
    except ValueError:          # different drives on Windows
        return False


def resolve(path):
    """Full path of a user-supplied file name. Refuses anything outside the Jarvis folder(s)."""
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


def norm(s):
    t = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode()   # 'Genrë¨' -> 'Genre'
    return re.sub(r"[^a-z0-9]+", "_", t.lower()).strip("_")


def is_num(s):
    return pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)


def _is_text(s):
    return s.dtype == object or pd.api.types.is_string_dtype(s)


def is_id_col(name):
    return bool(re.search(r"(^|[_\s])id$|^id([_\s]|$)", str(name).lower()))


def find_col(name, cols=None):
    """Find a column from a loosely-typed name ('Job Title', 'job titles', 'title')."""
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
        del S.history[:-10]          # keep the last 10 steps


def undo():
    if not S.history:
        print("Nothing to undo.")
        return
    S.df = S.history.pop()
    print(f"Undid last change: {len(S.df)} rows x {len(S.df.columns)} columns ({len(S.history)} more step(s) available)")


def set_skip(arg):
    a = arg.strip().lower()
    if a.isdigit():
        S.skip_rows = int(a)
        print(f"Header will be read from row {S.skip_rows + 1} of the file.")
    else:
        S.skip_rows = None
        print("Header row will be auto-detected.")


def set_sheet(arg):
    a = arg.strip()
    S.sheet_name = None if a.lower() in ("", "auto") else a
    print("Excel sheet:", S.sheet_name or "first sheet")


def apply_last():
    if S.last is None:
        print("Nothing to apply yet.")
        return
    snap()
    S.df = pd.DataFrame(S.last).reset_index(drop=True)
    print(f"Current data is now the last result: {len(S.df)} rows x {len(S.df.columns)} columns")


def set_last(res):
    if isinstance(res, pd.Series):
        res = res.to_frame()
    elif not isinstance(res, pd.DataFrame):
        res = pd.DataFrame({"result": [res]})
    S.last = res
    print(S.last.to_string(max_rows=40))


# ================================================================ value parsing
NULL_TOKENS = {"", "nan", "none", "null", "n/a", "na", "nat", "-", "--", "?", "#n/a", "nil"}
SOFT_NULL = {"unknown", "missing", "not available", "undefined", "tbd", "not specified",
             "n.a.", "n.a", "not applicable", "no data", "#value!", "#div/0!"}
YESNO_MAP = {"yes": "Yes", "y": "Yes", "true": "Yes", "no": "No", "n": "No", "false": "No"}

_UNITS = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen "
    "fourteen fifteen sixteen seventeen eighteen nineteen".split())}
_TENS = {w: 10 * (i + 2) for i, w in enumerate(
    "twenty thirty forty fifty sixty seventy eighty ninety".split())}
_NUM_WORDS = set(_UNITS) | set(_TENS) | {"hundred", "thousand"}
_CUR = re.compile(r"^(?:kes|ksh\.?|usd|eur|gbp|us\$)\s*", re.I)
_MULT = {"": 1, "k": 1e3, "m": 1e6, "b": 1e9}


def word_to_num(v):
    """'two hundred' -> '200'. Anything that is not number words is returned unchanged."""
    if not isinstance(v, str):
        return v
    toks = v.strip().lower().replace("-", " ").replace(" and ", " ").split()
    if not toks or any(t not in _NUM_WORDS for t in toks):
        return v
    total = cur = 0
    for t in toks:
        if t in _UNITS:
            cur += _UNITS[t]
        elif t in _TENS:
            cur += _TENS[t]
        elif t == "hundred":
            cur = max(cur, 1) * 100
        else:
            total += max(cur, 1) * 1000
            cur = 0
    return str(total + cur)


_BRACKET = re.compile(r"\[[^\]]*\]")          # footnote markers: 8[x], 1[c]


def _fix_separators(t, dot_thousands=False):
    """Decide what '.' and ',' mean: 1,234,567 | 1.234.567 | 2.278.845 | 8,6 (decimal comma)."""
    t = re.sub(r"(?<=\d)[eE][-+]?0+$", "", t)            # '8,7e-0' is 8.7 with a meaningless zero exponent
    if re.fullmatch(r"[-+]?\d{1,3}(,\d{3})+(\.\d+)?", t):
        return t.replace(",", "")
    if re.fullmatch(r"[-+]?\d{1,3}(\.\d{3}){2,}(,\d+)?", t) or re.fullmatch(r"[-+]?\d{1,3}(\.\d{3})+,\d{1,2}", t):
        return t.replace(".", "").replace(",", ".")                 # 1.234.567,89  /  1.234,56
    if dot_thousands and re.fullmatch(r"[-+]?\d{1,3}(\.\d{3})+", t):
        return t.replace(".", "")
    if re.fullmatch(r"[-+]?\d+,\d{1,2}", t):
        return t.replace(",", ".")
    return t.replace(",", "")


def parse_num(v, dot_thousands=False):
    """'$1,200' / '45%' / '37K' / '(500)' / '8,6' / '8[x]' / 'two hundred' -> float, else NaN."""
    if not isinstance(v, str):
        return np.nan
    t = word_to_num(_BRACKET.sub("", v).strip())
    neg = False
    if len(t) > 2 and t[0] == "(" and t[-1] == ")":
        neg, t = True, t[1:-1]
    t = _CUR.sub("", t.strip())
    t = re.sub(r"[$€£%\s]", "", t)
    t = _fix_separators(t, dot_thousands)
    m = re.fullmatch(r"([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)([kKmMbB]?)", t)
    if not m:
        return np.nan
    x = float(m.group(1)) * _MULT[m.group(2).lower()]
    return -x if neg else x


_CURRENCY_WORDS = {"kes", "ksh", "kshs", "sh", "shs", "usd", "us", "eur", "gbp", "ugx", "tzs", "rwf", "etb", "zar", "ngn",
                   "ghs", "inr", "cad", "aud", "kes.", "k"}
_TRAIL_UNIT = re.compile(r"\(?\s*([-+]?\d[\d.,]*)\s*([A-Za-z][A-Za-z.\s/]{0,11}?)\.?\s*\)?")
_LEAD_QUAL = re.compile(r"(?:approx(?:imately)?\.?|about|around|circa|est(?:imated)?\.?|~|≈)\s*([-+]?\d[\d.,]*)", re.I)
_UNIT_FAMILY = {}
for _fam, _scales in {
    "volume": {"L": "l lt ltr ltrs litre litres liter liters", "mL": "ml mls millilitre millilitres", "gal": "gal gals gallon gallons"},
    "length": {"km": "km kms kilometre kilometres kilometer kilometers", "m": "m metre metres meter meters",
               "cm": "cm centimetre centimetres", "mi": "mi mile miles", "ft": "ft feet foot"},
    "mass": {"kg": "kg kgs kilo kilos kilogram kilograms", "g": "g gram grams gm", "lb": "lb lbs pound pounds",
             "t": "t tonne tonnes ton tons"},
    "time": {"min": "min mins minute minutes", "hr": "h hr hrs hour hours", "day": "day days", "wk": "wk wks week weeks"},
}.items():
    for _scale, _words in _scales.items():
        for _w in _words.split():
            _UNIT_FAMILY[_w] = (_fam, _scale)


def _unit_word(v):
    m = _TRAIL_UNIT.fullmatch(str(v).strip())
    return m.group(2).strip().lower().rstrip(".") if m else None


def _mixed_units(words):
    seen = {}
    for w in words:
        if w in _UNIT_FAMILY:
            fam, scale = _UNIT_FAMILY[w]
            seen.setdefault(fam, set()).add(scale)
    return [sorted(s) for s in seen.values() if len(s) > 1]


def salvage_num(v):
    """Last-resort repair of damaged numbers: '8,9f' -> 8.9, '9,.0' -> 9.0, '++8.7' -> 8.7, '4o8,035,783'."""
    if not isinstance(v, str):
        return np.nan
    t = _BRACKET.sub("", v).strip()
    if re.search(r"\d[\d,.]*\s*(?:[/\u2013\u2014-]|\bto\b)\s*\d", t):   # '2009/2010', '1950-2200': a range, not one number
        return np.nan
    lead = re.match(r"^\D*", t).group(0)
    if (sum(ch.isalpha() for ch in lead) >= 2 and lead.strip(" .:-").lower() not in _CURRENCY_WORDS
            and not _LEAD_QUAL.fullmatch(t)):                     # 'PC 17599', 'C.A. 24579': a code, not a number
        return np.nan
    m = _TRAIL_UNIT.fullmatch(t) or _LEAD_QUAL.fullmatch(t)       # '14 pax', '9.3 litres', 'approx 40'
    if m:
        return parse_num(m.group(1))
    if sum(ch.isalpha() for ch in t) > 2:
        return np.nan
    t = re.sub(r"(?<=\d)[oO](?=\d)", "0", t)               # 4o8 -> 408
    t = re.sub(r"(?<=\d)[eE][-+]?0*$", "", t)               # 8,7e-0 -> 8,7
    t = t.replace(":", ".")
    if any(not re.fullmatch(r"[.,]{1,2}", sep) for sep in re.split(r"\d+", t)[1:-1]):   # '4T/2010', 'A/5 21171': two numbers glued
        return np.nan
    t = re.sub(r"[^\d.,+\-]", "", t)                        # stray letters / symbols
    t = re.sub(r"^\++", "", t)                               # ++8.7 -> 8.7
    t = re.sub(r"[.,]{2,}", lambda m: m.group(0)[-1], t)     # 9,.0 -> 9.0 ; 8..8 -> 8.8
    t = t.rstrip(".,")                                       # 8.7. -> 8.7
    if not re.search(r"\d", t):
        return np.nan
    return parse_num(t)


DATE_RE = re.compile(r"^(\d{1,4})[/\-.](\d{1,2})[/\-.](\d{1,4})"
                     r"(?:[ T]\d{1,2}:\d{2}(?::\d{2})?(?:\.\d+)?\s?(?:[AaPp][Mm])?\s?(?:Z|[+-]\d{2}:?\d{2})?)?$")
DATE_HINT = re.compile(r"date|time|(^|_)(day|month|year)($|_)|_at$|restock|created|updated|dob|birth|expir")
RANGE_RE = re.compile(r"^\D{0,6}?(\d[\d,]*\.?\d*)\s*([kKmM]?)\s*(?:-|–|—|\bto\b)\s*\D{0,6}?"
                      r"(\d[\d,]*\.?\d*)\s*([kKmM]?)(?:\D.*)?$")


_COMMON_FORMATS = ["%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d", "%Y/%m/%d", "%d %b %Y", "%d %B %Y", "%b %d, %Y", "%B %d, %Y"]
_MONTH_FIRST_FORMATS = ["%m/%d/%Y %H:%M:%S", "%m/%d/%Y %H:%M", "%m/%d/%Y", "%m-%d-%Y"] + _COMMON_FORMATS
_DAY_FIRST_FORMATS = ["%d/%m/%Y %H:%M:%S", "%d/%m/%Y %H:%M", "%d/%m/%Y", "%d-%m-%Y", "%d.%m.%Y"] + _COMMON_FORMATS


def _to_datetime(s, dayfirst):
    iso = s.astype(str).str.match(r"^\d{4}[-/.]\d{1,2}[-/.]\d{1,2}")
    if iso.mean() > 0.5:
        dayfirst = False                               # 2024-02-05 is year-month-day, never year-day-month

    def mixed(x, first):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                return pd.to_datetime(x, dayfirst=first, errors="coerce", format="mixed", utc=True)
            except (TypeError, ValueError):
                return pd.to_datetime(x, dayfirst=first, errors="coerce", utc=True)

    def conv(x, first):
        if x.empty:
            return pd.Series(pd.to_datetime([], utc=True), index=x.index)
        uniq = pd.Series(pd.unique(x.dropna().astype(str)))        # parse each distinct string once
        if uniq.empty:
            return mixed(x, first)
        sample = uniq.iloc[:: max(1, len(uniq) // 300)].head(300)
        fmt = None
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for f in (_DAY_FIRST_FORMATS if first else _MONTH_FIRST_FORMATS):
                try:
                    if pd.to_datetime(sample, format=f, errors="coerce", utc=True).notna().mean() >= 0.98:
                        fmt = f
                        break
                except (TypeError, ValueError):
                    continue
        if fmt:
            out = pd.to_datetime(uniq, format=fmt, errors="coerce", utc=True)
            bad = out.isna()
            if bad.any():
                out[bad] = mixed(uniq[bad], first)                 # the odd values in other formats
        else:
            out = mixed(uniq, first)
        lookup = pd.Series(out.values, index=uniq.values)
        return x.astype(str).map(lookup).where(x.notna())

    if dayfirst and iso.any() and not iso.all():       # year-first values stay year-month-day in a day-first column
        t = pd.concat([conv(s[iso], False), conv(s[~iso], True)]).reindex(s.index)
    else:
        t = conv(s, dayfirst)
    return t.dt.tz_localize(None)                      # timezone-aware stamps ('...Z', '+03:00') -> naive UTC


def parse_dates(s, name, log):
    """s: non-null stripped strings. Returns datetimes (NaT if unparsable)."""
    parts = s.str.extract(DATE_RE)
    a = pd.to_numeric(parts[0], errors="coerce")
    b = pd.to_numeric(parts[1], errors="coerce")
    if s.str.match(r"^\d{4}[/\-.]").mean() > 0.5:
        dayfirst = False
    elif (a > 12).any():
        dayfirst = True
    elif (b > 12).any():
        dayfirst = False
    else:
        dayfirst = True
        log.append(f"'{name}': dates are ambiguous (like 03/04/2023); assumed day/month/year")
    return _to_datetime(s, dayfirst)


def _parse_range(u):
    m = RANGE_RE.match(u)
    if not m:
        return None
    lo, lo_s, hi, hi_s = m.groups()
    try:
        lo_v = float(lo.replace(",", "")) * _MULT[(lo_s or hi_s).lower()]
        hi_v = float(hi.replace(",", "")) * _MULT[(hi_s or lo_s).lower()]
    except (ValueError, KeyError):
        return None
    return lo_v, hi_v


def _clock24(v):
    if not isinstance(v, str):
        return v
    m = re.fullmatch(r"(\d{1,2}):(\d{2})(?::\d{2})?\s*([AaPp])?\.?[Mm]?\.?", v.strip())
    if not m:
        return v
    h, mi, ap = int(m.group(1)), int(m.group(2)), (m.group(3) or "").lower()
    if ap:
        h = h % 12 + (12 if ap == "p" else 0)
    return f"{h:02d}:{mi:02d}" if h < 24 and mi < 60 else v


def to_numeric_cols(d, log=None, soft=False):
    """Fix column types. NaN-like text -> null; '$1,200'/'45%'/'37K'/'two hundred' -> numbers;
    day/month/year strings -> dates; 'Yes/No' variants -> Yes/No; '$37K-$66K' -> _min/_max/_mid."""
    log = log if log is not None else []
    nulls = NULL_TOKENS | SOFT_NULL if soft else NULL_TOKENS
    for c in list(d.columns):
        if not _is_text(d[c]):
            continue
        s = d[c].astype(str).str.strip()
        isnull = d[c].isna() | s.str.lower().isin(nulls)
        present = int((~isnull).sum())
        s = s.where(~isnull)
        if not present:
            d[c] = s
            continue
        vals = s.dropna()
        if vals.str.len().mean() > 60:          # free text: leave alone
            d[c] = s
            continue
        uniq = vals.unique()

        # IDs / phone numbers with leading zeros or very long digit strings stay text
        keep_text = (vals.str.match(r"^0\d").mean() > 0.1) or (vals.str.fullmatch(r"\d{10,}").mean() > 0.5)

        # numbers (a column where fewer than half the values contain a digit cannot be numeric)
        if not keep_text and vals.str.contains(r"\d").mean() >= 0.5:
            dot_th = vals.str.match(r"^\d{1,3}(\.\d{3}){2,}$").mean() >= 0.3     # 2.278.845 style
            try:                                                    # columns that are already clean numbers
                fast = s.astype(float)                              # exact rounding, unlike pandas' fast reader
            except (ValueError, TypeError):
                fast = None
            if (fast is not None and not dot_th and fast.notna().sum() == present
                    and bool(np.isfinite(fast.dropna()).all())):
                mp, n = {}, fast
            else:
                mp = {u: parse_num(u, dot_th) for u in uniq}
                n = pd.to_numeric(s.map(mp), errors="coerce")
            ratio = n.notna().sum() / present
            repaired = {}
            if 0.5 <= ratio < 1.0:                                  # try to repair damaged values
                for u in [u for u in uniq if np.isnan(mp[u])]:
                    x = salvage_num(u)
                    if not np.isnan(x):
                        repaired[u] = x
                if repaired:
                    clash = _mixed_units({w for w in (_unit_word(u) for u in repaired) if w})
                    if clash:
                        log.append(f"'{c}': mixed units ({' vs '.join(clash[0])}) in one column - not converted, check by hand")
                        repaired = {}
                if repaired:
                    mp2 = {**mp, **repaired}
                    n2 = pd.to_numeric(s.map(mp2), errors="coerce")
                    if n2.notna().sum() / present >= 0.8:
                        mp, n, ratio = mp2, n2, n2.notna().sum() / present
                    else:
                        repaired = {}
            if ratio >= 0.8:
                if dot_th:
                    log.append(f"'{c}': dots read as thousands separators (2.278.845 -> 2278845)")
                if repaired:
                    ex = ", ".join(f"{k!r} -> {v:g}" for k, v in list(repaired.items())[:4])
                    uw = sorted({w for w in (_unit_word(u) for u in repaired) if w})
                    extra = f"; unit words removed: {', '.join(uw)}" if uw else ""
                    log.append(f"'{c}': repaired {int(s.isin(list(repaired)).sum())} damaged number(s), e.g. {ex}{extra}")
                lost = present - int(n.notna().sum())
                if lost:
                    bad = [str(u) for u in pd.unique(s[n.isna() & s.notna()])[:3]]
                    log.append(f"'{c}': {lost} unreadable value(s) set to missing, e.g. {', '.join(repr(b) for b in bad)}")
                if n.notna().all() and (n % 1 == 0).all() and n.abs().max() < 2 ** 53:
                    n = n.astype("int64")
                d[c] = n
                continue

        # Yes/No style columns
        low = vals.str.lower()
        if low.isin(YESNO_MAP).all() and low.nunique() >= 2 and low.nunique() > len(set(YESNO_MAP[x] for x in low.unique())):
            d[c] = s.str.lower().map(YESNO_MAP)
            log.append(f"'{c}': standardised Yes/No values")
            continue

        # clock times ('06:30', '6:30 PM') stay times: standardise to HH:MM instead of inventing today's date
        if vals.str.fullmatch(r"\d{1,2}:\d{2}(?::\d{2})?\s*(?:[AaPp]\.?[Mm]\.?)?").mean() >= 0.8:
            new = s.map(_clock24)
            if not new.fillna("").equals(s.fillna("")):
                log.append(f"'{c}': standardised clock times to HH:MM (kept as times, not dates)")
            d[c] = new
            continue

        # dates
        looks_date = vals.str.match(DATE_RE).mean() >= 0.8
        hinted = bool(DATE_HINT.search(norm(c))) and vals.str.contains(r"\d").mean() >= 0.8
        if looks_date or hinted:
            t = parse_dates(vals, c, log) if looks_date else _to_datetime(vals, True)
            if t.notna().sum() / present >= 0.8:
                fut = (t > pd.Timestamp.now() + pd.DateOffset(years=1)) & vals.str.contains(r"(?<!\d)\d{2}$")
                if fut.any():
                    t = t.where(~fut, t - pd.DateOffset(years=100))
                    log.append(f"'{c}': {int(fut.sum())} two-digit year(s) landed in the future, moved back a century")
                d[c] = t.reindex(d.index)
                log.append(f"'{c}': converted to dates")
                continue

        # ranges like "$37K-$66K"
        rp = {u: _parse_range(u) for u in uniq}
        hit = s.map(lambda v: rp.get(v) is not None if isinstance(v, str) else False)
        if hit.sum() / present >= 0.8:
            lo = s.map(lambda v: rp[v][0] if isinstance(v, str) and rp.get(v) else np.nan)
            hi = s.map(lambda v: rp[v][1] if isinstance(v, str) and rp.get(v) else np.nan)
            pos = list(d.columns).index(c)
            d.insert(pos, f"{c}_min", lo)
            d.insert(pos + 1, f"{c}_max", hi)
            d.insert(pos + 2, f"{c}_mid", (lo + hi) / 2)
            d.drop(columns=c, inplace=True)
            log.append(f"'{c}': ranges split into {c}_min / {c}_max / {c}_mid")
            continue

        d[c] = s
    return d


# ================================================================ reading messy files
def read_text(path):
    opener = gzip.open if path.lower().endswith(".gz") else open
    with opener(path, "rb") as f:
        raw = f.read()
    for enc in ENCODINGS:
        try:
            return raw.decode(enc), enc
        except UnicodeDecodeError:
            continue
    return raw.decode("latin-1", errors="ignore"), "latin-1"


def sniff_delimiter(lines):
    best, best_score = ",", -1.0
    for dlm in ",;\t|":
        counts = [ln.count(dlm) for ln in lines if ln.strip()]
        if not counts:
            continue
        mode, freq = Counter(counts).most_common(1)[0]
        score = mode * (freq / len(counts)) if mode > 0 else 0
        if score > best_score:
            best, best_score = dlm, score
    return best


def clean_names(header):
    out, used = [], set()
    for i, h in enumerate(header):
        name = norm(h) or f"col_{i + 1}"
        base, k = name, 2
        while name in used:
            name = f"{base}_{k}"
            k += 1
        used.add(name)
        out.append(name)
    return out


def find_header(raw):
    """Index of the first row that looks like column titles (skips title/junk lines)."""
    rows = [[str(v).strip() for v in r if str(v).strip() != ""]
            for r in raw.head(50).itertuples(index=False)]
    if not rows:
        return 0
    maxne = max(len(r) for r in rows)
    for i, cells in enumerate(rows):
        if not cells or (maxne >= 2 and len(cells) < max(2, 0.6 * maxne)):
            continue
        texty = sum(1 for c in cells if math.isnan(parse_num(c))) / len(cells)
        uniq = len(set(c.lower() for c in cells)) / len(cells)
        if texty >= 0.7 and uniq >= 0.8:
            return i
    return 0


_FOOTER_WORDS = re.compile(r"^(prepared|printed|generated|exported|source|sources|note|notes|page|signature|signed|approved|"
                           r"checked|reviewed|report|end of|produced|created|contact|disclaimer)\b", re.I)


def _drop_footer_lines(data, log):
    """Trailing rows with one filled cell that read like a sentence ('Prepared by: Fleet office') are not data."""
    n = len(data)
    if n < 10:
        return data
    cells = data.apply(lambda col: col.notna() & col.astype(str).str.strip().ne(""))
    fill = cells.sum(axis=1)
    if float(fill.median()) < 3:
        return data
    dropped, i = [], n - 1
    while i >= 0 and fill.iloc[i] <= 1:
        txt = next((str(data.iloc[i, j]).strip() for j in range(data.shape[1]) if cells.iloc[i, j]), "")
        if not (":" in txt or len(txt.split()) >= 3 or _FOOTER_WORDS.match(txt)):
            break
        dropped.append(txt)
        i -= 1
    if dropped:
        data = data.iloc[: i + 1].reset_index(drop=True)
        log.append(f"Dropped {len(dropped)} footer/note line(s) at the bottom (e.g. {dropped[-1]!r})")
    return data


_NA_CELLS = {"", "-", "--", "n/a", "na", "nan", "null", "none"}


def _row_cells(raw, r):
    return [str(v).strip() for v in raw.iloc[r]]


def _textish(s):
    return s.lower() not in _NA_CELLS and math.isnan(parse_num(s))


def _combine_headers(top, sub):
    """'Population' over 'Male | Female | Total' (merged cell: blanks to the right) -> 'Population Male', ..."""
    out, last, last_has_sub = [], "", False
    for t, s in zip(top, sub):
        if t:
            last, last_has_sub = t, bool(s)
        elif s and last_has_sub:
            t = last
        out.append(f"{t} {s}".strip() if t and s and t.lower() != s.lower() else (t or s))
    return out


def _stacked_header(raw, h):
    """Two header rows (group labels over column labels) -> (combined labels, first data row) or None."""
    n, w = len(raw), raw.shape[1]

    def labels_over_numbers(r):
        row, body, hits = _row_cells(raw, r), raw.iloc[r + 1: r + 21], 0
        for j in range(w):
            if not row[j] or len(row[j]) > 40 or not _textish(row[j]):
                continue
            vals = [str(v).strip() for v in body.iloc[:, j] if str(v).strip().lower() not in _NA_CELLS]
            if len(vals) >= 3 and np.mean([not math.isnan(parse_num(x)) for x in vals]) >= 0.7:
                hits += 1
        return hits

    if h + 2 < n:                                           # chosen row = group labels, the row below = column labels
        top, sub = _row_cells(raw, h), _row_cells(raw, h + 1)
        if sum(1 for s in top if s) >= 2 and labels_over_numbers(h + 1) >= 2:
            return _combine_headers(top, sub), h + 2
    if h >= 1:                                              # chosen row = column labels, a group-label row sits right above
        top, sub = _row_cells(raw, h - 1), _row_cells(raw, h)
        n_top, n_sub = sum(1 for s in top if s), sum(1 for s in sub if s)

        def numeric_kind(j):
            vals = [str(v).strip() for v in raw.iloc[h + 1: h + 21, j] if str(v).strip().lower() not in _NA_CELLS]
            return None if len(vals) < 3 else bool(np.mean([not math.isnan(parse_num(x)) for x in vals]) >= 0.7)

        groups_ok = True                                    # every group label spans 2+ columns holding the same kind of values
        for j in range(w):
            if top[j]:
                end = j + 1
                while end < w and not top[end]:
                    end += 1
                kinds = {numeric_kind(x) for x in range(j, end)}
                if end - j < 2 or len(kinds) != 1 or None in kinds:
                    groups_ok = False
                    break
        if (2 <= n_top < n_sub and groups_ok and all(len(s) <= 40 and _textish(s) for s in top if s)
                and labels_over_numbers(h) >= 2):
            return _combine_headers(top, sub), h + 1
    return None


def _repeated_like(data, ref):
    """Rows of `data` that repeat a header row `ref` (cells aligned by position)."""
    pos = [j for j, s in enumerate(ref) if s and j < data.shape[1]]
    if len(pos) < 2:
        return pd.Series(False, index=data.index)
    hit = pd.concat([data.iloc[:, j].astype(str).str.strip().str.lower().eq(ref[j].lower()) for j in pos], axis=1)
    return hit.mean(axis=1) >= 0.8


def _total_rows(d):
    """Rows that are a summary line ('Total', 'Grand total'): labelled in one of the first two text columns and either sparse,
    equal to the sum of the other rows, or the last row."""
    tot = pd.Series(False, index=d.index)
    for c in [c for c in d.columns if _is_text(d[c])][:2]:
        tot |= d[c].astype(str).str.strip().str.lower().str.fullmatch(r"(grand\s+|sub\s*)?total").fillna(False)
    if not tot.any():
        return tot
    sparse = d.isna().mean(axis=1) >= 0.4
    numc = [c for c in d.columns if is_num(d[c])]
    sums_match = pd.Series(False, index=d.index)
    for i in d.index[tot]:
        hits = tot_cells = 0
        for c in numc:
            v = d.at[i, c]
            if pd.notna(v):
                tot_cells += 1
                rest = d.loc[d.index != i, c].sum()
                hits += abs(v - rest) <= 0.005 * max(abs(rest), 1e-9)
        sums_match[i] = tot_cells > 0 and hits >= max(1, tot_cells / 2)
    return tot & (sparse | sums_match | (d.index == d.index[-1]))


def build_frame(raw, log, header_row=None):
    h = find_header(raw) if header_row is None else header_row
    h = min(h, len(raw) - 1)
    stacked = _stacked_header(raw, h) if header_row is None else None
    if stacked:
        header, start = stacked
        first = next((x for x in header if " " in x), header[0])
        log.append(f"Two stacked header rows combined into one (e.g. {first!r}); 'skip <n>' overrides")
        data = raw.iloc[start:].reset_index(drop=True)
        refs = [_row_cells(raw, start - 2), _row_cells(raw, start - 1)]
    else:
        if h > 0:
            log.append(f"Header found on row {h + 1} ({h} junk rows above it skipped)")
        header = [str(v).strip() for v in raw.iloc[h]]
        data = raw.iloc[h + 1:].reset_index(drop=True)
        refs = []
    data.columns = clean_names(header)
    for ref in refs:
        rep2 = _repeated_like(data, ref)
        if rep2.any():
            log.append(f"Dropped {int(rep2.sum())} repeated header row(s) inside the data")
            data = data[~rep2].reset_index(drop=True)
    blank = data.apply(lambda col: col.astype(str).str.strip().eq(""))
    empty_cols = [c for c in data.columns if blank[c].all()]
    if empty_cols:
        data = data.drop(columns=empty_cols)
        blank = blank.drop(columns=empty_cols)
        log.append(f"Dropped {len(empty_cols)} completely empty column(s)")
    empty_rows = blank.all(axis=1)
    if empty_rows.any():
        log.append(f"Dropped {int(empty_rows.sum())} completely empty row(s)")
        data = data[~empty_rows].reset_index(drop=True)
    rep = pd.Series(True, index=data.index)
    for c, hd in zip(clean_names(header), header):
        if c in data.columns:
            rep &= data[c].astype(str).str.strip().str.lower() == hd.lower()
    if rep.any():
        log.append(f"Dropped {int(rep.sum())} repeated header row(s) inside the data")
        data = data[~rep].reset_index(drop=True)
    return _drop_footer_lines(data, log)


def _cell_text(v):
    if isinstance(v, (list, tuple, set)):
        return ", ".join(str(x) for x in v)
    if isinstance(v, dict):
        return json.dumps(v, ensure_ascii=False)
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return ""
    return str(v)


def _raw_from_frame(f):
    """A typed DataFrame -> the all-text 'raw' grid the rest of the pipeline expects (header on row 0)."""
    f = f.reset_index(drop=True)
    header = [str(c) for c in f.columns]
    rows = [[_cell_text(v) for v in r] for r in f.itertuples(index=False, name=None)]
    return pd.DataFrame([header] + rows, dtype=str)


def _read_json_table(path):
    low = path.lower()
    if low.endswith((".jsonl", ".ndjson")):
        return pd.read_json(path, lines=True)
    with open(path, "r", encoding="utf-8-sig") as fh:
        data = json.load(fh)
    if isinstance(data, list):
        return pd.json_normalize(data) if data and isinstance(data[0], dict) else pd.DataFrame({"value": data})
    if isinstance(data, dict):
        for v in data.values():                                   # {"results": [ {...}, {...} ]}
            if isinstance(v, list) and v and isinstance(v[0], dict):
                return pd.json_normalize(v)
        if all(isinstance(v, list) for v in data.values()):       # {"a": [1,2], "b": [3,4]}
            return pd.DataFrame(data)
        return pd.json_normalize([data])
    raise ValueError("this JSON file does not contain a table of records")


def robust_read(path, log, header_row=None, sheet=None):
    base = path[:-3] if path.lower().endswith(".gz") else path
    ext = os.path.splitext(base)[1].lower()
    if ext in (".json", ".jsonl", ".ndjson"):
        log.append("JSON read as a table (nested fields flattened with '.')")
        return build_frame(_raw_from_frame(_read_json_table(path)), log, 0)
    if ext in (".parquet", ".feather"):
        try:
            f = pd.read_parquet(path) if ext == ".parquet" else pd.read_feather(path)
        except ImportError:
            raise ValueError("reading this format needs pyarrow: pip install pyarrow")
        return build_frame(_raw_from_frame(f), log, 0)
    if ext in (".xlsx", ".xlsm", ".xls"):
        xl = pd.ExcelFile(path)
        names = xl.sheet_names
        if sheet is None:
            sh = names[0]
            if len(names) > 1:
                log.append(f"Workbook has {len(names)} sheets ({', '.join(names)}); loaded '{sh}'. "
                           f"Use 'sheet <name>' then load again to switch.")
        else:
            match = [n for n in names if n.lower() == str(sheet).lower()]
            if match:
                sh = match[0]
            elif str(sheet).isdigit() and int(sheet) < len(names):
                sh = names[int(sheet)]
            else:
                raise ValueError(f"No sheet '{sheet}'. Sheets: {', '.join(names)}")
        raw = pd.read_excel(xl, sheet_name=sh, header=None, dtype=str).fillna("")
    else:
        text, enc = read_text(path)
        if enc not in ("utf-8-sig", "utf-8"):
            log.append(f"Text encoding detected: {enc}")
        lines = text.splitlines()
        dlm = "\t" if ext == ".tsv" else sniff_delimiter(lines[:50])
        if dlm != ",":
            log.append(f"Delimiter detected: {'TAB' if dlm == chr(9) else repr(dlm)}")
        rows = list(csv.reader(io.StringIO(text), delimiter=dlm))
        width = max((len(r) for r in rows), default=0)
        if not width:
            raise ValueError("the file is empty")
        raw = pd.DataFrame([r + [""] * (width - len(r)) for r in rows], dtype=str)
    return build_frame(raw, log, header_row)


# ================================================================ smart cleaning
NEG_SENT = (-1, -9, -99, -999, -9999)
POS_SENT = (99, 999, 9999, 99999, 999999)
_GENERIC_SUFFIX = {"county", "region", "province", "district", "city", "town", "ltd", "limited", "inc", "co", "company", "branch", "store", "shop"}


def sentinel_values(s):
    """Placeholder numbers (-1, 999, ...) that really mean 'missing'."""
    x = s.dropna()
    n = len(x)
    found = []
    if n < 10:
        return found
    for v in NEG_SENT + POS_SENT:
        cnt = int((x == v).sum())
        if cnt < max(3, int(0.005 * n)):
            continue
        rest = x[x != v]
        if rest.empty:
            continue
        if v < 0 and rest.min() >= 0:
            found.append(v)
        elif v > 0 and rest.max() * 1.5 < v:
            found.append(v)
    return found


def fold(v):
    """Lower-case, strip accents and punctuation: 'Nairóbi ' -> 'nairobi'."""
    t = unicodedata.normalize("NFKD", str(v)).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "", t.lower())


def _risky_pair(a, b):
    """True when two values differ only by a digit / short token (Supplier A vs Supplier B)."""
    if re.sub(r"\D", "", a) != re.sub(r"\D", "", b):
        return True
    ta, tb = a.lower().split(), b.lower().split()
    if len(ta) == len(tb):
        diff = [(x, y) for x, y in zip(ta, tb) if x != y]
        if diff and all(len(x) <= 2 or len(y) <= 2 for x, y in diff):
            return True
    short, long_ = sorted((a.lower().strip(), b.lower().strip()), key=len)
    if len(long_) - len(short) >= 2 and long_.endswith(short):
        return True
    if long_.startswith(short) and len(long_) > len(short):
        rest = long_[len(short):]
        if rest[:1] in " -/,(" and re.search(r"[a-z]{3,}", rest):     # 'Association' vs 'Association of Indonesia'
            return True
    return False


def _edit_le1(a, b):
    """True when the two strings are one substitution, insertion or deletion apart."""
    if a == b:
        return True
    if abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        return sum(x != y for x, y in zip(a, b)) <= 1
    a, b = (a, b) if len(a) < len(b) else (b, a)
    i = 0
    while i < len(a) and a[i] == b[i]:
        i += 1
    return a[i:] == b[i + 1:]


def text_fix_map(s):
    """Merge case/spacing variants (NAIROBI / nairobi) and rare typos (Nairobl) into the common spelling."""
    vals = s.dropna()
    mapping, notes = {}, []
    if vals.empty:
        return mapping, notes
    counts = vals.value_counts()
    nuniq = len(counts)
    if nuniq < 2 or nuniq > min(300, 0.6 * len(vals)):
        return mapping, notes
    groups = {}
    for v, c in counts.items():
        key = fold(v)
        if key:
            groups.setdefault(key, []).append((v, c))
    for items in groups.values():
        if len(items) > 1:
            items.sort(key=lambda t: (-t[1], str(t[0])))
            best = items[0][0]
            for v, _ in items[1:]:
                mapping[v] = best
            notes.append(f"{', '.join(repr(v) for v, _ in items[1:])} -> {best!r}")
    lowers = {str(v).lower(): v for v in counts.index}
    for v, c in counts.items():
        m = re.fullmatch(r"([A-Za-z]{4,})\d", str(v))              # 'Italy1' (no space) next to 'Italy'
        if m and m.group(1).lower() in lowers and v not in mapping:
            base = lowers[m.group(1).lower()]
            if counts[base] >= c:
                mapping[v] = base
                notes.append(f"stray digit {v!r} -> {base!r}")
    for v, c in counts.items():                                     # 'M' -> 'Male' when it is unambiguous
        sv = str(v).strip()
        if 1 <= len(sv) <= 2 and sv.isalpha() and v not in mapping:
            cands = [w for w in counts.index if w != v and w not in mapping and len(str(w)) >= 3
                     and str(w).lower().startswith(sv.lower())]
            if len(cands) == 1 and counts[cands[0]] >= c:                # an abbreviation is the rarer form ('UK' is not 'Ukraine')
                mapping[v] = cands[0]
                notes.append(f"abbreviation {v!r} -> {cands[0]!r}")
    for v, c in counts.items():                                     # 'Nyeri County' -> 'Nyeri', 'Cedar Ltd' -> 'Cedar'
        parts = str(v).strip().split()
        if len(parts) >= 2 and parts[-1].lower().strip(".") in _GENERIC_SUFFIX and v not in mapping:
            base_key = fold(" ".join(parts[:-1]))
            base = next((w for w in counts.index if w != v and w not in mapping and fold(w) == base_key), None)
            if base is not None and counts[base] >= c:
                mapping[v] = base
                notes.append(f"suffix {v!r} -> {base!r}")
    if nuniq <= 100:
        canon = {max(items, key=lambda t: t[1])[0]: sum(c for _, c in items) for items in groups.values()}
        rare_limit = max(2, int(0.03 * len(vals)))
        wide_limit = max(rare_limit, int(0.10 * len(vals)))
        for items in groups.values():
            total = sum(c for _, c in items)
            v = max(items, key=lambda t: t[1])[0]
            if total > wide_limit or len(str(v)) < 4:
                continue
            strict = total > rare_limit                       # frequent variants must be one letter off a 10x commoner value
            if strict and len(str(v)) < 6:
                continue
            cands = {str(k).lower(): k for k, c in canon.items() if c >= (10 if strict else 5) * total and k != v}
            m = difflib.get_close_matches(str(v).lower(), list(cands), n=1, cutoff=0.8)
            if not m or _risky_pair(str(v), str(cands[m[0]])):
                continue
            if strict and not _edit_le1(str(v).lower(), m[0]):
                continue
            tgt = cands[m[0]]
            for orig, _ in items:
                mapping[orig] = tgt
            notes.append(f"possible typo {v!r} -> {tgt!r}")
    return mapping, notes


_COUNTRY_NAMES = (
    "Afghanistan;Albania;Algeria;Andorra;Angola;Argentina;Armenia;Australia;Austria;Azerbaijan;Bahamas;"
    "Bahrain;Bangladesh;Barbados;Belarus;Belgium;Belize;Benin;Bhutan;Bolivia;Bosnia and Herzegovina;"
    "Botswana;Brazil;Brunei;Bulgaria;Burkina Faso;Burundi;Cambodia;Cameroon;Canada;Cape Verde;"
    "Central African Republic;Chad;Chile;China;Colombia;Comoros;Congo;Costa Rica;Croatia;Cuba;Cyprus;"
    "Czech Republic;Denmark;Djibouti;Dominican Republic;Ecuador;Egypt;El Salvador;Eritrea;Estonia;Eswatini;"
    "Ethiopia;Fiji;Finland;France;Gabon;Gambia;Georgia;Germany;Ghana;Greece;Guatemala;Guinea;Guyana;Haiti;"
    "Honduras;Hong Kong;Hungary;Iceland;India;Indonesia;Iran;Iraq;Ireland;Israel;Italy;Ivory Coast;Jamaica;"
    "Japan;Jordan;Kazakhstan;Kenya;Kosovo;Kuwait;Kyrgyzstan;Laos;Latvia;Lebanon;Lesotho;Liberia;Libya;"
    "Liechtenstein;Lithuania;Luxembourg;Madagascar;Malawi;Malaysia;Maldives;Mali;Malta;Mauritania;Mauritius;"
    "Mexico;Moldova;Monaco;Mongolia;Montenegro;Morocco;Mozambique;Myanmar;Namibia;Nepal;Netherlands;"
    "New Zealand;Nicaragua;Niger;Nigeria;North Korea;North Macedonia;Norway;Oman;Pakistan;Palestine;Panama;"
    "Papua New Guinea;Paraguay;Peru;Philippines;Poland;Portugal;Qatar;Romania;Russia;Rwanda;Saudi Arabia;"
    "Senegal;Serbia;Seychelles;Sierra Leone;Singapore;Slovakia;Slovenia;Somalia;South Africa;South Korea;"
    "South Sudan;Spain;Sri Lanka;Sudan;Suriname;Sweden;Switzerland;Syria;Taiwan;Tajikistan;Tanzania;Thailand;"
    "Togo;Trinidad and Tobago;Tunisia;Turkey;Turkmenistan;Uganda;Ukraine;United Arab Emirates;UK;Uruguay;USA;"
    "Uzbekistan;Venezuela;Vietnam;Yemen;Zambia;Zimbabwe")
_CN_LOWER = {n.lower(): n for n in _COUNTRY_NAMES.split(";")}
_CN_ALIAS = {"us": "USA", "u.s.": "USA", "u.s.a.": "USA", "united states": "USA",
             "united states of america": "USA", "america": "USA", "u.k.": "UK", "united kingdom": "UK",
             "great britain": "UK", "uae": "United Arab Emirates", "czechia": "Czech Republic",
             "republic of korea": "South Korea", "holland": "Netherlands", "the netherlands": "Netherlands",
             "russian federation": "Russia", "cote d'ivoire": "Ivory Coast"}


_CN_BY_INITIAL = {}
for _n in _CN_LOWER:
    _CN_BY_INITIAL.setdefault(_n[0], []).append(_n)


@functools.lru_cache(maxsize=200000)
def _canon_country_str(raw):
    t = re.sub(r"(?<=[A-Za-z])\d+$", "", raw.strip()).strip(" .,;")
    low = re.sub(r"\s+", " ", unicodedata.normalize("NFKD", t).encode("ascii", "ignore").decode().lower())
    if low in _CN_ALIAS:
        return _CN_ALIAS[low]
    if low in _CN_LOWER:
        return _CN_LOWER[low]
    if not low:
        return None
    m = difflib.get_close_matches(low, _CN_BY_INITIAL.get(low[0], []), n=1, cutoff=0.88)
    return _CN_LOWER[m[0]] if m else None


def canon_country(v):
    """'US.' -> 'USA', 'Italy1' -> 'Italy', 'New Zeland' -> 'New Zealand'; unknown names are left alone."""
    r = _canon_country_str(str(v))
    return v if r is None else r


def country_map(s, force=False):
    """Mapping old -> canonical for a column of country names, or {} if the column is not about countries."""
    uniq = list(s.dropna().unique())
    if not uniq:
        return {}
    if len(uniq) > 300 and not force:                      # a few hundred distinct values are enough to tell
        step = len(uniq) // 200
        probe = uniq[::step][:200]
        if sum(1 for u in probe if _canon_country_str(str(u)) is not None) / len(probe) < 0.4:
            return {}
    known = sum(1 for u in uniq if str(u).strip().lower() in _CN_LOWER or str(u).strip().lower() in _CN_ALIAS
                or canon_country(u) != u)
    if not force and known / len(uniq) < 0.6:
        return {}
    return {u: canon_country(u) for u in uniq if canon_country(u) != u}


def smart_clean(d, log):
    """Tidy text, turn placeholder numbers into nulls, standardise spellings, drop exact duplicates."""
    try:                                   # optional: repairs broken characters (mojibake) in text
        import ftfy
    except ImportError:
        ftfy = None
    for c in d.columns:
        if _is_text(d[c]):
            col = d[c].str.replace(r"\s+", " ", regex=True).str.strip()
            fn = col.str.contains(r"\[[A-Za-z0-9]{1,3}\]", na=False)
            if fn.sum() >= 2:
                col = col.str.replace(r"\s*\[[A-Za-z0-9]{1,3}\]", "", regex=True).str.strip()
                log.append(f"'{c}': removed footnote markers like [1] / [x] from {int(fn.sum())} value(s)")
            if ftfy is not None:
                fixed = col.map(lambda v: ftfy.fix_text(v) if isinstance(v, str) else v)
                changed = int(((fixed != col) & col.notna()).sum())
                if changed:
                    log.append(f"'{c}': repaired broken characters in {changed} value(s)")
                col = fixed
            d[c] = col
    for c in d.columns:
        if _is_text(d[c]):
            cm = country_map(d[c], force=bool(re.search(r"country|nation", norm(c))))
            if cm:
                d[c] = d[c].map(lambda v, m=cm: m.get(v, v))
                ex = "; ".join(f"{k!r} -> {v!r}" for k, v in list(cm.items())[:6])
                log.append(f"'{c}': standardised {len(cm)} country name(s): {ex}")
    for c in d.columns:
        if is_num(d[c]) and not is_id_col(c):
            for v in sentinel_values(d[c]):
                mask = d[c] == v
                d.loc[mask, c] = np.nan
                log.append(f"'{c}': {int(mask.sum())} placeholder values ({v:g}) turned into missing")
    for c in d.columns:
        if _is_text(d[c]):
            mapping, notes = text_fix_map(d[c])
            if mapping:
                d[c] = d[c].map(lambda v, m=mapping: m.get(v, v))
                for t in notes[:5]:
                    log.append(f"'{c}': merged {t}")
                if len(notes) > 5:
                    log.append(f"'{c}': ... and {len(notes) - 5} more merges")
    drop = _total_rows(d)
    if drop.any():
        d = d[~drop].reset_index(drop=True)
        log.append(f"Removed {int(drop.sum())} 'Total' summary row(s) that would double-count")
    dups = int(d.duplicated().sum())
    if dups:
        d = d.drop_duplicates().reset_index(drop=True)
        log.append(f"Removed {dups} exact duplicate rows")
    return d


# ================================================================ quality report
NONNEG = re.compile(r"qty|quantity|price|amount|cost|salary|(^|_)age($|_)|count|total|revenue|"
                    r"sales|stock|units|weight|height|rating|score|distance|duration")


def _derived(d, c):
    """True for salary_min / salary_max when salary_mid exists (one warning is enough)."""
    return bool(re.search(r"_(min|max)$", c)) and _base(c) + "_mid" in d.columns


def quality_lines(d):
    n = len(d)
    probs = []
    dup = int(d.duplicated().sum())
    if dup:
        probs.append(f"{dup} exact duplicate rows → 'autoclean' removes them")
    for c in d.columns:
        s = d[c]
        nn = s.isna().mean() if n else 0
        if is_id_col(c):
            k = int(s.dropna().duplicated().sum())
            if k and s.nunique() >= 0.5 * max(int(s.notna().sum()), 1):
                probs.append(f"'{c}' looks like an ID but {k} values repeat (check they are legit repeats)")
        if n and s.nunique() <= 1 and s.notna().any():
            probs.append(f"'{c}' has a single value everywhere → useless for analysis")
        if _derived(d, c):
            pass
        elif nn >= 0.4:
            probs.append(f"'{c}' is {nn:.0%} missing → consider 'drop {c}'")
        elif nn >= 0.05:
            probs.append(f"'{c}' is {nn:.0%} missing → 'fill {c} median' or 'dropna {c}'")
        if is_num(s) and not is_id_col(c):
            x = s.dropna()
            if len(x) >= 20 and x.nunique() > 10:
                q1, q3 = x.quantile(0.25), x.quantile(0.75)
                iqr = q3 - q1
                if iqr > 0:
                    out = int(((x < q1 - 1.5 * iqr) | (x > q3 + 1.5 * iqr)).sum())
                    if out:
                        probs.append(f"'{c}' has {out} outliers ({out / len(x):.1%}); range {x.min():,.4g} to "
                                     f"{x.max():,.4g} → 'viz {c}' to inspect")
            if NONNEG.search(norm(c)):
                neg = int((x < 0).sum())
                if neg:
                    probs.append(f"'{c}' has {neg} negative values, which look impossible for this column")
            sv = sentinel_values(s)
            if sv:
                probs.append(f"'{c}' contains placeholder-looking values {sv} → 'autoclean' nulls them")
            if len(x) and (x == 0).mean() >= 0.3:
                probs.append(f"'{c}' is {(x == 0).mean():.0%} zeros (real zeros or missing?)")
        elif _is_text(s):
            mapping, notes = text_fix_map(s)
            if mapping:
                probs.append(f"'{c}' has {len(mapping)} inconsistent spellings, e.g. {notes[0]} → 'autoclean' fixes")
        elif pd.api.types.is_datetime64_any_dtype(s):
            x = s.dropna()
            if len(x):
                fut = int((x > pd.Timestamp.now()).sum())
                old = int((x < pd.Timestamp("1950-01-01")).sum())
                if fut:
                    probs.append(f"'{c}' has {fut} dates in the future")
                if old:
                    probs.append(f"'{c}' has {old} dates before 1950")
    n_tot = int(_total_rows(d).sum())
    if n_tot:
        probs.append(f"{n_tot} 'Total' row(s) will double-count in sums → 'autoclean' removes them")
    sub_rows = _subtotal_rows(d)
    if sub_rows:
        probs.append(f"{len(sub_rows)} rows look like subtotals (each equals the sum of neighbouring rows, e.g. row "
                     f"{sub_rows[0] + 1}); sums over the whole table will double-count → 'dropsubtotals' removes them")
    wide = _wide_columns(d)
    if wide:
        probs.append(f"{len(wide[1])} columns ({wide[1][0]} ... {wide[1][-1]}) look like one measure laid out sideways "
                     f"→ 'unpivot' turns them into rows so trends, forecasts and group questions work")
    return probs


def _subtotal_rows(d, max_span=40):
    """Rows that equal the sum of the 2-40 rows right below (or right above) them in at least two count/amount columns."""
    num = [c for c in d.columns if pd.api.types.is_numeric_dtype(d[c]) and not is_id_col(c)
           and d[c].notna().mean() >= 0.8 and bool((d[c].dropna() >= 0).all()) and d[c].nunique() > 5
           and float(d[c].max()) >= 50]
    if len(num) < 2 or len(d) < 12:
        return []
    num = num[:12]
    X = np.nan_to_num(d[num].to_numpy(dtype=float), nan=0.0)
    n = len(X)
    P = np.vstack([np.zeros(X.shape[1]), np.cumsum(X, axis=0)])
    absol = np.where(np.all(X == np.round(X), axis=0), 0.5, 0.01)
    flagged = {}
    for k in range(2, min(max_span, n - 1) + 1):
        idx = np.arange(0, n - k)
        below = P[idx + 1 + k] - P[idx + 1]
        ok = (np.abs(X[idx] - below) <= 1e-6 * np.abs(X[idx]) + absol) & (X[idx] > 0)
        for i in idx[ok.sum(axis=1) >= 2]:
            flagged.setdefault(int(i), k)
        idx2 = np.arange(k, n)
        above = P[idx2] - P[idx2 - k]
        ok2 = (np.abs(X[idx2] - above) <= 1e-6 * np.abs(X[idx2]) + absol) & (X[idx2] > 0)
        for i in idx2[ok2.sum(axis=1) >= 2]:
            flagged.setdefault(int(i), k)
    return sorted(flagged)


_MONTH_COL = re.compile(r"^(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*(_?(19|20)?\d{2})?$")
_YEAR_COL = re.compile(r"^_?(19|20)\d{2}$")


def _wide_columns(d):
    """('month' | 'year', [columns]) when numeric columns are named by month or year (one measure laid out sideways)."""
    numeric = [c for c in d.columns if pd.api.types.is_numeric_dtype(d[c])]
    months = [c for c in numeric if _MONTH_COL.match(str(c).lower())]
    years = [c for c in numeric if _YEAR_COL.match(str(c).lower())]
    if len(months) >= 4:
        return "month", months
    if len(years) >= 3:
        return "year", years
    return None


def dropsubtotals(arg=""):
    if not need_df():
        return
    rows = _subtotal_rows(S.df)
    if not rows:
        print("No subtotal rows found (rows equal to the sum of their neighbours in two or more columns).")
        return
    snap()
    S.df = S.df.drop(index=S.df.index[rows]).reset_index(drop=True)
    print(f"Removed {len(rows)} subtotal row(s); {len(S.df)} rows left. 'undo' restores them.")


def unpivot(arg=""):
    if not need_df():
        return
    found = _wide_columns(S.df)
    if not found:
        print("No sideways layout found (needs 4+ numeric columns named by month, or 3+ named by year).")
        return
    kind, cols = found
    ids = [c for c in S.df.columns if c not in cols]
    snap()
    long = S.df.melt(id_vars=ids, value_vars=cols, var_name=kind, value_name="value")
    if kind == "year":
        long[kind] = long[kind].astype(str).str.extract(r"((?:19|20)\d{2})")[0].astype(int)
    S.df = long
    print(f"Unpivoted {len(cols)} columns ({cols[0]} ... {cols[-1]}) into rows: {len(S.df):,} rows with columns "
          f"{', '.join(map(str, S.df.columns))}. 'undo' restores the original.")


def print_quality(d, brief=False):
    probs = quality_lines(d)
    print(f"\n🩺 Data quality: {len(d):,} rows x {len(d.columns)} columns")
    if not probs:
        print("   No obvious problems found.")
        return
    shown = probs[:6] if brief else probs
    for i, p in enumerate(shown, 1):
        print(f"   {i}. {p}")
    if brief and len(probs) > 6:
        print(f"   ... {len(probs) - 6} more. Type 'quality' for the full list.")


# ================================================================ statistical insights
def _anova(values, groups):
    t = pd.DataFrame({"v": values, "g": groups}).dropna()
    k = t["g"].nunique()
    if k < 2 or len(t) < 20:
        return None
    mean = t["v"].mean()
    sst = ((t["v"] - mean) ** 2).sum()
    if sst == 0:
        return None
    gm = t.groupby("g")["v"].agg(["mean", "count"])
    ssb = (gm["count"] * (gm["mean"] - mean) ** 2).sum()
    eta2 = ssb / sst
    p = None
    if _st is not None and len(t) > k and eta2 < 1:
        f = (ssb / (k - 1)) / ((sst - ssb) / (len(t) - k))
        p = float(_st.f.sf(f, k - 1, len(t) - k))
    return eta2, p, gm


def _cramers_v(a, b):
    t = pd.crosstab(a, b)
    if t.shape[0] < 2 or t.shape[1] < 2 or t.values.sum() < 30:
        return None
    obs = t.values.astype(float)
    exp = np.outer(obs.sum(1), obs.sum(0)) / obs.sum()
    chi2 = ((obs - exp) ** 2 / exp).sum()
    v = math.sqrt(chi2 / (obs.sum() * (min(obs.shape) - 1)))
    p = float(_st.chi2.sf(chi2, (obs.shape[0] - 1) * (obs.shape[1] - 1))) if _st is not None else None
    return v, p


def _base(c):
    return re.sub(r"_(min|max|mid)$", "", c)


def insight_lines(d):
    L = []
    n = len(d)
    ids = [c for c in d.columns if is_id_col(c)]
    num = [c for c in d.columns if is_num(d[c]) and c not in ids]
    dates = list(d.select_dtypes("datetime").columns)
    cat = [c for c in d.columns
           if c not in num and c not in dates and c not in ids and 2 <= d[c].nunique() <= 30]
    L.append(f"{n:,} rows, {len(num)} numeric, {len(cat)} categorical, {len(dates)} date column(s).")

    for c in dates[:2]:
        x = d[c].dropna()
        if len(x):
            L.append(f"'{c}' spans {x.min():%Y-%m-%d} to {x.max():%Y-%m-%d} ({(x.max() - x.min()).days} days).")

    for c in num:
        x = d[c].dropna()
        if len(x) >= 20 and x.nunique() > 10:
            sk = x.skew()
            if abs(sk) > 1:
                L.append(f"'{c}' is {'right' if sk > 0 else 'left'}-skewed (median {x.median():,.2f} vs mean "
                         f"{x.mean():,.2f}); the median is the safer 'typical' value.")

    for c in d.columns:
        nn = d[c].isna().mean()
        if nn >= 0.2 and not _derived(d, c):
            L.append(f"'{c}' is {nn:.0%} missing, so any result using it rests on the other {1 - nn:.0%} of rows.")

    findings = []
    num_ind = [v for v in num if not _derived(d, v)]   # report salary_mid, not min+max+mid
    for c in cat:
        for v in num_ind:
            r = _anova(d[v], d[c])
            if not r:
                continue
            eta2, p, gm = r
            if eta2 >= 0.02 and (p is None or p < 0.05) and gm["count"].min() >= 5:
                hi, lo = gm["mean"].idxmax(), gm["mean"].idxmin()
                ptxt = ("" if p is None else ", p<0.001" if p < 0.001 else f", p={p:.3f}")
                findings.append((eta2, f"'{v}' differs by '{c}': highest {hi} ({gm['mean'].max():,.2f}), "
                                       f"lowest {lo} ({gm['mean'].min():,.2f}); '{c}' explains {eta2:.0%} of the "
                                       f"variation{ptxt}."))
    for _, t in sorted(findings, reverse=True)[:5]:
        L.append("📌 " + t)

    pairs = []
    for i, a in enumerate(num_ind):
        for b in num_ind[i + 1:]:
            if _base(a) == _base(b):
                continue
            t = d[[a, b]].dropna()
            if len(t) >= 20 and t[a].nunique() > 1 and t[b].nunique() > 1:
                r = t[a].corr(t[b])
                if abs(r) >= 0.3:
                    ptxt = ""
                    if _st is not None:
                        pv = _st.pearsonr(t[a], t[b])[1]
                        ptxt = ", p<0.001" if pv < 0.001 else f", p={pv:.3f}"
                    pairs.append((abs(r), f"'{a}' and '{b}' are {'positively' if r > 0 else 'negatively'} "
                                          f"correlated (r={r:.2f}, n={len(t):,}{ptxt})."))
    for _, t in sorted(pairs, reverse=True)[:5]:
        L.append("📌 " + t)

    assoc = []
    for i, a in enumerate(cat):
        for b in cat[i + 1:]:
            r = _cramers_v(d[a], d[b])
            if r and r[0] >= 0.2 and (r[1] is None or r[1] < 0.05):
                assoc.append((r[0], f"'{a}' and '{b}' are associated (Cramér's V={r[0]:.2f})."))
    for _, t in sorted(assoc, reverse=True)[:3]:
        L.append("📌 " + t)

    trends = []
    for dc in dates[:1]:
        for v in num_ind:
            t = d[[dc, v]].dropna()
            if len(t) >= 30 and t[v].nunique() > 1 and t[dc].nunique() > 2:
                x = (t[dc] - t[dc].min()).dt.days
                r = x.corr(t[v])
                if abs(r) >= 0.3:
                    trends.append(f"'{v}' tends to {'rise' if r > 0 else 'fall'} over '{dc}' (r={r:.2f}).")
    for t in trends[:3]:
        L.append("📌 " + t)

    for c in cat:
        vc = d[c].value_counts(normalize=True)
        if len(vc) and vc.iloc[0] >= 0.6:
            L.append(f"'{c}' is dominated by {vc.index[0]!r} ({vc.iloc[0]:.0%} of rows).")

    if not (findings or pairs or assoc or trends):
        L.append("No statistically meaningful relationships between columns: the variation looks random. "
                 "That is itself a finding, so don't over-interpret small differences in the charts.")
    L.append("Reminder: correlation is not causation, and check group sizes before acting on a difference.")
    return L


def print_insights():
    if not need_df():
        return
    print("\n🔎 Insights")
    for line in insight_lines(S.df):
        print("  •", line)


# ================================================================ visualisation
def open_image(path):
    try:
        os.startfile(path)
    except Exception:
        try:
            import webbrowser
            if not webbrowser.open("file:///" + os.path.abspath(path).replace("\\", "/").lstrip("/")):
                raise RuntimeError
        except Exception:
            print(f"   (open it manually: {path})")


def save_fig(fig, name, show=True):
    """Static PNG (matplotlib). Skipped in 'interactive' mode; not opened when an interactive page was opened."""
    if not want_png():
        plt.close(fig)
        return None
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, name)
    fig.savefig(path, bbox_inches="tight", dpi=110)
    plt.close(fig)
    print(f"📊 Chart saved to: {path}")
    if show and not want_html():
        open_image(path)
    return path


def _labels(idx):
    out = []
    for i in idx:
        if isinstance(i, (int, float, np.integer, np.floating)) and not pd.isna(i):
            out.append(f"{i:g}")
        else:
            out.append(str(i)[:30])
    return out


def profile_text():
    info = pd.DataFrame({
        "dtype": S.df.dtypes.astype(str),
        "nulls": S.df.isna().sum(),
        "null%": (S.df.isna().mean() * 100).round(1),
        "unique": S.df.nunique(),
    })
    out = info.to_string()
    num = S.df.select_dtypes("number")
    if not num.empty:
        out += "\n\nNumeric summary:\n" + num.describe().T[["mean", "min", "50%", "max"]].round(2).to_string()
    return out


def profile():
    if need_df():
        print(profile_text())


# ================================================================ guided charts: roles -> readable plans -> your choice
# Jarvis first works out what each column IS (a number to add up, a category, a date, a place, an ID ...),
# then only draws charts a person can read: few bars, few time points, no IDs, honest titles, one-line takeaways.
MAX_BARS = 10
MAX_POINTS = 40
_ADDITIVE = re.compile(r"(revenue|sales|amount|cost|fare|fee|payment|income|profit|quantity|qty|volume|units|pax|passengers|"
                       r"litres|spend|balance|total|count)", re.I)
_YEARISH = re.compile(r"(^|_)(year|yr)($|_)", re.I)
_LAT = re.compile(r"^(lat|latitude)(_?deg)?$|(^|_)lat(itude)?($|_)", re.I)
_LON = re.compile(r"^(lon|lng|long|longitude)(_?deg)?$|(^|_)(lon|lng|long)(gitude)?($|_)", re.I)
_FLAGVALS = {"y", "n", "u", "yes", "no", "unknown", "true", "false", "t", "f", "1", "0"}
_YES = {"y", "yes", "true", "t", "1"}
_AGG_WORDS = {"average": "mean", "avg": "mean", "mean": "mean", "total": "sum", "sum": "sum", "count": "count",
              "number": "count", "median": "median", "max": "max", "maximum": "max", "highest": "max",
              "min": "min", "minimum": "min", "lowest": "min"}
_AGG_LABEL = {"sum": "Total", "mean": "Average", "median": "Median", "max": "Highest", "min": "Lowest"}
_GRAINS = {"day": "D", "week": "W", "month": "M", "quarter": "Q", "year": "Y"}


def _fmt(v):
    """Short, readable number: 1,234 / 12.5 / 3.2M / 0.0046."""
    try:
        v = float(v)
    except (TypeError, ValueError):
        return str(v)
    if v != v:
        return "n/a"
    a = abs(v)
    if a >= 1e9:
        return f"{v / 1e9:.1f}B"
    if a >= 1e6:
        return f"{v / 1e6:.1f}M"
    if a >= 100:
        return f"{v:,.0f}"
    if a >= 1:
        return f"{v:,.1f}".rstrip("0").rstrip(".") if abs(v - round(v)) < 0.05 else f"{v:,.1f}"
    return f"{v:.2g}"


def _column_roles(d):
    """What each column is: id, time, year, lat, lon, flag, measure, category, text, constant. Plus its emptiness."""
    n = max(len(d), 1)
    out = {}
    for c in d.columns:
        s = d[c]
        nn = int(s.notna().sum())
        nu = int(s.nunique()) if nn else 0
        miss = 1 - nn / n
        if nn == 0 or nu <= 1:
            role = "constant"
        elif pd.api.types.is_datetime64_any_dtype(s):
            role = "time"
        elif is_id_col(c) and nu >= 0.5 * nn:
            role = "id"
        elif is_num(s) and _LAT.search(str(c)) and float(s.min()) >= -90 and float(s.max()) <= 90:
            role = "lat"
        elif is_num(s) and _LON.search(str(c)) and float(s.min()) >= -180 and float(s.max()) <= 180:
            role = "lon"
        elif (is_num(s) and _YEARISH.search(str(c)) and nu >= 3 and bool((s.dropna() % 1 == 0).all())
              and float(s.min()) >= 1800 and float(s.max()) <= 2100):
            role = "year"
        elif nu == 2 or (nu <= 3 and set(s.dropna().astype(str).str.strip().str.lower().unique()) <= _FLAGVALS):
            role = "flag"
        elif is_num(s):
            role = "measure"
        elif _is_text(s):
            role = "text" if (nu > 50 or (nu > 0.5 * nn and nn > 20)) else "category"
        else:
            role = "other"
        out[c] = {"role": role, "missing": miss, "nunique": nu}
    return out


def _chart_inputs(d, roles=None):
    """The choices a person can make, best first: measures, dims (to group by), times, flags, places."""
    roles = roles or _column_roles(d)
    ok = lambda c: roles[c]["missing"] < 0.5 and not _derived(d, c)
    measures = [c for c, r in roles.items() if r["role"] == "measure" and ok(c)]
    measures.sort(key=lambda c: -((1 - roles[c]["missing"]) + (0.6 if _ADDITIVE.search(str(c)) else 0)
                                  + (0.2 if roles[c]["nunique"] > 20 else 0)))
    dims = [c for c, r in roles.items() if ok(c) and (r["role"] in ("category", "flag") or
            (r["role"] == "measure" and r["nunique"] <= 12 and bool((d[c].dropna() % 1 == 0).all())))]
    dims.sort(key=lambda c: -((1 - roles[c]["missing"]) + (1.0 if 3 <= roles[c]["nunique"] <= 12
                                                           else 0.4 if roles[c]["nunique"] <= 20 else 0)))
    times = [c for c, r in roles.items() if r["role"] in ("time", "year") and ok(c)]
    times.sort(key=lambda c: (roles[c]["role"] != "time", roles[c]["missing"]))
    flags = [c for c, r in roles.items() if r["role"] == "flag" and ok(c)]
    lat = next((c for c, r in roles.items() if r["role"] == "lat" and ok(c)), None)
    lon = next((c for c, r in roles.items() if r["role"] == "lon" and ok(c)), None)
    return {"roles": roles, "measures": measures, "dims": dims, "times": times, "flags": flags,
            "geo": (lat, lon) if lat and lon else None}


def _default_agg(measure):
    return "sum" if _ADDITIVE.search(str(measure)) else "mean"


def _apply_agg(frame, key, val, agg):
    if agg == "count":
        return frame.groupby(key).size()
    return frame.groupby(key)[val].agg(agg)


def _band_series(s, bands=8):
    """A continuous number used as a category: group into equal-size bands (quantiles)."""
    q = pd.qcut(s, q=min(bands, int(s.nunique())), duplicates="drop")
    cats = q.cat.categories
    lab = {c: f"{_fmt(c.left)} to {_fmt(c.right)}" for c in cats}
    return q.map(lab).astype(object), cats


def plan_bar(d, dim, measure=None, agg=None, top=MAX_BARS, event=None):
    """Bars: rows per category, or an aggregate of a number per category, or the share of rows where `dim`... see event."""
    notes = []
    s = d[dim]
    if is_num(s) and s.nunique() > 12:
        keys, _ = _band_series(s.dropna())
        keys = keys.reindex(d.index)
        notes.append(f"{dim} is a continuous number, so it is grouped into equal-size bands.")
    else:
        keys = s.astype(object).where(s.notna())
    frame = pd.DataFrame({"k": keys})
    if measure:
        frame["v"] = d[measure]
    agg = agg or ("count" if not measure else _default_agg(measure))
    if measure and agg != "count":
        frame = frame[frame["v"].notna()] if event is None else frame
    n_nokey = int(frame["k"].isna().sum())
    frame = frame[frame["k"].notna()]
    if frame.empty:
        return None
    n_all = frame.groupby("k").size()
    if event is not None:                                            # share of rows equal to `event`, per group
        flag = (d.loc[frame.index, event[0]].astype(str).str.strip().str.lower() == str(event[1]).strip().lower())
        g = flag.groupby(frame["k"]).mean() * 100
        overall = float(flag.mean() * 100)
        title = f"Share of rows where {event[0]} = {event[1]}, by {dim} (%)"
        unit = "%"
    else:
        g = _apply_agg(frame, "k", "v", agg) if agg != "count" or not measure else frame.groupby("k").size()
        title = (f"Rows per {dim}" if agg == "count" else f"{_AGG_LABEL[agg]} {measure} by {dim}")
        unit = ""
    g = g.sort_values(ascending=False)
    nu = len(g)
    if top == MAX_BARS and nu <= MAX_BARS + 4:                        # 11-14 bars are still readable: do not hide two in 'Other'
        top = nu
    labels, values, ns = [str(i) for i in g.index[:top]], [float(v) for v in g.iloc[:top]], [int(n_all[i]) for i in g.index[:top]]
    if nu > top:
        rest = g.index[top:]
        mask = frame["k"].isin(rest)
        if event is not None:
            rv = float((d.loc[frame.index[mask], event[0]].astype(str).str.strip().str.lower() == str(event[1]).strip().lower()).mean() * 100)
        elif agg == "count":
            rv = float(mask.sum())
        else:
            rv = float(frame.loc[mask, "v"].agg(agg))
        labels.append(f"Other ({nu - top:,} more)")
        values.append(rv)
        ns.append(int(mask.sum()))
        notes.append(f"{dim} has {nu:,} distinct values; the top {top} are shown and the other {nu - top:,} are grouped as 'Other'.")
    if n_nokey:
        notes.append(f"{n_nokey:,} rows have no {dim} and are left out.")
    if measure and agg != "count" and event is None:
        miss = float(d[measure].isna().mean())
        if miss >= 0.2:
            notes.append(f"{measure} is empty for {miss:.0%} of rows; the bars use only rows that have a value.")
    real = [(l, v, k) for l, v, k in zip(labels, values, ns) if not l.startswith("Other (")]
    if event is not None or agg not in ("count",):
        solid = [r for r in real if r[2] >= 20]                          # a group of 4 rows is not a finding
        real = solid if len(solid) >= 2 else real
    if event is not None:
        hi, lo = real[0], real[-1]
        take = f"Highest: {hi[0]} at {hi[1]:.1f}% (overall {overall:.1f}%); lowest: {lo[0]} at {lo[1]:.1f}%."
        small = [k < 20 for k in ns]
        if any(small):
            notes.append("Faded bars have fewer than 20 rows, so their rates are not reliable.")
    elif agg == "count":
        tot = float(g.sum())
        take = f"{real[0][0]} is the largest {dim}: {real[0][1] / tot:.0%} of rows ({int(real[0][1]):,})."
        small = [False] * len(labels)
    else:
        hi, lo = real[0], real[-1]
        take = f"{_AGG_LABEL[agg]} {measure} is highest for {hi[0]} ({_fmt(hi[1])}) and lowest for {lo[0]} ({_fmt(lo[1])})."
        if lo[1] > 0 and hi[1] / lo[1] >= 1.5 and len(real) > 1:
            take += f" That is {hi[1] / lo[1]:.1f}x higher."
        small = [False] * len(labels)
    return {"kind": "bar", "title": title, "takeaway": take, "labels": labels, "values": values, "n": ns, "small": small,
            "unit": unit, "notes": notes, "xlabel": measure or "rows", "meta": {"dim": dim, "measure": measure, "agg": agg}}


def _grain_for(s, grain=None):
    """Finest time step that gives at most MAX_POINTS points (day, week, month, quarter, year)."""
    order = ["D", "W", "M", "Q", "Y"]
    start = order.index(grain) if grain in order else 0
    for g in order[start:]:
        if len(pd.period_range(s.min().to_period(g), s.max().to_period(g), freq=g)) <= MAX_POINTS:   # the whole span, gaps included
            return g
    return "Y"


def plan_time(d, tcol, measure=None, agg=None, grain=None):
    notes = []
    s = d[tcol]
    agg = agg or ("count" if not measure else _default_agg(measure))
    if pd.api.types.is_datetime64_any_dtype(s):
        t = s.dropna()
        g = _grain_for(t, grain)
        if grain and g != grain:
            notes.append(f"Too many {dict(zip(_GRAINS.values(), _GRAINS))[grain]}s to read, so the chart uses a longer step.")
        per = s.dt.to_period(g)
        frame = pd.DataFrame({"k": per, "v": d[measure] if measure else 1}).dropna(subset=["k"])
        if measure and agg != "count":
            frame = frame[frame["v"].notna()]
        if frame["k"].nunique() < 2:
            return None
        ser = frame.groupby("k").size() if agg == "count" else frame.groupby("k")["v"].agg(agg)
        full = pd.period_range(ser.index.min(), ser.index.max(), freq=g)
        ser = ser.reindex(full, fill_value=0) if agg in ("count", "sum") else ser.reindex(full)
        labels = [str(p) for p in ser.index]
        gname = {"D": "day", "W": "week", "M": "month", "Q": "quarter", "Y": "year"}[g]
        end = t.max()
        if g == "M" and end.day < end.days_in_month - 1 or g == "Y" and (end.month < 12) or g == "Q" and end.month % 3 and end.day < 28:
            notes.append(f"The last {gname} ({labels[-1]}) may be incomplete.")
        if frame["k"].isna().any():
            pass
        miss_t = float(s.isna().mean())
        if miss_t >= 0.05:
            notes.append(f"{miss_t:.0%} of rows have no {tcol} and are left out.")
    else:                                                          # a numeric year column
        t = s.dropna().astype(int)
        key = t if t.nunique() <= MAX_POINTS else (t // 10 * 10)
        frame = pd.DataFrame({"k": key, "v": d.loc[t.index, measure] if measure else 1})
        if measure and agg != "count":
            frame = frame[frame["v"].notna()]
        ser = frame.groupby("k").size() if agg == "count" else frame.groupby("k")["v"].agg(agg)
        if len(ser) < 2:
            return None
        if t.nunique() > MAX_POINTS:
            notes.append("Years are grouped by decade because there are too many to read.")
        labels = [str(i) + ("s" if t.nunique() > MAX_POINTS else "") for i in ser.index]
        gname = "year"
        miss_t = float(s.isna().mean())
        if miss_t >= 0.05:
            notes.append(f"{miss_t:.0%} of rows have no {tcol} and are left out.")
    vals = [None if pd.isna(v) else float(v) for v in ser.values]
    clean = [(l, v) for l, v in zip(labels, vals) if v is not None]
    if agg == "count":
        title = f"Rows per {gname} ({tcol})"
    else:
        title = f"{_AGG_LABEL[agg]} {measure} per {gname}"
    take = ""
    if len(clean) >= 3:
        (l0, v0), (l1, v1) = clean[0], clean[-1]
        pk = max(clean, key=lambda x: x[1])
        ends_ok = v0 > 0 and v0 >= 0.1 * pk[1] and v1 >= 0.1 * pk[1]    # the two ends are not tiny next to the peak
        if ends_ok:
            ch = (v1 - v0) / abs(v0)
            word = "rose" if ch > 0.05 else "fell" if ch < -0.05 else "stayed about the same"
            take = f"From {l0} to {l1} it {word}" + (f" by {abs(ch):.0%}" if word != "stayed about the same" else "") + \
                   f" ({_fmt(v0)} to {_fmt(v1)}); the peak was {pk[0]} ({_fmt(pk[1])})."
        else:
            tot = sum(v for _, v in clean)
            take = f"The peak was {pk[0]} ({_fmt(pk[1])})"
            if agg in ("count", "sum") and tot > 0:
                take += f", {pk[1] / tot:.0%} of the total"
            take += "; the first and last periods are much smaller, so no overall trend is stated."
    kind = "line" if len(clean) >= 3 else "bar"
    if kind == "bar":                                              # too few points for a line: just the periods that have data
        labels = [l for l, v in clean]
        vals = [v for l, v in clean]
    return {"kind": kind, "title": title, "takeaway": take, "labels": labels, "values": vals,
            "n": [0] * len(labels), "small": [False] * len(labels), "unit": "", "notes": notes,
            "xlabel": tcol, "meta": {"time": tcol, "measure": measure, "agg": agg}}


def plan_hist(d, measure):
    s = d[measure].dropna().astype(float)
    if s.empty:
        return None
    notes = []
    if s.nunique() <= 12:
        vc = s.value_counts().sort_index()
        return {"kind": "bar", "title": f"How often each {measure} value occurs", "takeaway":
                f"The most common {measure} is {_fmt(vc.idxmax())} ({vc.max() / vc.sum():.0%} of rows).",
                "labels": [_fmt(i) for i in vc.index], "values": [float(v) for v in vc.values], "n": [int(v) for v in vc.values],
                "small": [False] * len(vc), "unit": "", "notes": notes, "xlabel": measure, "vertical": True,
                "meta": {"measure": measure}}
    lo, hi = np.percentile(s, [1, 99])
    inside = s[(s >= lo) & (s <= hi)]
    out = int(len(s) - len(inside))
    if out:
        notes.append(f"The axis is trimmed to the middle 98% of values; {out:,} extreme values are not shown.")
    counts, edges = np.histogram(inside, bins=20)
    q1, med, q3 = np.percentile(s, [25, 50, 75])
    take = f"A typical {measure} is {_fmt(med)}; the middle half of rows lies between {_fmt(q1)} and {_fmt(q3)}."
    return {"kind": "hist", "title": f"Spread of {measure}", "takeaway": take, "edges": [float(e) for e in edges],
            "values": [float(c) for c in counts], "labels": [], "n": [], "small": [], "unit": "", "notes": notes,
            "xlabel": measure, "meta": {"measure": measure}}


def plan_scatter(d, a, b, max_points=1200):
    t = d[[a, b]].dropna()
    if len(t) < 5:
        return None
    r = float(t[a].corr(t[b]))
    strength = ("almost no relationship" if abs(r) < 0.2 else "a weak relationship" if abs(r) < 0.4
                else "a clear relationship" if abs(r) < 0.7 else "a strong relationship")
    direction = "" if abs(r) < 0.2 else (" (higher together)" if r > 0 else " (one rises as the other falls)")
    notes = []
    smp = t.sample(max_points, random_state=0) if len(t) > max_points else t
    if len(t) > max_points:
        notes.append(f"{len(smp):,} of {len(t):,} points are shown.")
    lo_x, hi_x = np.percentile(t[a], [1, 99])
    lo_y, hi_y = np.percentile(t[b], [1, 99])
    keep = smp[(smp[a].between(lo_x, hi_x)) & (smp[b].between(lo_y, hi_y))]
    if len(keep) < len(smp):
        notes.append("Axes are trimmed to the middle 98% so extreme values do not squash the rest.")
    return {"kind": "scatter", "title": f"{b} against {a}", "takeaway": f"{a} and {b} show {strength}{direction}: correlation {r:+.2f}.",
            "x": [float(v) for v in keep[a]], "y": [float(v) for v in keep[b]], "labels": [], "values": [], "n": [], "small": [],
            "unit": "", "notes": notes, "xlabel": a, "ylabel": b, "meta": {"x": a, "y": b, "r": r}}


def _gap_outliers(v, max_share=0.1):
    """Boolean mask of values separated from the main group by a large empty gap (the small side of the gap)."""
    v = np.asarray(v, dtype=float)
    n = len(v)
    far = np.zeros(n, dtype=bool)
    if n < 20:
        return far
    order = np.argsort(v)
    sv = v[order]
    spread = np.percentile(sv, 99) - np.percentile(sv, 1)
    if spread <= 0:
        return far
    gaps = np.diff(sv)
    for i in np.where(gaps > 0.25 * spread)[0]:
        left, right = i + 1, n - i - 1
        if left <= max_share * n:
            far[order[:i + 1]] = True
        if right <= max_share * n:
            far[order[i + 1:]] = True
    return far


def plan_map(d, lat, lon, max_points=3000):
    t = d[[lat, lon]].dropna()
    if len(t) < 5:
        return None
    far = pd.Series(_gap_outliers(t[lat].values) | _gap_outliers(t[lon].values), index=t.index)
    k = int(far.sum())
    smp = t.sample(max_points, random_state=0) if len(t) > max_points else t
    notes = [f"{len(smp):,} of {len(t):,} points are shown."] if len(t) > max_points else []
    take = f"{len(t):,} locations are plotted."
    if k:
        take += f" {k:,} ({k / len(t):.1%}) are cut off from the main group by a large gap and may be wrong coordinates (shown in red)."
    return {"kind": "map", "title": "Where the rows are", "takeaway": take, "x": [float(v) for v in smp[lon]],
            "y": [float(v) for v in smp[lat]], "far": [bool(f) for f in far.loc[smp.index]], "labels": [], "values": [],
            "n": [], "small": [], "unit": "", "notes": notes, "xlabel": lon, "ylabel": lat, "meta": {"lat": lat, "lon": lon, "far": k}}


def _event_value(s):
    """The 'something happened' value of a yes/no style column: yes/true/1/y, else the rarer value."""
    vals = s.dropna().astype(str).str.strip()
    vc = vals.str.lower().value_counts()
    for v in vc.index:
        if v in _YES:
            return vals[vals.str.lower() == v].iloc[0]
    rare = [v for v in vc.index if v not in ("u", "unknown")] or list(vc.index)
    v = rare[-1]
    return vals[vals.str.lower() == v].iloc[0]


# ---------------------------------------------------------------- drawing (static PNG, always works)
def _plain_axes(ax, x=False, y=False):
    """Numbers on the axes as 12,500 or 1.8M, never 1e6."""
    from matplotlib.ticker import FuncFormatter
    f = FuncFormatter(lambda v, _: _fmt(v))
    if x:
        ax.xaxis.set_major_formatter(f)
    if y:
        ax.yaxis.set_major_formatter(f)


def _draw(ax, spec, compact=False):
    k = spec["kind"]
    ttl = textwrap.fill(spec["title"], 46 if compact else 70)
    if k == "bar":
        labs = [textwrap.shorten(l, 36, placeholder="...") for l in spec["labels"]]
        vals = np.nan_to_num(np.array([np.nan if v is None else v for v in spec["values"]], dtype=float))
        if spec.get("vertical"):
            ax.bar(labs, vals, color="#4C78A8")
            ax.tick_params(axis="x", rotation=0 if len(labs) <= 8 else 45)
            _plain_axes(ax, y=True)
        else:
            colors = ["#9ecae1" if sm else ("#bbbbbb" if lab.startswith("Other (") else "#4C78A8")
                      for lab, sm in zip(spec["labels"], spec["small"])]
            y = np.arange(len(labs))[::-1]
            ax.barh(y, vals, color=colors)
            ax.set_yticks(y)
            ax.set_yticklabels(labs, fontsize=8)
            top = float(vals.max()) if len(vals) else 1
            for yi, v, n in zip(y, vals, spec["n"]):
                ax.text(v + top * 0.01, yi, _fmt(v) + (spec["unit"] if spec["unit"] else ""), va="center", fontsize=7)
            ax.set_xlim(0, top * 1.15 if top else 1)
            _plain_axes(ax, x=True)
    elif k == "line":
        xs = np.arange(len(spec["labels"]))
        ys = np.array([np.nan if v is None else v for v in spec["values"]], dtype=float)
        ax.plot(xs, ys, color="#4C78A8", marker="o" if len(xs) <= 24 else None, linewidth=2)
        step = max(1, len(xs) // 8)
        ax.set_xticks(xs[::step])
        ax.set_xticklabels([spec["labels"][i] for i in range(0, len(xs), step)], rotation=30, ha="right", fontsize=8)
        ax.set_ylim(bottom=min(0, np.nanmin(ys)) if np.isfinite(ys).any() else 0)
        _plain_axes(ax, y=True)
    elif k == "hist":
        e = np.array(spec["edges"])
        ax.bar(e[:-1], spec["values"], width=np.diff(e), align="edge", color="#4C78A8", edgecolor="white")
        _plain_axes(ax, x=True, y=True)
    elif k == "scatter":
        ax.scatter(spec["x"], spec["y"], s=8, alpha=0.5, color="#4C78A8")
        ax.set_ylabel(spec.get("ylabel", ""), fontsize=8)
        _plain_axes(ax, x=True, y=True)
    elif k == "map":
        far = np.array(spec["far"], dtype=bool)
        x, y = np.array(spec["x"]), np.array(spec["y"])
        ax.scatter(x[~far], y[~far], s=6, alpha=0.45, color="#4C78A8", label="rows")
        if far.any():
            ax.scatter(x[far], y[far], s=14, color="#d62728", label="far from the rest")
            ax.legend(fontsize=7, loc="best")
        ax.set_ylabel("latitude", fontsize=8)
    ax.set_title(ttl, fontsize=9 if compact else 11, fontweight="bold", loc="left")
    ax.set_xlabel(textwrap.fill(spec["takeaway"], 62 if compact else 95) if spec["takeaway"] else spec.get("xlabel", ""),
                  fontsize=7.5 if compact else 9, color="#333333", loc="left")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(labelsize=8)


def _save_spec_png(spec, name, show=True):
    fig, ax = plt.subplots(figsize=(8.5, 5))
    _draw(ax, spec)
    if spec["notes"]:
        fig.text(0.01, -0.02, "\n".join(textwrap.fill("• " + n, 110) for n in spec["notes"]), fontsize=7.5, color="#666666", va="top")
    fig.tight_layout()
    return save_fig(fig, name, show)


# ---------------------------------------------------------------- the key-metrics dashboard
def _dashboard_specs(d, inp=None):
    inp = inp or _chart_inputs(d)
    meas, dims, times, flags, geo = inp["measures"], inp["dims"], inp["times"], inp["flags"], inp["geo"]
    roles = inp["roles"]
    specs = []

    def add(s):
        if s and len(specs) < 6:
            specs.append(s)
    real_dims = [c for c in dims if c not in flags or roles[c]["nunique"] == 2]
    head_m = meas[0] if meas else None
    head_d = real_dims[0] if real_dims else None
    if times:
        add(plan_time(d, times[0], head_m))
    if head_m and head_d:
        add(plan_bar(d, head_d, head_m))
    if head_d:
        add(plan_bar(d, head_d))
    if len(real_dims) > 1 and not (head_m and head_d):
        add(plan_bar(d, real_dims[1]))
    if head_m:
        add(plan_hist(d, head_m))
    for f in flags[:1]:
        by = next((c for c in real_dims if c != f), None)
        if by:
            add(plan_bar(d, by, event=(f, _event_value(d[f]))))
    if geo:
        add(plan_map(d, *geo))
    if len(meas) >= 2 and len(specs) < 6:
        sc = plan_scatter(d, meas[0], meas[1])
        if sc and abs(sc["meta"]["r"]) >= 0.3:
            add(sc)
    if len(times) > 1 and len(specs) < 6:
        add(plan_time(d, times[1], head_m))
    return specs, inp


def _kpi_line(d, inp):
    roles = inp["roles"]
    parts = [f"{len(d):,} rows x {d.shape[1]} columns"]
    if inp["times"]:
        t = d[inp["times"][0]].dropna()
        if len(t):
            parts.append(f"{inp['times'][0]}: {t.min()} to {t.max()}" if not pd.api.types.is_datetime64_any_dtype(t)
                         else f"{inp['times'][0]}: {t.min():%Y-%m-%d} to {t.max():%Y-%m-%d}")
    sparse = [c for c, r in roles.items() if r["missing"] >= 0.5 and r["role"] != "constant"]
    if sparse:
        parts.append(f"{len(sparse)} column(s) more than half empty")
    return "   |   ".join(parts)


def _why_skipped(d, inp):
    """Columns the dashboard leaves out, and the plain reason."""
    out = []
    for c, r in inp["roles"].items():
        if _derived(d, c):
            continue
        if r["role"] == "id":
            out.append((c, "an ID: every row has its own value"))
        elif r["role"] == "constant":
            out.append((c, "the same value in every row" if r["nunique"] == 1 else "empty"))
        elif r["missing"] >= 0.5:
            out.append((c, f"{r['missing']:.0%} empty"))
        elif r["role"] == "text":
            out.append((c, f"free text with {r['nunique']:,} distinct values (ask for it with 'chart count by {c}' for the top {MAX_BARS})"))
    return out


def dashboard(show=True):
    """Key metrics page: a few readable charts, each with one sentence saying what it shows."""
    if not need_df():
        return
    d = S.df
    specs, inp = _dashboard_specs(d)
    print("\n" + "=" * 72)
    print("KEY METRICS   " + _kpi_line(d, inp))
    print("=" * 72)
    if not specs:
        print("Nothing here suits an automatic chart. Try 'chart options' to see what you can ask for.")
        return None
    for i, sp in enumerate(specs, 1):
        print(f"{i}. {sp['title']}\n   {sp['takeaway']}" if sp["takeaway"] else f"{i}. {sp['title']}")
        for nt in sp["notes"]:
            print(f"   note: {nt}")
    skipped = _why_skipped(d, inp)
    if skipped:
        print("\nLeft out of the charts: " + "; ".join(f"{c} ({why.split(' (')[0]})" for c, why in skipped[:8])
              + (f"; and {len(skipped) - 8} more" if len(skipped) > 8 else ""))
    print("\nYour choice: 'chart options' lists everything you can chart; e.g. " + _example_requests(inp, 1)[0])
    path = None
    if want_html():
        try:
            _write_explorer(d, inp, show)
        except Exception as e:                                       # never let a chart problem stop the analysis
            print(f"   (interactive page skipped: {type(e).__name__}: {e})")
    if want_png():
        ncol = 2
        nrow = math.ceil(len(specs) / ncol)
        fig, axes = plt.subplots(nrow, ncol, figsize=(6.4 * ncol, 4.3 * nrow))
        axes = list(np.atleast_1d(axes).flatten())
        for ax, sp in zip(axes, specs):
            _draw(ax, sp, compact=True)
        for ax in axes[len(specs):]:
            ax.axis("off")
        fig.suptitle(_kpi_line(d, inp), fontsize=10, y=1.0, color="#333333")
        fig.tight_layout()
        path = save_fig(fig, "overview.png", show)
    return path


# ---------------------------------------------------------------- choosing a chart yourself
def _example_requests(inp, k=4):
    m, dm, t = (inp["measures"] or [None])[0], (inp["dims"] or [None])[0], (inp["times"] or [None])[0]
    ex = []
    if m and dm:
        ex.append(f"chart average {m} by {dm}")
    if dm:
        ex.append(f"chart count by {dm}")
    if m and t:
        ex.append(f"chart total {m} over time")
    elif t:
        ex.append("chart rows over time")
    if len(inp["measures"]) >= 2:
        ex.append(f"chart {inp['measures'][0]} vs {inp['measures'][1]}")
    if inp["geo"]:
        ex.append("chart map")
    if inp["flags"] and dm:
        f = inp["flags"][0]
        others = [c for c in inp["dims"] if c != f]
        if others:
            ex.append(f"chart {f} = {_event_value(S.df[f])} by {others[0]}")
    return ex[:k] or ["chart <column>"]


def chart_options():
    if not need_df():
        return
    d = S.df
    inp = _chart_inputs(d)
    roles = inp["roles"]
    lab = lambda cs, f: ", ".join(f(c) for c in cs[:12]) + (f", and {len(cs) - 12} more" if len(cs) > 12 else "")
    print("\nWhat you can chart (Jarvis only offers charts that stay readable):")
    if inp["measures"]:
        print("  Numbers to add up or average : " + lab(inp["measures"], lambda c: c + (f" ({roles[c]['missing']:.0%} empty)" if roles[c]["missing"] >= 0.2 else "")))
    if inp["dims"]:
        print("  Categories to group by       : " + lab(inp["dims"], lambda c: f"{c} ({roles[c]['nunique']})"))
    if inp["times"]:
        print("  Dates / years for trends     : " + ", ".join(inp["times"]))
    if inp["flags"]:
        print("  Yes/no style columns         : " + ", ".join(f"{c} (values: {', '.join(map(str, d[c].dropna().unique()[:3]))})" for c in inp["flags"]))
    if inp["geo"]:
        print(f"  Places on a map              : {inp['geo'][0]} + {inp['geo'][1]}")
    skipped = _why_skipped(d, inp)
    if skipped:
        print("  Not charted, and why         : " + "; ".join(f"{c} ({why})" for c, why in skipped[:8]))
    print("\nTry:")
    for e in _example_requests(inp, 6):
        print("  " + e)
    print("  Add: average | total | median | highest | lowest | count   and   top 5   to change the summary.")


def _resolve(name, inp, d):
    """A column named loosely by the user: exact first, then close matches; None when nothing fits."""
    name = name.strip().strip("'\"")
    if not name:
        return None
    c = _strict_col(name)
    if c:
        return c
    c = find_col(name)
    return c


def _parse_chart_request(q):
    """'average amount by branch top 5' -> {'kind': 'groups', 'a': 'amount', 'b': 'branch', 'agg': 'mean', 'top': 5}"""
    t = q.strip()
    low = t.lower()
    out = {"agg": None, "top": MAX_BARS, "grain": None}
    m = re.search(r"\btop\s+(\d+)\b", low)
    if m:
        out["top"] = max(2, min(int(m.group(1)), 25))
        low = (low[:m.start()] + low[m.end():]).strip()
    for w in re.findall(r"[a-z]+", low):
        if w in _AGG_WORDS:
            out["agg"] = _AGG_WORDS[w]
            low = re.sub(rf"\b{w}\b(\s+of)?", "", low, count=1).strip()
            break
    low = re.sub(r"\s+", " ", low).strip()
    m = re.match(r"^(.+?)\s*=\s*(.+?)\s+(?:by|per|across)\s+(.+)$", low)
    if m:
        return {**out, "kind": "rate", "a": m.group(1).strip(), "value": m.group(2).strip(), "b": m.group(3).strip()}
    m = re.match(r"^(.+?)\s+(?:vs\.?|versus|against)\s+(.+)$", low)
    if m:
        return {**out, "kind": "scatter", "a": m.group(1).strip(), "b": m.group(2).strip()}
    m = re.match(r"^(.*?)\s*(?:over|across|per|by)\s+(?:time|date|dates)$", low)
    if m:
        return {**out, "kind": "time", "a": m.group(1).strip(), "b": None}
    m = re.match(r"^(.*?)\s*(?:by|per|each)\s+(day|week|month|quarter|year)s?$", low)
    if m:
        return {**out, "kind": "time", "a": m.group(1).strip(), "b": None, "grain": _GRAINS[m.group(2)], "grain_word": True}
    m = re.match(r"^(.*?)\s*(?:over|across)\s+(.+)$", low)
    if m:
        return {**out, "kind": "time", "a": m.group(1).strip(), "b": m.group(2).strip()}
    m = re.match(r"^(.*?)\s*(?:by|per|for each|across|split by)\s+(.+)$", low)
    if m:
        return {**out, "kind": "groups", "a": m.group(1).strip(), "b": m.group(2).strip()}
    return {**out, "kind": "single", "a": low, "b": None}


_NOUNS = {"", "rows", "row", "records", "record", "things", "items", "entries", "number", "count", "how many", "orders",
          "trips", "loans", "people", "points", "points"}


def chart(arg=""):
    """chart <what you want> : a guided chart. 'chart options' lists the valid choices; plain 'chart' = key metrics."""
    if not need_df():
        return
    q = re.sub(r"^(?:chart|plot|show|draw|graph)\s+", "", arg.strip(), flags=re.I)
    if q.lower() in ("", "dashboard", "key metrics", "overview"):
        return dashboard()
    if q.lower() in ("options", "?", "help", "choices"):
        return chart_options()
    d = S.df
    inp = _chart_inputs(d)
    roles = inp["roles"]
    if q.lower() in ("map", "locations", "places"):
        if not inp["geo"]:
            print("❌ No latitude/longitude columns were found, so there is nothing to put on a map.")
            return
        return _emit(plan_map(d, *inp["geo"]), "chart_map.png")
    p = _parse_chart_request(q)

    def need(col_text, what, pool):
        c = _resolve(col_text, inp, d)
        if not c:
            print(f"❌ I could not find a column called '{col_text}'.")
            print(f"   {what} you can use: {', '.join(pool[:12]) or 'none found'}")
            return None
        return c

    def refuse_if_bad(c):
        r = roles[c]
        if r["role"] == "id":
            print(f"❌ '{c}' is an ID: every row has its own value, so a chart of it would be unreadable.")
            print(f"   Group by one of: {', '.join(inp['dims'][:10]) or 'no suitable category found'}")
            return True
        if r["role"] == "constant":
            print(f"❌ '{c}' has the same value in every row, so there is nothing to compare.")
            return True
        return False

    kind, agg = p["kind"], p["agg"]
    if kind == "single":
        if p["a"] in _NOUNS:
            return dashboard()
        c = need(p["a"], "Columns", list(d.columns))
        if not c or refuse_if_bad(c):
            return
        r = roles[c]["role"]
        if r in ("measure",):
            return _emit(plan_hist(d, c), f"chart_{_slug(c)}.png")
        if r in ("time", "year"):
            return _emit(plan_time(d, c, None), f"chart_{_slug(c)}.png")
        return _emit(plan_bar(d, c, top=p["top"]), f"chart_{_slug(c)}.png")
    if kind == "rate":
        col = need(p["a"], "Columns", inp["flags"] + inp["dims"])
        dim = need(p["b"], "Categories", inp["dims"])
        if not col or not dim or refuse_if_bad(col) or refuse_if_bad(dim):
            return
        vals = {str(v).strip().lower(): str(v).strip() for v in d[col].dropna().unique()}
        v = vals.get(p["value"].strip().lower())
        if v is None:
            print(f"❌ '{col}' has no value '{p['value']}'. Its values are: {', '.join(list(vals.values())[:12])}")
            return
        return _emit(plan_bar(d, dim, top=p["top"], event=(col, v)), f"chart_{_slug(col)}_by_{_slug(dim)}.png")
    if kind == "scatter":
        a = need(p["a"], "Numbers", inp["measures"])
        b = need(p["b"], "Numbers", inp["measures"])
        if not a or not b or refuse_if_bad(a) or refuse_if_bad(b):
            return
        if not (is_num(d[a]) and is_num(d[b])):
            print("❌ A scatter needs two numeric columns. " + f"Numbers you can use: {', '.join(inp['measures'][:12])}")
            return
        return _emit(plan_scatter(d, a, b), f"chart_{_slug(a)}_vs_{_slug(b)}.png")
    if kind == "time":
        t = None
        if p["b"]:
            t = need(p["b"], "Dates", inp["times"])
            if not t:
                return
        else:
            t = inp["times"][0] if inp["times"] else None
        if not t:
            print("❌ This data has no date or year column to chart over time.")
            return
        m = None
        if p["a"] not in _NOUNS:
            m = need(p["a"], "Numbers", inp["measures"])
            if not m or refuse_if_bad(m):
                return
            if not is_num(d[m]):
                print(f"❌ '{m}' is not a number, so it cannot be totalled or averaged over time. Try 'chart count over time'.")
                return
        if agg is None and m is None:
            agg = "count"
        sp = plan_time(d, t, m, agg, p.get("grain"))
        if sp is None:
            print(f"❌ '{t}' has fewer than two periods, so there is no trend to draw.")
            return
        return _emit(sp, f"chart_{_slug(m or 'rows')}_over_{_slug(t)}.png")
    if kind == "groups":
        m = None
        if p["a"] not in _NOUNS:
            m = need(p["a"], "Numbers", inp["measures"])
            if not m:
                return
            if refuse_if_bad(m):
                return
            if not is_num(d[m]) and agg not in (None, "count"):
                print(f"❌ '{m}' is not a number, so it cannot be {('totalled' if agg == 'sum' else 'averaged')}. Use 'chart count by ...' for text columns.")
                return
            if not is_num(d[m]):
                m, agg = None, "count"
        dim = need(p["b"], "Categories", inp["dims"])
        if not dim or refuse_if_bad(dim):
            return
        if dim == m:
            print(f"❌ '{dim}' cannot be compared with itself. Pick a different number or category.")
            return
        sp = plan_bar(d, dim, m, agg, top=p["top"])
        if sp is None:
            print("❌ There is nothing to draw: every row is missing that category.")
            return
        return _emit(sp, f"chart_{_slug(m or 'rows')}_by_{_slug(dim)}.png")


def _slug(s):
    return re.sub(r"[^a-z0-9]+", "_", str(s).lower()).strip("_")[:30] or "x"


def _emit(spec, name):
    if spec is None:
        print("❌ There is not enough data to draw that chart.")
        return None
    print(f"\n{spec['title']}")
    if spec["takeaway"]:
        print(f"  {spec['takeaway']}")
    for nt in spec["notes"]:
        print(f"  note: {nt}")
    if spec["kind"] == "bar" and not spec.get("vertical"):
        w = max(len(str(l)) for l in spec["labels"])
        for l, v, n in zip(spec["labels"], spec["values"], spec["n"]):
            print(f"    {str(l)[:30]:<{min(w, 30)}}  {_fmt(v)}{spec['unit']}" + (f"   ({n:,} rows)" if n else ""))
    S.last_chart = spec
    return _save_spec_png(spec, name)


# ---------------------------------------------------------------- interactive page: you choose, only readable options are offered
def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return None if (o != o or o in (float("inf"), float("-inf"))) else float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


_PAGE = """<!doctype html>
<html><head><meta charset="utf-8"><title>Jarvis key metrics</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
body{font-family:Segoe UI,Arial,sans-serif;margin:0;background:#f6f7f9;color:#222}
header{background:#1f3a5f;color:#fff;padding:14px 22px}
header h1{margin:0;font-size:20px} header p{margin:4px 0 0;font-size:13px;opacity:.85}
#controls{background:#fff;padding:12px 22px;border-bottom:1px solid #ddd;display:flex;flex-wrap:wrap;gap:10px 18px;align-items:center}
#controls label{font-size:13px;color:#555} select{font-size:14px;padding:5px 8px;margin-left:5px;max-width:260px}
main{padding:14px 22px;max-width:1100px}
#take{font-size:16px;margin:10px 0 4px;font-weight:600} #notes{font-size:13px;color:#666;margin:4px 0 0 18px;padding:0}
#chart{background:#fff;border:1px solid #e1e4e8;border-radius:6px;min-height:520px}
footer{font-size:12px;color:#777;padding:10px 22px 24px}
</style></head><body>
<header><h1>Key metrics</h1><p id="kpi"></p></header>
<div id="controls">
 <label>Show <select id="type"></select></label>
 <label id="l0"></label><select id="c0"></select>
 <label id="l1"></label><select id="c1"></select>
 <label id="l2"></label><select id="c2"></select>
</div>
<main><div id="chart"></div><p id="take"></p><ul id="notes"></ul></main>
<footer>Only choices that stay readable are listed: no IDs, no mostly-empty columns, at most 10 bars and 40 time points.
Hover for values, drag to zoom, use the camera icon to save a picture.</footer>
<script src="plotly.min.js"></script>
<script>
var SPECS = __SPECS__;
var UI = __UI__;
var KPI = __KPI__;
function fillOptions(sel, items){
  sel.innerHTML = '';
  for (var i = 0; i < items.length; i++){
    var o = document.createElement('option'); o.value = items[i][0]; o.text = items[i][1]; sel.appendChild(o);
  }
}
function currentKey(){
  var t = document.getElementById('type').value, parts = [t];
  for (var i = 0; i < 3; i++){
    var s = document.getElementById('c' + i);
    if (s.style.display !== 'none') parts.push(s.value);
  }
  return parts.join('|');
}
function setType(){
  var t = document.getElementById('type').value, ctl = UI[t].controls;
  for (var i = 0; i < 3; i++){
    var s = document.getElementById('c' + i), l = document.getElementById('l' + i);
    if (i < ctl.length){ l.textContent = ctl[i].label; l.style.display = ''; s.style.display = ''; fillOptions(s, ctl[i].options);
      if (t === 'rel' && i === 1 && s.options.length > 1) s.selectedIndex = 1; }
    else { l.style.display = 'none'; s.style.display = 'none'; s.innerHTML = ''; }
  }
  draw();
}
function draw(){
  var sp = SPECS[currentKey()], div = document.getElementById('chart');
  var take = document.getElementById('take'), notes = document.getElementById('notes');
  notes.innerHTML = '';
  if (!sp){ Plotly.purge(div); take.textContent = 'There is no readable chart for that combination. Try another choice.'; return; }
  take.textContent = sp.takeaway || sp.title;
  for (var i = 0; i < sp.notes.length; i++){ var li = document.createElement('li'); li.textContent = sp.notes[i]; notes.appendChild(li); }
  var traces = [], layout = {title: {text: sp.title, x: 0}, margin: {l: 30, r: 20, t: 60, b: 60},
                             paper_bgcolor: 'white', plot_bgcolor: 'white', showlegend: false};
  if (sp.kind === 'bar'){
    var n = sp.labels.length, idx = [];
    for (var i = 0; i < n; i++) idx.push(i);
    if (sp.vertical){
      traces.push({type: 'bar', x: sp.labels, y: sp.values, marker: {color: '#4C78A8'},
                   hovertemplate: '%{x}<br>%{y:,.4g}<extra></extra>'});
      layout.xaxis = {type: 'category', title: sp.xlabel};
    } else {
      idx.reverse();
      var colors = idx.map(function(i){ return sp.small[i] ? '#9ecae1' : (sp.labels[i].indexOf('Other (') === 0 ? '#bbbbbb' : '#4C78A8'); });
      traces.push({type: 'bar', orientation: 'h', y: idx.map(function(i){ return sp.labels[i]; }),
                   x: idx.map(function(i){ return sp.values[i]; }), customdata: idx.map(function(i){ return sp.n[i]; }),
                   marker: {color: colors},
                   hovertemplate: '%{y}<br>%{x:,.4g}' + (sp.unit || '') + '<br>%{customdata:,} rows<extra></extra>'});
      layout.yaxis = {automargin: true, type: 'category'}; layout.xaxis = {title: sp.xlabel};
      layout.margin.l = 150;
    }
  } else if (sp.kind === 'line'){
    traces.push({type: 'scatter', mode: 'lines+markers', x: sp.labels, y: sp.values, connectgaps: false,
                 line: {color: '#4C78A8'}, hovertemplate: '%{x}<br>%{y:,.4g}<extra></extra>'});
    layout.xaxis = {type: 'category', tickangle: -35, nticks: 12, title: sp.xlabel};
    layout.yaxis = {rangemode: 'tozero'};
  } else if (sp.kind === 'hist'){
    var cx = [], w = [];
    for (var j = 0; j < sp.values.length; j++){ cx.push((sp.edges[j] + sp.edges[j + 1]) / 2); w.push(sp.edges[j + 1] - sp.edges[j]); }
    traces.push({type: 'bar', x: cx, y: sp.values, width: w, marker: {color: '#4C78A8'},
                 hovertemplate: '%{x:,.4g}<br>%{y:,} rows<extra></extra>'});
    layout.xaxis = {title: sp.xlabel}; layout.bargap = 0.02;
  } else if (sp.kind === 'scatter'){
    traces.push({type: 'scatter', mode: 'markers', x: sp.x, y: sp.y, marker: {size: 5, opacity: 0.5, color: '#4C78A8'},
                 hovertemplate: sp.xlabel + ' %{x:,.4g}<br>' + sp.ylabel + ' %{y:,.4g}<extra></extra>'});
    layout.xaxis = {title: sp.xlabel}; layout.yaxis = {title: sp.ylabel};
  } else if (sp.kind === 'map'){
    var ax = [], ay = [], bx = [], by = [];
    for (var k = 0; k < sp.x.length; k++){ if (sp.far[k]){ bx.push(sp.x[k]); by.push(sp.y[k]); } else { ax.push(sp.x[k]); ay.push(sp.y[k]); } }
    traces.push({type: 'scatter', mode: 'markers', x: ax, y: ay, name: 'rows', marker: {size: 4, opacity: 0.45, color: '#4C78A8'},
                 hovertemplate: 'lon %{x:.3f}<br>lat %{y:.3f}<extra></extra>'});
    if (bx.length) traces.push({type: 'scatter', mode: 'markers', x: bx, y: by, name: 'far from the rest',
                                marker: {size: 7, color: '#d62728'}, hovertemplate: 'lon %{x:.3f}<br>lat %{y:.3f}<extra></extra>'});
    layout.showlegend = true; layout.xaxis = {title: 'longitude'}; layout.yaxis = {title: 'latitude', scaleanchor: 'x'};
  }
  Plotly.react(div, traces, layout, {displaylogo: false, responsive: true, toImageButtonOptions: {format: 'png', scale: 2}});
}
function init(){
  document.getElementById('kpi').textContent = KPI;
  var order = UI._order, items = [];
  for (var i = 0; i < order.length; i++) items.push([order[i], UI[order[i]].label]);
  fillOptions(document.getElementById('type'), items);
  document.getElementById('type').onchange = setType;
  for (var c = 0; c < 3; c++) document.getElementById('c' + c).onchange = draw;
  setType();
}
init();
</script></body></html>
"""


def _explorer_specs(d, inp):
    """Every readable chart the page can show, computed once, plus the drop-down choices for each kind of chart."""
    meas = inp["measures"][:6]
    flags = inp["flags"][:3]
    dims = [c for c in inp["dims"] if c not in meas][:6]          # never offer a number as its own grouping
    dnf = [c for c in dims if c not in flags]
    times = inp["times"][:2]
    specs, ui, order = {}, {}, []
    aggs = [("sum", "Total"), ("mean", "Average"), ("median", "Median")]
    mo = [[m, m] for m in meas]
    do = [[c, c] for c in dims]
    if meas and dims:
        ui["groups"] = {"label": "Compare groups", "controls": [{"label": "Number", "options": mo}, {"label": "by", "options": do},
                                                                 {"label": "using", "options": [[a, t] for a, t in aggs]}]}
        order.append("groups")
        for m in meas:
            for c in dims:
                for a, _ in aggs:
                    if c != m:
                        s = plan_bar(d, c, m, a)
                        if s:
                            specs[f"groups|{m}|{c}|{a}"] = s
    if dims:
        ui["counts"] = {"label": "Count rows", "controls": [{"label": "per", "options": do}]}
        order.append("counts")
        for c in dims:
            s = plan_bar(d, c)
            if s:
                specs[f"counts|{c}"] = s
    if times:
        topt = [["__rows", "number of rows"]] + mo
        controls = [{"label": "Measure", "options": topt}, {"label": "using", "options": [[a, t] for a, t in aggs]}]
        if len(times) > 1:
            controls.append({"label": "over", "options": [[t, t] for t in times]})
        ui["time"] = {"label": "Trend over time", "controls": controls}
        order.append("time")
        for t in times:
            for m in ["__rows"] + meas:
                for a, _ in aggs:
                    s = plan_time(d, t, None if m == "__rows" else m, "count" if m == "__rows" else a)   # rows are only ever counted
                    if s:
                        key = f"time|{m}|{a}" + (f"|{t}" if len(times) > 1 else "")
                        specs[key] = s
    if meas:
        ui["dist"] = {"label": "Spread of a number", "controls": [{"label": "Number", "options": mo}]}
        order.append("dist")
        for m in meas:
            s = plan_hist(d, m)
            if s:
                specs[f"dist|{m}"] = s
    if len(meas) >= 2:
        ui["rel"] = {"label": "Two numbers together", "controls": [{"label": "across", "options": mo}, {"label": "up", "options": mo}]}
        order.append("rel")
        for a in meas:
            for b in meas:
                s = plan_scatter(d, a, b, max_points=700) if a != b else plan_hist(d, a)     # same number twice = its spread
                if s:
                    specs[f"rel|{a}|{b}"] = s
    if inp["geo"]:
        ui["map"] = {"label": "Map of locations", "controls": []}
        order.append("map")
        s = plan_map(d, *inp["geo"], max_points=2500)
        if s:
            specs["map"] = s
    if flags and dnf:
        evs = [(f, _event_value(d[f])) for f in flags]
        ui["rate"] = {"label": "Share that is yes", "controls": [
            {"label": "Share where", "options": [[f, f"{f} = {v}"] for f, v in evs]},
            {"label": "by", "options": [[c, c] for c in dnf]}]}
        order.append("rate")
        for f, v in evs:
            for c in dnf:
                s = plan_bar(d, c, event=(f, v))
                if s:
                    specs[f"rate|{f}|{c}"] = s
    ui["_order"] = order
    return specs, ui


def _write_explorer(d, inp, show=True):
    specs, ui = _explorer_specs(d, inp)
    if not specs:
        return None
    os.makedirs(OUT_DIR, exist_ok=True)
    jspath = os.path.join(OUT_DIR, "plotly.min.js")
    if not os.path.exists(jspath):
        from plotly.offline import get_plotlyjs
        with open(jspath, "w", encoding="utf-8") as f:
            f.write(get_plotlyjs())
    dump = lambda o: json.dumps(_jsonable(o), ensure_ascii=False, allow_nan=False).replace("</", "<\\/")
    html = (_PAGE.replace("__SPECS__", dump(specs)).replace("__UI__", dump(ui)).replace("__KPI__", dump(_kpi_line(d, inp))))
    path = os.path.join(OUT_DIR, "overview.html")
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"🖱️  Interactive key-metrics page: {path}\n   (pick what to see from the drop-downs; only readable choices are listed)")
    if show:
        open_image(path)
    return path


def overview(show=True):
    """The key-metrics page (guided charts). The older panel grid stays as a fallback if anything goes wrong."""
    if not need_df():
        return
    try:
        return dashboard(show)
    except Exception as e:
        print(f"   (key-metrics page failed: {type(e).__name__}: {e}; showing the basic overview instead)")
        return _overview_legacy(show)


def _overview_legacy(show=True):
    """Auto-dashboard: missing values, numeric distributions, date spread, top categories."""
    if not need_df():
        return
    ids = [c for c in S.df.columns if is_id_col(c)]
    num = [c for c in S.df.columns if is_num(S.df[c]) and c not in ids and not _derived(S.df, c)]
    dates = S.df.select_dtypes("datetime").columns.tolist()
    cat = [c for c in S.df.columns
           if c not in num and c not in dates and c not in ids and 2 <= S.df[c].nunique() <= 60
           and not is_num(S.df[c])]
    panels = []
    miss = S.df.isna().sum()
    miss = miss[miss > 0].sort_values(ascending=False).head(15)
    if len(miss):
        panels.append(("missing", miss))
    panels += [("num", c) for c in num[:3]]
    panels += [("date", c) for c in dates[:1]]
    panels += [("bar", c) for c in cat[:6]]
    if not panels:
        print("Nothing suitable to chart automatically. Try: plot <request>")
        return None
    if want_html():
        _html_overview(panels, show)
    ncols = 3
    nrows = math.ceil(len(panels) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.2 * ncols, 3.8 * nrows))
    axes = list(np.atleast_1d(axes).flatten())
    for ax, (kind, x) in zip(axes, panels):
        if kind == "missing":
            x.sort_values().plot.barh(ax=ax, color="tab:red")
            ax.set_title("Missing values (count)")
        elif kind == "num":
            col = S.df[x].dropna()
            if col.nunique() <= 12:
                vc = col.value_counts().sort_index()
                ax.bar(_labels(vc.index), vc.values, color="tab:blue")
            else:
                col.plot.hist(ax=ax, bins=20, color="tab:blue")
            ax.set_title(str(x))
        elif kind == "date":
            vc = S.df[x].dropna().dt.to_period("M" if S.df[x].nunique() > 12 else "D").value_counts().sort_index()
            ax.bar(vc.index.astype(str), vc.values, color="tab:purple")
            ax.tick_params(axis="x", rotation=30)
            ax.set_title(f"Rows per {x}")
        else:
            vc = S.df[x].value_counts().head(10).sort_values()
            ax.barh(_labels(vc.index), vc.values, color="tab:green")
            ax.set_title(f"Top values: {x}")
    for ax in axes[len(panels):]:
        ax.axis("off")
    fig.suptitle(f"Overview: {len(S.df)} rows x {len(S.df.columns)} columns", y=1.0)
    fig.tight_layout()
    return save_fig(fig, "overview.png", show)


def show_overview():
    print()
    profile()
    print()
    overview()


def corr_chart():
    if not need_df():
        return
    num = [c for c in S.df.columns if is_num(S.df[c]) and not is_id_col(c)]
    if len(num) < 2:
        print("Need at least 2 numeric columns for a correlation chart.")
        return
    cm = S.df[num].corr()
    fig, ax = plt.subplots(figsize=(1.0 + 0.9 * len(num), 0.8 + 0.8 * len(num)))
    im = ax.imshow(cm.values, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(num)))
    ax.set_yticks(range(len(num)))
    ax.set_xticklabels(num, rotation=40, ha="right")
    ax.set_yticklabels(num)
    for i in range(len(num)):
        for j in range(len(num)):
            v = cm.values[i, j]
            ax.text(j, i, "" if np.isnan(v) else f"{v:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046)
    ax.set_title("Correlation matrix")
    fig.tight_layout()
    if want_html():
        html_corr(cm, num)
    save_fig(fig, "correlation.png")


def viz_column(col):
    c = find_col(col)
    if c is None:
        print(f"❌ No column named '{col}'. Columns: {', '.join(map(str, S.df.columns))}")
        return
    if is_num(S.df[c]) and S.df[c].nunique() > 12:
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
        S.df[c].dropna().plot.hist(ax=a1, bins=25)
        a1.set_title(f"{c}: distribution")
        S.df[c].dropna().plot.box(ax=a2)
        a2.set_title(f"{c}: spread")
    elif pd.api.types.is_datetime64_any_dtype(S.df[c]):
        fig, ax = plt.subplots(figsize=(9, 4))
        vc = S.df[c].dropna().dt.to_period("M").value_counts().sort_index()
        ax.bar(vc.index.astype(str), vc.values)
        ax.tick_params(axis="x", rotation=40)
        ax.set_title(f"Rows per month: {c}")
    else:
        fig, ax = plt.subplots(figsize=(8, 5))
        vc = S.df[c].value_counts().head(15).sort_values()
        ax.barh(_labels(vc.index), vc.values)
        ax.set_title(f"Top values: {c}")
    fig.tight_layout()
    if want_html():
        html_column(c)
    save_fig(fig, "viz_" + norm(c) + ".png")


def viz_by(xname, yname):
    x, y = find_col(xname), find_col(yname)
    if x is None or y is None:
        print(f"❌ Could not match columns. Columns: {', '.join(map(str, S.df.columns))}")
        return
    if not is_num(S.df[x]):
        print(f"❌ '{x}' is not numeric. Try: viz <numeric column> by <category or date column>")
        return
    fig, ax = plt.subplots(figsize=(9, 5))
    if pd.api.types.is_datetime64_any_dtype(S.df[y]):
        s = S.df.groupby(S.df[y].dt.to_period("M"))[x].mean()
        ax.plot(s.index.astype(str), s.values, marker="o")
        ax.tick_params(axis="x", rotation=40)
        ax.set_title(f"Average {x} per month of {y}")
    else:
        top = S.df[y].value_counts().head(12).index
        groups = [S.df.loc[S.df[y] == g, x].dropna() for g in top]
        ax.boxplot(groups, labels=_labels(top), showmeans=True)
        ax.tick_params(axis="x", rotation=30)
        ax.set_title(f"{x} by {y} (triangle = mean)")
    fig.tight_layout()
    if want_html():
        html_by(x, y)
    save_fig(fig, f"viz_{norm(x)}_by_{norm(y)}.png")


def viz_vs(aname, bname):
    a, b = find_col(aname), find_col(bname)
    if a is None or b is None:
        print(f"❌ Could not match columns. Columns: {', '.join(map(str, S.df.columns))}")
        return
    if not (is_num(S.df[a]) and is_num(S.df[b])):
        print("❌ 'vs' needs two numeric columns. For a category use: viz <numeric> by <category>")
        return
    t = S.df[[a, b]].dropna()
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(t[a], t[b], alpha=0.5, s=14)
    if len(t) > 2 and t[a].nunique() > 1:
        k, m = np.polyfit(t[a], t[b], 1)
        xs = np.linspace(t[a].min(), t[a].max(), 50)
        ax.plot(xs, k * xs + m, color="tab:red")
        ax.set_title(f"{a} vs {b} (r={t[a].corr(t[b]):.2f}, n={len(t):,})")
    ax.set_xlabel(a)
    ax.set_ylabel(b)
    fig.tight_layout()
    if want_html():
        html_vs(a, b)
    save_fig(fig, f"viz_{norm(a)}_vs_{norm(b)}.png")


def viz(arg):
    if not need_df():
        return
    arg = arg.strip()
    if not arg:
        overview()
        return
    m = re.match(r"^(.+?)\s+by\s+(.+)$", arg, re.I)
    if m:
        return viz_by(m.group(1), m.group(2))
    m = re.match(r"^(.+?)\s+(?:vs|versus)\s+(.+)$", arg, re.I)
    if m:
        return viz_vs(m.group(1), m.group(2))
    viz_column(arg)


# ================================================================ interactive charts (plotly)
def _plotly():
    try:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
        return go, make_subplots
    except ImportError:
        return None


def want_html():
    return S.chart_mode in ("interactive", "both") and _plotly() is not None


def want_png():
    return S.chart_mode in ("png", "both") or _plotly() is None


def set_charts(arg):
    a = arg.strip().lower()
    if a in ("interactive", "png", "both"):
        S.chart_mode = a
    elif a:
        print("Usage: charts interactive | png | both")
        return
    have = _plotly() is not None
    print(f"Chart mode: {S.chart_mode}" + ("" if have else "   (plotly is not installed, so only PNG is available: "
                                          "pip install plotly)"))


def save_html(fig, name, show=True):
    """Write a self-contained interactive page: hover, zoom, pan, legend toggles, PNG download button."""
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, name if name.endswith(".html") else name + ".html")
    fig.update_layout(template="plotly_white", margin=dict(l=55, r=30, t=80, b=55), hoverlabel=dict(font_size=13))
    fig.write_html(path, include_plotlyjs="directory", full_html=True,
                   config={"displaylogo": False, "scrollZoom": True, "responsive": True,
                           "toImageButtonOptions": {"format": "png", "scale": 2}})
    print(f"🖱️  Interactive chart: {path}   (hover for values, drag to zoom, click legend items; camera icon = PNG)")
    if show:
        open_image(path)
    return path


def _label_series(d):
    col = next((c for c in d.columns if _is_text(d[c]) and not is_id_col(c) and d[c].nunique() >= 0.9 * len(d)
                and d[c].astype(str).str.len().mean() < 80), None)
    if col:
        return d[col].astype(str).to_numpy(), col
    return np.array([f"row {i + 1}" for i in range(len(d))]), None


def _hist_bar(go, s, color="#1f77b4", name=""):
    """Pre-binned histogram: tiny page even for millions of rows, still hoverable."""
    v = pd.to_numeric(s, errors="coerce").dropna().to_numpy(dtype=float)
    if len(v) == 0:
        return go.Bar(x=[], y=[])
    counts, edges = np.histogram(v, bins=min(30, max(5, int(np.sqrt(len(v))))))
    mid = (edges[:-1] + edges[1:]) / 2
    return go.Bar(x=mid, y=counts, width=(edges[1] - edges[0]) * 0.98, marker_color=color,
                  customdata=np.column_stack([edges[:-1], edges[1:]]),
                  hovertemplate=name + "%{customdata[0]:,.4g} to %{customdata[1]:,.4g}<br>%{y} rows<extra></extra>")


def _sample(s, n=5000):
    return s.sample(n, random_state=0) if len(s) > n else s


def _period_counts(s):
    s = s.dropna()
    return s.dt.to_period("M" if s.nunique() > 12 else "D").value_counts().sort_index()


def _html_overview(panels, show=True):
    go, msp = _plotly()
    cols = 3
    rows = math.ceil(len(panels) / cols)
    titles = []
    for kind, x in panels:
        titles.append("Missing values (count)" if kind == "missing" else f"Rows per {x}" if kind == "date"
                      else f"Top values: {x}" if kind == "bar" else str(x))
    fig = msp(rows=rows, cols=cols, subplot_titles=titles, vertical_spacing=0.16, horizontal_spacing=0.09)
    for i, (kind, x) in enumerate(panels):
        r, c = i // cols + 1, i % cols + 1
        if kind == "missing":
            xs = x.sort_values()
            fig.add_trace(go.Bar(y=xs.index.astype(str), x=xs.values, orientation="h", marker_color="#d62728",
                                 hovertemplate="%{y}: %{x} missing<extra></extra>"), row=r, col=c)
        elif kind == "num":
            col = S.df[x].dropna()
            if col.nunique() <= 12:
                vc = col.value_counts().sort_index()
                fig.add_trace(go.Bar(x=_labels(vc.index), y=vc.values, marker_color="#1f77b4",
                                     hovertemplate=f"{x} = %{{x}}<br>%{{y}} rows<extra></extra>"), row=r, col=c)
            else:
                fig.add_trace(_hist_bar(go, col), row=r, col=c)
        elif kind == "date":
            vc = _period_counts(S.df[x])
            fig.add_trace(go.Bar(x=vc.index.astype(str), y=vc.values, marker_color="#9467bd",
                                 hovertemplate="%{x}<br>%{y} rows<extra></extra>"), row=r, col=c)
        else:
            vc = S.df[x].value_counts().head(10).sort_values()
            fig.add_trace(go.Bar(y=_labels(vc.index), x=vc.values, orientation="h", marker_color="#2ca02c",
                                 hovertemplate="%{y}<br>%{x} rows<extra></extra>"), row=r, col=c)
    fig.update_layout(title=f"Overview: {len(S.df):,} rows x {len(S.df.columns)} columns", showlegend=False,
                      height=max(420, 340 * rows))
    return save_html(fig, "overview", show)


def html_corr(cm, names):
    go, _ = _plotly()
    z = cm.values
    fig = go.Figure(go.Heatmap(z=z, x=list(names), y=list(names), zmin=-1, zmax=1, colorscale="RdBu_r",
                               text=np.round(z, 2), texttemplate="%{text}",
                               hovertemplate="%{y} vs %{x}<br>r = %{z:.2f}<extra></extra>"))
    fig.update_layout(title="Correlation matrix (hover for exact r)", height=max(450, 70 * len(names) + 200),
                      yaxis=dict(autorange="reversed"))
    return save_html(fig, "correlation")


def html_column(c):
    go, msp = _plotly()
    s = S.df[c]
    if is_num(s) and s.nunique() > 12:
        fig = msp(rows=1, cols=2, subplot_titles=(f"{c}: distribution", f"{c}: spread"))
        fig.add_trace(_hist_bar(go, s), row=1, col=1)
        fig.add_trace(go.Box(y=_sample(s.dropna()), name=str(c), boxmean=True, marker_color="#ff7f0e"), row=1, col=2)
    elif pd.api.types.is_datetime64_any_dtype(s):
        vc = _period_counts(s)
        fig = go.Figure(go.Bar(x=vc.index.astype(str), y=vc.values, marker_color="#9467bd"))
        fig.update_layout(title=f"Rows over time: {c}")
    elif is_num(s):
        vc = s.value_counts().sort_index()
        fig = go.Figure(go.Bar(x=_labels(vc.index), y=vc.values, marker_color="#1f77b4"))
        fig.update_layout(title=f"{c}")
    else:
        vc = s.value_counts().head(15).sort_values()
        fig = go.Figure(go.Bar(y=_labels(vc.index), x=vc.values, orientation="h", marker_color="#2ca02c"))
        fig.update_layout(title=f"Top values: {c}")
    fig.update_layout(showlegend=False)
    return save_html(fig, "viz_" + norm(c))


def html_by(x, y):
    go, _ = _plotly()
    d = S.df
    fig = go.Figure()
    if pd.api.types.is_datetime64_any_dtype(d[y]):
        g = d.groupby(d[y].dt.to_period("M"))[x].agg(["mean", "count"])
        fig.add_trace(go.Scatter(x=g.index.astype(str), y=g["mean"], mode="lines+markers", customdata=g["count"],
                                 hovertemplate="%{x}<br>average " + str(x) + " = %{y:,.4g}<br>n = %{customdata}<extra></extra>"))
        fig.update_layout(title=f"Average {x} per month of {y}")
    else:
        for g in d[y].value_counts().head(12).index:
            fig.add_trace(go.Box(y=_sample(d.loc[d[y] == g, x].dropna(), 2000), name=str(g)[:25], boxmean=True))
        fig.update_layout(title=f"{x} by {y} (dot-dash line = mean)", showlegend=False)
    return save_html(fig, f"viz_{norm(x)}_by_{norm(y)}")


def html_vs(a, b):
    go, _ = _plotly()
    d = S.df
    t = d[[a, b]].dropna()
    full_r, full_n = (t[a].corr(t[b]) if len(t) > 2 else float("nan")), len(t)
    labels, _lc = _label_series(d)
    lab = pd.Series(labels, index=d.index).loc[t.index].to_numpy()
    full_fit, t_plot = None, t
    if len(t) > 20000:                                    # plot a sample; the trend line and r use every row
        keep = t.sample(20000, random_state=0).index
        lab = pd.Series(lab, index=t.index).loc[keep].to_numpy()
        full_fit = np.polyfit(t[a], t[b], 1) if t[a].nunique() > 1 else None
        t_plot = t.loc[keep]
    Scatter = go.Scattergl if len(t_plot) > 3000 else go.Scatter
    fig = go.Figure(Scatter(x=t_plot[a], y=t_plot[b], mode="markers", text=lab, marker=dict(size=7, opacity=0.65),
                            hovertemplate="%{text}<br>" + f"{a}" + " = %{x:,.4g}<br>" + f"{b}" + " = %{y:,.4g}<extra></extra>",
                            name="rows"))
    title = f"{a} vs {b}"
    if len(t) > 2 and t[a].nunique() > 1:
        k, m = full_fit if full_fit is not None else np.polyfit(t[a], t[b], 1)
        xs = np.linspace(float(t[a].min()), float(t[a].max()), 50)
        fig.add_trace(go.Scatter(x=xs, y=k * xs + m, mode="lines", name="trend", line=dict(color="red", dash="dash")))
        title += f"  (r = {full_r:.2f}, n = {full_n:,}" + (", 20,000 plotted)" if full_fit is not None else ")")
    fig.update_layout(title=title, xaxis_title=a, yaxis_title=b)
    return save_html(fig, f"viz_{norm(a)}_vs_{norm(b)}")


def html_predict(kind, target, ranked, total, has_signal, yv, pred, d):
    go, msp = _plotly()
    labels, _lc = _label_series(d)
    lab = pd.Series(labels, index=d.index).loc[yv.index].to_numpy()
    fig = msp(rows=1, cols=2, subplot_titles=("What drives the prediction" if has_signal else "No reliable signal",
                                             "Actual vs predicted (cross-validated)" if kind == "regression"
                                             else "Predicted vs actual class (cross-validated)"))
    if has_signal:
        top = ranked[:10][::-1]
        fig.add_trace(go.Bar(y=[k for k, _ in top], x=[v / total for _, v in top], orientation="h",
                             marker_color="#1f77b4", hovertemplate="%{y}: %{x:.0%} of the model's attention<extra></extra>"),
                      row=1, col=1)
        fig.update_xaxes(tickformat=".0%", row=1, col=1)
    else:
        fig.add_annotation(text=f"the other columns do not<br>predict {target}", xref="x domain", yref="y domain",
                           x=0.5, y=0.5, showarrow=False, row=1, col=1)
    if kind == "regression":
        yy = np.asarray(yv, dtype=float)
        lo, hi = float(min(yy.min(), pred.min())), float(max(yy.max(), pred.max()))
        fig.add_trace(go.Scatter(x=yy, y=pred, mode="markers", text=lab, marker=dict(size=7, opacity=0.65),
                                 hovertemplate="%{text}<br>actual %{x:,.4g}<br>predicted %{y:,.4g}<extra></extra>",
                                 name="rows"), row=1, col=2)
        fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", line=dict(color="red", dash="dash"),
                                 name="perfect"), row=1, col=2)
        fig.update_xaxes(title_text="actual", row=1, col=2)
        fig.update_yaxes(title_text="predicted", row=1, col=2)
    else:
        from sklearn.metrics import confusion_matrix
        labs = sorted(yv.unique())
        cm = confusion_matrix(yv, pred, labels=labs, normalize="true")
        fig.add_trace(go.Heatmap(z=cm, x=[str(x)[:14] for x in labs], y=[str(x)[:14] for x in labs], zmin=0, zmax=1,
                                 colorscale="Blues", text=np.round(cm, 2), texttemplate="%{text}",
                                 hovertemplate="actual %{y}<br>predicted %{x}<br>%{z:.0%}<extra></extra>"), row=1, col=2)
        fig.update_yaxes(autorange="reversed", row=1, col=2)
    fig.update_layout(title=f"Predicting {target}", showlegend=False, height=520)
    return save_html(fig, "predict_" + norm(target))


def html_cluster(d, feats, Xi, labels, pts, k, sil):
    go, _ = _plotly()
    names, _lc = _label_series(d)
    fig = go.Figure()
    rng_ = np.random.default_rng(0)
    for g in range(k):
        idx_all = np.where(labels == g)[0]
        idx = idx_all if len(idx_all) <= 1500 else np.sort(rng_.choice(idx_all, 1500, replace=False))
        hover = [f"<b>{names[i]}</b><br>Group {g + 1}<br>" + "<br>".join(
            f"{f}: {Xi[i, j]:,.4g}" for j, f in enumerate(feats[:6])) for i in idx]
        fig.add_trace(go.Scatter(x=pts[idx, 0], y=pts[idx, 1], mode="markers", name=f"Group {g + 1} ({len(idx_all):,})",
                                 text=hover, hovertemplate="%{text}<extra></extra>", marker=dict(size=8, opacity=0.75)))
    fig.update_layout(title=f"{k} groups (2D view, separation quality {sil:.2f}): hover a point, click legend to isolate",
                      xaxis_title="axis 1 (combination of the numeric columns)",
                      yaxis_title="axis 2", height=600)
    return save_html(fig, "clusters")


def html_anomaly(d, feats, Xi, score, order, why_all):
    go, _ = _plotly()
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    names, _lc = _label_series(d)
    pts = PCA(n_components=2, random_state=0).fit_transform(StandardScaler().fit_transform(Xi)) if Xi.shape[1] > 1 \
        else np.column_stack([Xi[:, 0], score])
    top = set(int(i) for i in order)
    rest = [i for i in range(len(d)) if i not in top]
    if len(rest) > 3000:
        rest = sorted(np.random.default_rng(0).choice(rest, 3000, replace=False).tolist())
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=pts[rest, 0], y=pts[rest, 1], mode="markers", name="typical rows",
                             marker=dict(size=6, color="#b0b0b0", opacity=0.7),
                             text=[f"{names[i]}<br>unusualness {score[i]:.2f}" for i in rest],
                             hovertemplate="%{text}<extra></extra>"))
    fig.add_trace(go.Scatter(x=pts[list(order), 0], y=pts[list(order), 1], mode="markers+text", name="most unusual",
                             marker=dict(size=13, color="#d62728", line=dict(width=1, color="black")),
                             text=[str(names[i])[:22] for i in order], textposition="top center",
                             customdata=[f"{why}" for why in why_all],
                             hovertemplate="<b>%{text}</b><br>%{customdata}<extra></extra>"))
    fig.update_layout(title="Most unusual rows (red). Hover for exactly why", height=620,
                      xaxis_title="axis 1" if Xi.shape[1] > 1 else feats[0], yaxis_title="axis 2" if Xi.shape[1] > 1 else "unusualness")
    return save_html(fig, "anomalies")


def html_forecast(hist_idx, y, fut_idx, pred, lo, hi, x, label, agg):
    go, _ = _plotly()
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hist_idx, y=y, mode="lines+markers", name="history"))
    fig.add_trace(go.Scatter(x=fut_idx, y=hi, mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=fut_idx, y=lo, mode="lines", line=dict(width=0), fill="tonexty",
                             fillcolor="rgba(214,39,40,0.15)", name="95% range", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=fut_idx, y=pred, mode="lines+markers", name="forecast",
                             line=dict(color="#d62728", dash="dash"),
                             hovertemplate="%{x|%Y-%m-%d}<br>forecast %{y:,.4g}<extra></extra>"))
    fig.update_layout(title=f"{x} ({agg} per {label}): history and forecast", height=520, hovermode="x unified")
    return save_html(fig, "forecast_" + norm(x))


def explore(arg=""):
    """explore: ONE interactive page for any dataset. Pick the column in a dropdown above each chart."""
    if not need_df():
        return
    pl = _plotly()
    if pl is None:
        print("❌ Interactive charts need plotly. Run: pip install plotly")
        return
    go, msp = pl
    d = S.df
    ids = [c for c in d.columns if is_id_col(c)]
    nums = [c for c in d.columns if is_num(d[c]) and c not in ids and not _derived(d, c) and d[c].nunique() > 1][:25]
    cats = [c for c in d.columns if _is_text(d[c]) and 2 <= d[c].nunique() <= 15][:3]
    dates = list(d.select_dtypes("datetime").columns)
    labels, _lc = _label_series(d)

    panels = ["dist"]
    if len(nums) >= 2:
        panels.append("scatter")
    if nums and cats:
        panels.append("groups")
    if dates and nums:
        panels.append("time")
    R = len(panels)
    titles = {"dist": "Distribution: pick any column", "scatter": "Relationship: pick X and Y",
              "groups": "Compare groups: pick a number and a category", "time": "Over time: pick a number"}
    fig = msp(rows=R, cols=1, subplot_titles=[titles[p] for p in panels], vertical_spacing=min(0.12, 0.5 / R))
    groups = {}                                                   # panel -> list of (label, trace_index)

    def add(panel, label, trace):
        row = panels.index(panel) + 1
        trace.visible = not groups.get(panel)                    # only the first trace of a panel starts visible
        fig.add_trace(trace, row=row, col=1)
        groups.setdefault(panel, []).append((label, len(fig.data) - 1))

    def _interest(c):
        s = d[c]
        if is_id_col(c) or (_is_text(s) and s.nunique() > 0.9 * max(len(d), 1)):
            return 3                                              # IDs / titles: useless as a distribution
        return 0 if is_num(s) else 1 if _is_text(s) else 2

    for c in sorted(list(d.columns)[:60], key=_interest)[:40]:
        s = d[c]
        if pd.api.types.is_datetime64_any_dtype(s):
            if s.notna().any():
                vc = _period_counts(s)
                add("dist", f"{c} (rows over time)", go.Bar(x=vc.index.astype(str), y=vc.values, marker_color="#9467bd",
                                                           hovertemplate="%{x}<br>%{y} rows<extra></extra>"))
        elif is_num(s):
            if s.notna().any():
                add("dist", f"{c} (number)", _hist_bar(go, s))
        elif s.notna().any():
            vc = s.value_counts().head(15).sort_values()
            add("dist", f"{c} (top values)", go.Bar(y=[str(v)[:30] for v in vc.index], x=vc.values, orientation="h",
                                                   marker_color="#2ca02c",
                                                   hovertemplate="%{y}<br>%{x} rows<extra></extra>"))
    sc_idx = None
    if "scatter" in panels:
        smp = d.sample(min(len(d), 4000), random_state=0) if len(d) > 4000 else d
        lab = pd.Series(labels, index=d.index).loc[smp.index].to_numpy()
        Scatter = go.Scattergl if len(smp) > 2000 else go.Scatter
        fig.add_trace(Scatter(x=smp[nums[0]], y=smp[nums[1]], mode="markers", text=lab,
                              marker=dict(size=7, opacity=0.6), name="rows",
                              hovertemplate="%{text}<br>x = %{x:,.4g}<br>y = %{y:,.4g}<extra></extra>"),
                      row=panels.index("scatter") + 1, col=1)
        sc_idx = len(fig.data) - 1
    if "groups" in panels:
        for nname in nums[:6]:
            for cname in cats:
                g = d.groupby(cname)[nname].agg(["mean", "count"]).dropna().sort_values("mean")
                add("groups", f"average {nname} by {cname}",
                    go.Bar(x=[str(v)[:25] for v in g.index], y=g["mean"], customdata=g["count"], marker_color="#ff7f0e",
                           hovertemplate="<b>%{x}</b><br>average = %{y:,.4g}<br>n = %{customdata}<extra></extra>"))
    if "time" in panels:
        dc = dates[0]
        freq = "M" if d[dc].nunique() > 12 else "D"
        for nname in nums[:8]:
            g = d.dropna(subset=[dc]).groupby(d[dc].dt.to_period(freq))[nname].agg(["mean", "count"])
            add("time", f"average {nname} over {dc}",
                go.Scatter(x=g.index.astype(str), y=g["mean"], mode="lines+markers", customdata=g["count"],
                           hovertemplate="%{x}<br>average = %{y:,.4g}<br>n = %{customdata}<extra></extra>"))

    def axis(prefix, row):
        return prefix if row == 1 else f"{prefix}{row}"

    menus = []                                                     # kept in on-page order (top to bottom)
    for panel, items in groups.items():
        if not items:
            continue
        row = panels.index(panel) + 1
        top = fig.layout[axis("yaxis", row)].domain[1]
        idxs = [i for _, i in items]
        buttons = [dict(label=lab[:42], method="restyle",
                        args=[{"visible": [i == j for j in idxs]}, idxs]) for lab, i in items]
        menus.append((row, dict(type="dropdown", direction="down", buttons=buttons, x=0.0, xanchor="left",
                                y=top + 0.045, yanchor="bottom", showactive=True, bgcolor="#f0f4ff")))
    if sc_idx is not None:
        row = panels.index("scatter") + 1
        top = fig.layout[axis("yaxis", row)].domain[1]
        smp = d.sample(min(len(d), 4000), random_state=0) if len(d) > 4000 else d
        bx = [dict(label="X: " + c[:36], method="update",
                   args=[{"x": [smp[c].tolist()]}, {f"{axis('xaxis', row)}.title.text": c}, [sc_idx]]) for c in nums]
        by = [dict(label="Y: " + c[:36], method="update",
                   args=[{"y": [smp[c].tolist()]}, {f"{axis('yaxis', row)}.title.text": c}, [sc_idx]]) for c in nums]
        menus.append((row, dict(type="dropdown", direction="down", buttons=bx, x=0.0, xanchor="left", y=top + 0.045,
                                yanchor="bottom", showactive=True, bgcolor="#f0f4ff")))
        menus.append((row + 0.5, dict(type="dropdown", direction="down", buttons=by, x=0.30, xanchor="left",
                                      y=top + 0.045, yanchor="bottom", showactive=True, bgcolor="#f0f4ff", active=1)))
        fig.update_xaxes(title_text=nums[0], row=row, col=1)
        fig.update_yaxes(title_text=nums[1], row=row, col=1)
    menus = [m for _, m in sorted(menus, key=lambda t: t[0])]
    fig.update_layout(updatemenus=menus, showlegend=False, height=480 * R + 160, margin=dict(t=170, l=60, r=30, b=50))
    top1 = fig.layout["yaxis"].domain[1]
    fig.add_annotation(text=f"<b>Explore</b>: {len(d):,} rows x {len(d.columns)} columns. "
                            f"Use the dropdowns above each chart; hover points for details.",
                       xref="paper", yref="paper", x=0.30, y=top1 + 0.045, xanchor="left", yanchor="bottom",
                       showarrow=False, font=dict(size=14))
    return save_html(fig, "explore")


# ================================================================ loading
def readfile(path, show=False):
    try:
        full = resolve(path)
    except PathJailError as e:
        print(f"❌ {e}")
        return None
    if not os.path.exists(full):
        print(f"❌ File not found: {full}")
        return None
    try:
        with open(full, "r", encoding="utf-8", errors="ignore") as f:
            content = f.read()
        if show:
            print(content[:3000])
        return content
    except Exception as e:
        print(f"❌ Failed to read file: {e}")
        return None


def load(path, clean=False):
    cleaned = clean_input_path(path)
    if cleaned.lower().endswith(TEXT_EXTS):
        content = readfile(cleaned)
        if content:
            print(content[:1500])
            print("\n💡 Suggestion: type 'clean' to process this text file.")
        return
    try:
        full = resolve(cleaned)
    except PathJailError as e:
        print(f"❌ {e}")
        return
    if not os.path.exists(full):
        print(f"❌ File not found: {full}")
        return
    log = []
    try:
        d = robust_read(full, log, S.skip_rows, S.sheet_name)
        raw_rows = len(d)
        d = to_numeric_cols(d, log, soft=clean)
        if clean:
            for _ in range(3):
                n_log = len(log)
                d = smart_clean(d, log)
                d = to_numeric_cols(d, log, soft=True)
                if len(log) == n_log:
                    break
            log[:] = list(dict.fromkeys(log))                 # repeated passes must not repeat the same message
        d.attrs["typed"] = True
        snap()
        S.df = d
    except Exception as e:
        print(f"❌ Load failed: {e}")
        return
    if clean:
        print(f"🧼 Cleaned: {raw_rows} rows in, {len(S.df)} out, {len(S.df.columns)} columns.")
    else:
        print(f"📊 Loaded dataset: {len(S.df)} rows x {len(S.df.columns)} columns")
    for line in log:
        print("   •", line)
    show_overview()
    if clean:
        print_quality(S.df, brief=True)
        print("\n💡 Next: 'insights' for findings, or just ask a question.")
    else:
        print("\n💡 'quality' lists data problems, 'autoclean' fixes them, 'insights' finds patterns.")


def dclean(path):
    load(path, clean=True)


def autoclean():
    """Clean the dataset that is already loaded."""
    if not need_df():
        return
    snap()
    log = []
    before = len(S.df)
    d = to_numeric_cols(S.df.copy(), log, soft=True)
    d = smart_clean(d, log)
    d.attrs["typed"] = True
    S.df = d
    print(f"🧼 Cleaned: {before} rows in, {len(S.df)} out.")
    for line in log:
        print("   •", line)
    if not log:
        print("   Nothing to fix.")
    print_quality(S.df, brief=True)


# ================================================================ asking questions
AGG = {"average": "mean", "avg": "mean", "mean": "mean", "total": "sum", "sum": "sum",
       "max": "max", "maximum": "max", "highest": "max", "min": "min", "minimum": "min",
       "lowest": "min", "median": "median"}


def _find_value_col(text):
    """Find a categorical column that contains `text` as one of its values."""
    t = text.strip().lower()
    for c in S.df.columns:
        if _is_text(S.df[c]) and S.df[c].nunique() <= 200:
            for v in S.df[c].dropna().unique():
                if str(v).lower() == t:
                    return c, v
    return None, None


_OP_ALIAS = {"is": "==", "=": "==", "==": "==", "is not": "!=", "!=": "!=", "above": ">", "over": ">",
             "greater than": ">", ">": ">", "below": "<", "under": "<", "less than": "<", "<": "<",
             ">=": ">=", "<=": "<=", "contains": "contains"}
_NULLWORDS = {"null", "nan", "none", "missing", "empty", "blank", "na", "n/a"}
_OPS_RE = r"(is not|is|==|=|!=|>=|<=|>|<|above|below|over|under|greater than|less than|contains)"


def _row_filter(col, op, val):
    """Boolean mask for 'where <col> <op> <val>'; None if it cannot be applied. 'null' means missing."""
    s = S.df[col]
    o = _OP_ALIAS[op.lower()]
    if val.lower() in _NULLWORDS:
        return s.isna() if o == "==" else s.notna() if o == "!=" else None
    if o == "contains":
        return s.astype(str).str.contains(re.escape(val), case=False, na=False)
    cmp_ops = {"==": lambda a, b: a == b, "!=": lambda a, b: a != b, ">": lambda a, b: a > b,
               "<": lambda a, b: a < b, ">=": lambda a, b: a >= b, "<=": lambda a, b: a <= b}
    if is_num(s):
        x = parse_num(val)
        return None if np.isnan(x) else cmp_ops[o](s, x)
    if pd.api.types.is_datetime64_any_dtype(s):
        t = pd.to_datetime(val, errors="coerce")
        return None if pd.isna(t) else cmp_ops[o](s, t)
    low, v = s.astype(str).str.lower(), val.lower()
    if o == "==":
        return low == v
    if o == "!=":
        return (low != v) & s.notna()
    return None


def quick_answer(q):
    """Rule-based answers for the common analyst questions (no LLM needed). True if handled."""
    q = q.strip().rstrip("?.! ")
    if _group_count(q):
        return True
    if _compare(q):
        return True
    if _rate_share(q):
        return True
    # 'show rows where price is null' / 'count rows where rating > 8' are FILTERS, not a missing-value summary
    counting = re.match(r"^(?:how many|count)\b", q, re.I)
    if counting:
        body = re.sub(r"^(?:how many|count)\s+(?:\w+\s+)?(?:rows\s+)?", "", q, flags=re.I)
    else:
        body = re.sub(r"^(?:(?:show|list|find|get|display)\s+(?:me\s+)?)?(?:all\s+)?(?:the\s+)?(?:\w+\s+)?"
                      r"(?=(?:where|with|whose)\b)", "", q, flags=re.I)
    mm = re.match(r"^(?:where|with|whose)\s+(.+)$", body, re.I)
    if mm and re.search(r"\s(?:and|or)\s", mm.group(1), re.I):
        mask = _multi_filter(mm.group(1))
        if mask is None:
            return False
        if counting:
            set_last(pd.DataFrame({"matching_rows": [int(mask.sum())], "total_rows": [len(S.df)]}))
        else:
            print(f"{int(mask.sum())} of {len(S.df)} rows match")
            set_last(S.df[mask].reset_index(drop=True))
        return True
    mw = re.match(rf"^(?:where|with|whose)\s+(.+?)\s+{_OPS_RE}\s+(.+)$", body, re.I)
    if mw:
        col = find_col(mw.group(1))
        mask = _row_filter(col, mw.group(2), mw.group(3).strip().strip("'\"")) if col else None
        if mask is not None:
            if counting:
                set_last(pd.DataFrame({"matching_rows": [int(mask.sum())], "total_rows": [len(S.df)]}))
            else:
                print(f"{int(mask.sum())} of {len(S.df)} rows match")
                set_last(S.df[mask].reset_index(drop=True))
            return True
    m = re.match(r"^(average|avg|mean|total|sum|max|maximum|highest|min|minimum|lowest|median)\s+"
                 r"(?:of\s+)?(.+?)\s+(?:by|per|for each|grouped by)\s+(.+)$", q, re.I)
    if m:
        x, g = find_col(m.group(2)), find_col(m.group(3))
        if x and g and is_num(S.df[x]):
            fn = AGG[m.group(1).lower()]
            res = S.df.groupby(g)[x].agg(fn).reset_index().sort_values(x, ascending=False)
            set_last(res.reset_index(drop=True))
            return True
    m = re.match(r"^how many\s+(.+?)\s+(?:items|rows|records|products|entries)?\s*(?:per|by)\s+(.+)$", q, re.I)
    if m:
        col, val = _find_value_col(m.group(1))
        g = find_col(m.group(2))
        if col and g:
            res = S.df[S.df[col] == val].groupby(g).size().reset_index(name="count")
            set_last(res.sort_values("count", ascending=False).reset_index(drop=True))
            return True
    m = re.match(r"^(?:count|number of rows|rows|how many rows|how many)\s*(?:of\s+)?(?:by|per)\s+(.+)$", q, re.I)
    if m:
        g = find_col(m.group(1))
        if g:
            set_last(S.df[g].value_counts(dropna=False).rename_axis(g).reset_index(name="count"))
            return True
    m = re.match(r"^(?:top|most common)\s+(\d+)?\s*(.+)$", q, re.I)
    if m:
        g = find_col(m.group(2))
        if g:
            k = int(m.group(1) or 10)
            set_last(S.df[g].value_counts().head(k).rename_axis(g).reset_index(name="count"))
            return True
    m = re.match(r"^(?:how many|count)\s+(?:rows\s+)?(?:have|with|has)?\s*(?:a\s+|an\s+)?"
                 r"(?:null|missing|empty|blank)\s+(.+)$", q, re.I)
    if m:
        c = find_col(m.group(1))
        if c:
            k = int(S.df[c].isna().sum())
            set_last(pd.DataFrame({"column": [c], "missing": [k], "percent": [round(100 * k / max(len(S.df), 1), 1)]}))
            return True
    if re.match(r"^(?:missing|nulls?|missing values|show missing)$", q, re.I):
        t = S.df.isna().sum().rename("missing").reset_index().rename(columns={"index": "column"})
        t["percent"] = (100 * t["missing"] / max(len(S.df), 1)).round(1)
        set_last(t.sort_values("missing", ascending=False).reset_index(drop=True))
        return True
    m = re.match(r"^(?:unique|distinct)\s+(.+)$", q, re.I)
    if m:
        c = find_col(m.group(1))
        if c:
            set_last(pd.DataFrame({c: S.df[c].dropna().unique()[:100]}))
            return True
    m = re.match(r"^(?:correlation|corr)\s+(?:between\s+)?(.+?)\s+(?:and|vs|with)\s+(.+)$", q, re.I)
    if m:
        a, b = find_col(m.group(1)), find_col(m.group(2))
        if a and b and is_num(S.df[a]) and is_num(S.df[b]):
            t = S.df[[a, b]].dropna()
            set_last(pd.DataFrame({"pair": [f"{a} vs {b}"], "r": [round(t[a].corr(t[b]), 3)], "n": [len(t)]}))
            return True
    m = re.match(r"^(?:describe|summary|stats|statistics)\s+(.+)$", q, re.I)
    if m:
        c = find_col(m.group(1))
        if c:
            set_last(S.df[c].describe())
            return True
    if re.match(r"^how many rows$|^(?:row count|size|shape)$", q, re.I):
        set_last(pd.DataFrame({"rows": [len(S.df)], "columns": [len(S.df.columns)]}))
        return True
    return False


_SMALL_NUMS = {w: float(i) for i, w in enumerate("zero one two three four five six seven eight nine ten".split())}
_GROUP_COUNT_RE = re.compile(r"^how many\s+(.+?)\s+(?:have|has|had|with)\s+(more than|over|above|at least|less than|fewer than|under|below|exactly)\s+"
                             r"(\d+(?:\.\d+)?|zero|one|two|three|four|five|six|seven|eight|nine|ten)\b", re.I)
_GC_OPS = {"more than": lambda a, b: a > b, "over": lambda a, b: a > b, "above": lambda a, b: a > b,
           "at least": lambda a, b: a >= b, "less than": lambda a, b: a < b, "fewer than": lambda a, b: a < b,
           "under": lambda a, b: a < b, "below": lambda a, b: a < b, "exactly": lambda a, b: a == b}


def _entity_col(text):
    """'members' -> member_id, 'customers' -> customer, 'companies' -> company_id; numeric IDs are allowed."""
    t = text.strip()
    sing = t[:-3] + "y" if t.lower().endswith("ies") else re.sub(r"s$", "", t, flags=re.I)
    for cand in (t, sing, f"{sing} id", f"{sing} code", f"{sing} number"):
        c = _strict_col(cand)
        if c and (not is_num(S.df[c]) or is_id_col(c)):
            return c
    return None


def _group_count(q):
    """'how many farmers have more than 5 deliveries' -> number of distinct farmers (not rows)."""
    m = _GROUP_COUNT_RE.match(q)
    if not m:
        return False
    col = _entity_col(m.group(1))
    if not col:
        return False
    counts = S.df[col].value_counts()
    lim = m.group(3).lower()
    lim = _SMALL_NUMS[lim] if lim in _SMALL_NUMS else float(lim)
    n = int(_GC_OPS[m.group(2).lower()](counts, lim).sum())
    set_last(pd.DataFrame({"result": [n]}))
    return True


_COMPARE_RE = re.compile(r"^compare\s+(average|avg|mean|total|sum|max|maximum|min|minimum|median)\s+(?:of\s+)?(.+?)\s+"
                         r"(?:between|for|of)\s+(.+?)\s+(?:and|vs\.?|versus)\s+(.+)$", re.I)


def _compare(q):
    """'compare average price between Paid and Unpaid' -> one row per group, with median and row count."""
    m = _COMPARE_RE.match(q)
    if not m:
        return False
    x = find_col(m.group(2))
    if not x or not is_num(S.df[x]):
        return False
    ca, va = _find_value_col(m.group(3))
    cb, vb = _find_value_col(m.group(4))
    if not ca or ca != cb:
        return False
    word = m.group(1).lower()
    g = S.df[S.df[ca].isin([va, vb])].groupby(ca)[x]
    res = pd.DataFrame({word: g.agg(AGG[word])})
    if AGG[word] == "mean":
        res["median"] = g.median()
    res["values"] = g.count()
    set_last(res.reset_index())
    return True


_COND_RE = re.compile(rf"^(.+?)\s+{_OPS_RE}\s+(.+)$", re.I)


def _multi_filter(text):
    """Mask for 'a is X and b > 5' / 'region is A or B'. None when it cannot be read safely."""
    pieces = re.split(r"\s+(and|or)\s+", text.strip(), flags=re.I)
    mask, join, last = None, None, None
    for i, piece in enumerate(pieces):
        if i % 2 == 1:
            join = piece.lower()
            continue
        piece = piece.strip()
        mc = _COND_RE.match(piece)
        if mc:
            col = find_col(mc.group(1))
            if not col:
                return None
            cur = _row_filter(col, mc.group(2), mc.group(3).strip().strip("'\""))
            last = (col, mc.group(2))
        elif last is not None and join == "or" and _OP_ALIAS[last[1].lower()] == "==":
            cur = _row_filter(last[0], last[1], piece.strip("'\""))
        else:
            return None
        if cur is None:
            return None
        mask = cur if mask is None else ((mask & cur) if join == "and" else (mask | cur))
    return mask


def _llm_context():
    lines = []
    for c in S.df.columns:
        info = f"- {c} ({S.df[c].dtype})"
        if _is_text(S.df[c]) and 1 < S.df[c].nunique() <= 12:
            info += " values: " + ", ".join(map(repr, S.df[c].dropna().unique()[:12]))
        lines.append(info)
    return "Columns:\n" + "\n".join(lines) + "\n\nSample rows:\n" + S.df.head(3).to_string()


_RATE_W = r"(?:rate|share|proportion|percentage|ratio)"
_RATE_RE1 = re.compile(rf"^(?:which|what)\s+(.+?)\s+(?:has|have|had|shows?|recorded|with)\s+the\s+"
                       rf"(highest|lowest|largest|smallest|biggest|greatest|best|worst)\s+(.+?)\s+{_RATE_W}$", re.I)
_RATE_RE2 = re.compile(rf"^(?:what\s+is\s+the\s+|show\s+(?:me\s+)?the\s+)?(.+?)\s+{_RATE_W}\s+(?:by|per|for each|across|in each)\s+(.+)$", re.I)


def _stem(w):
    return re.sub(r"(ed|ing|ion|s|d)$", "", w.lower().strip())


def _find_rate_value(word, skip_col):
    """Find the single categorical column holding a value that matches `word` ('default' -> 'Defaulted')."""
    w = word.lower().strip()
    if len(w) < 3:
        return None, None
    hits = []
    for c in S.df.columns:
        if c == skip_col or not _is_text(S.df[c]) or S.df[c].nunique() > 50:
            continue
        for v in S.df[c].dropna().unique():
            lv = str(v).lower()
            if lv == w or _stem(lv) == _stem(w) or (len(w) >= 4 and lv.startswith(w)):
                hits.append((c, v))
    return (hits[0] if len(hits) == 1 else (None, None))


def _rate_share(q):
    """'which branch has the highest default rate' / 'default rate by branch' -> share of rows per group, not a row count."""
    m1, m2 = _RATE_RE1.match(q), _RATE_RE2.match(q)
    if m1:
        gtxt, direction, word = m1.group(1), m1.group(2).lower(), m1.group(3)
    elif m2:
        word, gtxt, direction = m2.group(1), m2.group(2), "highest"
    else:
        return False
    g = _strict_col(gtxt)
    if not g or (is_num(S.df[g]) and S.df[g].nunique() > 20):
        return False
    vc, v = _find_rate_value(word, g)
    if vc is None:
        return False
    stats = (S.df[vc] == v).groupby(S.df[g]).agg(["mean", "sum", "count"])
    out = pd.DataFrame({g: stats.index, f"{v}_rate_pct": (stats["mean"] * 100).round(2).to_numpy(),
                        f"{v}_rows": stats["sum"].astype(int).to_numpy(), "total_rows": stats["count"].to_numpy()})
    out = out.sort_values(f"{v}_rate_pct", ascending=direction in ("lowest", "smallest")).reset_index(drop=True)
    set_last(out)
    if out["total_rows"].iloc[0] < 10:
        print(f"   note: the top group ({out[g].iloc[0]!r}) has only {int(out['total_rows'].iloc[0])} rows, so its rate is not reliable")
    return True


_DERIVE = {"minus": lambda a, b: a - b, "plus": lambda a, b: a + b, "times": lambda a, b: a * b,
           "div": lambda a, b: np.where(b == 0, np.nan, a / b)}
_OPWORD = {"minus": "minus", "less": "minus", "plus": "plus", "times": "times", "multiplied by": "times",
           "divided by": "div", "-": "minus", "+": "plus", "*": "times", "/": "div"}
_DERIVED_RE = re.compile(r"\b([A-Za-z_]\w*)(?:\s+(minus|less|plus|times|multiplied by|divided by)\s+|\s+([-+*/])\s+)([A-Za-z_]\w*)\b", re.I)


def _strict_col(name):
    n = norm(name)
    for c in S.df.columns:
        if norm(c) == n or norm(c).rstrip("s") == n.rstrip("s"):
            return c
    return None


def _inject_derived(q):
    """'(amount minus repaid)' -> a temporary column 'amount_minus_repaid' the model can use in one simple step."""
    added = []

    def repl(m):
        a, word, sym, b = m.group(1), m.group(2), m.group(3), m.group(4)
        ca, cb = _strict_col(a), _strict_col(b)
        if not ca or not cb or ca == cb or not is_num(S.df[ca]) or not is_num(S.df[cb]):
            return m.group(0)
        op = _OPWORD[(word or sym).lower()]
        name = f"{ca}_{op}_{cb}"
        if name not in S.df.columns:
            S.df[name] = _DERIVE[op](S.df[ca].astype(float), S.df[cb].astype(float))
            added.append(name)
        return name
    return _DERIVED_RE.sub(repl, q), added


def _implausible(res, q):
    """Return a reason when a model answer cannot be right, so the model gets another try."""
    ql = q.lower()
    if isinstance(res, (pd.Series, pd.DataFrame)):
        if res.size >= 4 and float(res.isna().to_numpy().mean()) > 0.3:
            return ("most of the result is NaN, so columns or groups were not aligned; compute on one DataFrame "
                    "so rows line up, then aggregate")
        listing = re.search(r"\b(by|per|each|every|top|bottom|list|show|rows|all)\b", ql)
        if len(res) > 50 and re.search(r"\b(total|sum|average|mean|how many|count|highest|lowest|maximum|minimum)\b", ql) and not listing:
            return f"the question asks for one number or name but the result has {len(res)} rows; aggregate it"
        return None
    try:
        v = float(res)
    except (TypeError, ValueError):
        return None
    if np.isnan(v):
        return "the result is NaN; filter or aggregate the right column"
    if v < 0 and re.match(r"^(how many|count|number of)\b", ql):
        return "a count cannot be negative; use value_counts, nunique or len"
    return None


def ask(q):
    if not need_df():
        return
    q2, added = _inject_derived(q)
    try:
        _ask_core(q2)
    finally:
        S.df.drop(columns=added, errors="ignore", inplace=True)


def _ask_core(q):
    if not need_df():
        return
    if quick_answer(q):
        return
    system = ("You write pandas code. A DataFrame named df already exists; pd and np are imported. "
              "Use the exact column names given. Store the final answer in a variable named result "
              "(a DataFrame, Series or value). Do not import anything, read files or print. "
              "When asked how many of something (customers, products), count distinct values, not rows. "
              "When asked which or what is the top, return the name, not the count. "
              "If a derived column such as a_minus_b or a_div_b is listed in Columns, use it directly. "
              "When combining columns, work on one DataFrame so rows stay aligned; never subtract or divide two "
              "separately filtered columns. A rate is a share of rows within each group, not a count. "
              "Return only one python code block.\n"
              "Task: average price by category\n"
              "result = df.groupby('category')['price'].mean().reset_index()\n"
              "Task: rows where status is Out of Stock\n"
              "result = df[df['status'] == 'Out of Stock']\n"
              "Task: top 5 suppliers by total quantity\n"
              "result = df.groupby('supplier')['quantity'].sum().nlargest(5).reset_index()\n"
              "Task: how many missing values in each column\n"
              "result = df.isna().sum().reset_index(name='missing')\n"
              "Task: monthly total of sales\n"
              "result = df.groupby(df['date'].dt.to_period('M'))['sales'].sum().reset_index()\n"
              "Task: how many products have more than 3 orders\n"
              "result = int((df['product'].value_counts() > 3).sum())\n"
              "Task: what is the third most common supplier\n"
              "result = df['supplier'].value_counts().index[2]\n"
              "Task: which product has the highest total cost (quantity times unit_price)\n"
              "result = (df['quantity'] * df['unit_price']).groupby(df['product']).sum().idxmax()\n"
              "Task: which supplier made the largest single order (quantity)\n"
              "result = df.loc[df['quantity'].idxmax(), 'supplier']\n"
              "Task: total of price_minus_cost for Open orders\n"
              "result = df[df['status'] == 'Open']['price_minus_cost'].sum()\n"
              "Task: which category has the highest average cost_div_price\n"
              "result = df.groupby('category')['cost_div_price'].mean().idxmax()\n"
              "Task: which region has the highest cancel rate\n"
              "result = (df['status'] == 'Cancelled').groupby(df['region']).mean().idxmax()\n"
              "Task: among Paid orders which region has the largest total revenue\n"
              "result = df[df['status'] == 'Paid'].groupby('region')['revenue'].sum().idxmax()\n"
              "Task: average score of Paid orders\n"
              "result = df[df['status'] == 'Paid']['score'].mean()\n")
    prompt = f"{_llm_context()}\n\nTask: {q}"
    err = None
    for attempt in range(3):
        msg = prompt if err is None else f"{prompt}\n\nYour previous code failed with: {err}\nFix it."
        code = extract_code(chat(CODE_MODEL, system, msg))
        if not code:
            return
        code = re.sub(r"(?m)^\s*(?:import|from)\s+.*$", "", code)
        ok, problems = safe_code(code)
        if not ok:
            err = "blocked: " + "; ".join(problems)
            continue
        try:
            ns = run_sandboxed(code, {"df": S.df.copy(), "pd": pd, "np": np})
            if "result" not in ns:
                err = "no variable named result was created"
                continue
            bad = _implausible(ns["result"], q)
            if bad:
                err = bad
                continue
            set_last(ns["result"])
            print("   code used: " + " ; ".join(ln.strip() for ln in code.splitlines() if ln.strip()))
            return
        except Exception as e:
            err = f"{type(e).__name__}: {e}"
    print(f"❌ Could not answer that after 3 tries ({err}). Try rephrasing, or use: sql <query>")


_SQL_SYSTEM = ("You write DuckDB SQL. The table is named df. Use the exact column names given and wrap any "
               "name containing spaces in double quotes. Output one SELECT query only, no explanation.\n"
               "Task: average price by category\n"
               "SELECT category, AVG(price) AS avg_price FROM df GROUP BY category ORDER BY avg_price DESC\n"
               "Task: how many rows per status\n"
               "SELECT status, COUNT(*) AS n FROM df GROUP BY status ORDER BY n DESC\n"
               "Task: top 5 suppliers by total quantity\n"
               "SELECT supplier, SUM(quantity) AS total FROM df GROUP BY supplier ORDER BY total DESC LIMIT 5\n"
               "Task: rows where rating is above 8\n"
               "SELECT * FROM df WHERE rating > 8\n"
               "Task: monthly total of sales\n"
               "SELECT strftime(order_date, '%Y-%m') AS month, SUM(sales) AS total FROM df GROUP BY month ORDER BY month\n")


def sql(arg):
    if not need_df():
        return
    try:
        import duckdb
    except ImportError:
        print("❌ duckdb is not installed. Run: pip install duckdb")
        return
    q = arg.strip()
    con = duckdb.connect()
    con.register("df", S.df)
    if re.match(r"(?is)^(select|with|from)\b", q):
        try:
            S.last = con.execute(q).df()
            print(S.last.head(20).to_string())
        except Exception as e:
            print(f"❌ SQL error: {e}")
        return
    con.execute("SET enable_external_access=false")
    task, err = q, None
    for attempt in range(3):
        msg = f"{_llm_context()}\n\nTask: {task}"
        if err is not None:
            msg += f"\n\nYour previous query failed with: {err}\nFix it."
        q = extract_code(chat(CODE_MODEL, _SQL_SYSTEM, msg))
        if not q:
            return
        if not re.match(r"(?is)^(select|with|from)\b", q):
            err = "the query must start with SELECT or WITH"
            continue
        try:
            S.last = con.execute(q).df()
            print(f"SQL used: {q}")
            print(S.last.head(20).to_string())
            return
        except Exception as e:
            err = str(e).splitlines()[0]
    print(f"❌ Could not write a working query after 3 tries ({err}). Try rephrasing, or write it yourself: sql SELECT ...")


def plot(q):
    if not need_df():
        return
    out_png = (OUT_DIR + "\\latest_plot.png").replace("\\", "/")
    system = ("You write python code using matplotlib.plt to visualize data. "
              "A DataFrame named df already exists; pd and np are imported. "
              "Do NOT call plt.show(). Save with: "
              f"plt.savefig('{out_png}', bbox_inches='tight'). "
              "Output only one python code block, no explanation.")
    code = extract_code(chat(CODE_MODEL, system, f"{_llm_context()}\n\nVisualization Request: {q}"))
    if not code:
        return
    code = re.sub(r"(?m)^\s*(?:import|from)\s+.*$", "", code)
    ok, problems = safe_code(code, savefig_path=out_png)
    if not ok:
        print(f"❌ The generated code was blocked ({'; '.join(problems)}), so I did not run it.")
        return
    try:
        os.makedirs(OUT_DIR, exist_ok=True)
        plt.close("all")
        run_sandboxed(code, {"df": S.df.copy(), "pd": pd, "np": np, "plt": plt})
        plt.close("all")
        png = os.path.join(OUT_DIR, "latest_plot.png")
        if os.path.exists(png):
            print(f"📊 Chart saved to: {png}")
            open_image(png)
        else:
            print("❌ The model's code ran but did not save a chart. Try 'viz <col> by <col>'.")
    except Exception as e:
        print(f"❌ Plotting failed: {e}   (try: viz <column> | viz <num> by <cat> | viz <num> vs <num>)")


# ================================================================ editing the data
def save(name):
    if S.last is None:
        print("❌ Nothing to save yet. Run a query first.")
        return
    if not name:
        print("❌ Give a file name, e.g. save result.xlsx")
        return
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, os.path.basename(clean_input_path(name)))
    out = pd.DataFrame(S.last)
    try:
        if path.lower().endswith(".xlsx"):
            out.to_excel(path, index=False)
        else:
            out.to_csv(path, index=False)
        print("💾 Saved to", path)
    except Exception as e:
        print(f"❌ Save failed: {e}")


def fill(arg):
    """fill all | fill <col> [median|mean|mode|zero|ffill|<value>]"""
    if not need_df():
        return
    toks = arg.split()
    if not toks:
        print("Usage: fill all | fill <column> median|mean|mode|zero|ffill|<value>")
        return
    snap()
    if toks[0].lower() == "all":
        for c in S.df.columns:
            k = int(S.df[c].isna().sum())
            if not k:
                continue
            if is_num(S.df[c]):
                S.df[c] = S.df[c].fillna(S.df[c].median())
                print(f"   '{c}': {k} filled with median")
            elif _is_text(S.df[c]):
                S.df[c] = S.df[c].fillna("Unknown")
                print(f"   '{c}': {k} filled with 'Unknown'")
            else:
                print(f"   '{c}': {k} missing left as is (not inventing dates)")
        print("⚠️  Filling hides uncertainty: results now partly rest on estimated values.")
        return
    c = find_col(toks[0])
    if c is None:
        print(f"❌ No column '{toks[0]}'.")
        return
    how = " ".join(toks[1:]) or ("median" if is_num(S.df[c]) else "mode")
    k = int(S.df[c].isna().sum())
    h = how.lower()
    try:
        if h == "median":
            S.df[c] = S.df[c].fillna(S.df[c].median())
        elif h == "mean":
            S.df[c] = S.df[c].fillna(S.df[c].mean())
        elif h == "mode":
            S.df[c] = S.df[c].fillna(S.df[c].mode().iloc[0])
        elif h == "zero":
            S.df[c] = S.df[c].fillna(0)
        elif h == "ffill":
            S.df[c] = S.df[c].ffill()
        else:
            val = parse_num(how) if is_num(S.df[c]) else how
            S.df[c] = S.df[c].fillna(val)
        print(f"   '{c}': {k} missing values filled using {how}")
    except Exception as e:
        print(f"❌ Fill failed: {e}")


def drop_cols(arg):
    if not need_df():
        return
    cols = [find_col(x) for x in re.split(r"[,\s]+", arg.strip()) if x]
    bad = [x for x, c in zip(re.split(r"[,\s]+", arg.strip()), cols) if c is None]
    cols = [c for c in cols if c]
    if bad:
        print("❌ Unknown column(s):", ", ".join(bad))
    if cols:
        snap()
        S.df = S.df.drop(columns=cols)
        print(f"Dropped: {', '.join(cols)}")


def dropna_rows(arg):
    if not need_df():
        return
    cols = [find_col(x) for x in re.split(r"[,\s]+", arg.strip()) if x] or list(S.df.columns)
    cols = [c for c in cols if c]
    snap()
    n0 = len(S.df)
    S.df = S.df.dropna(subset=cols).reset_index(drop=True)
    print(f"Dropped {n0 - len(S.df)} rows with missing values in: {', '.join(cols)}. {len(S.df)} rows left.")


# ================================================================ models: predict / cluster / anomaly / forecast
def _need_sklearn():
    try:
        import sklearn  # noqa: F401
    except ImportError:
        print("❌ scikit-learn is not installed. Run: pip install scikit-learn")
        return False
    warnings.filterwarnings("ignore", message=".*sklearn.utils.parallel.delayed.*")
    warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")
    warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")
    return True


def bounded_predict(pred, y):
    """Guardrail: a quantity that is never negative in the data is never predicted negative."""
    pred = np.asarray(pred, dtype=float)
    return np.clip(pred, 0, None) if float(np.nanmin(np.asarray(y, dtype=float))) >= 0 else pred


def _model_features(d):
    """Numeric columns usable for clustering / anomaly detection (explicit list of real column names)."""
    return [c for c in d.columns if is_num(d[c]) and not is_id_col(c) and d[c].nunique() > 1
            and not _derived(d, c)]


def build_features(d, target=None):
    """Turn a table into a numeric matrix. Returns (X, source, notes, skipped) where `source` maps every
    matrix column back to the real column it came from, so explanations never depend on column order."""
    X = pd.DataFrame(index=d.index)
    source, notes, skipped = {}, [], []
    tnum = d[target].astype(float) if target is not None and is_num(d[target]) else None
    for c in d.columns:
        if c == target or is_id_col(c):
            continue
        s = d[c]
        if is_num(s):
            if s.nunique() < 2:
                continue
            if target is not None and _base(c) == _base(target):
                skipped.append(f"{c} (same measurement as the target)")
                continue
            X[c] = s.astype(float)
            source[c] = c
        elif pd.api.types.is_datetime64_any_dtype(s):
            name = f"{c} (year)"
            X[name] = s.dt.year + (s.dt.dayofyear - 1) / 366.0
            source[name] = c
        elif _is_text(s):
            nu = s.nunique()
            if nu < 2:
                continue
            if s.dropna().astype(str).str.contains(",").mean() >= 0.3:      # 'Crime, Drama' style lists
                parts = s.fillna("").astype(str).str.split(r"\s*,\s*")
                top = pd.Series([x for lst in parts for x in lst if x]).value_counts().head(10).index
                for g in top:
                    name = f"{c}: {g}"
                    X[name] = parts.map(lambda lst, g=g: int(g in lst)).astype(float)
                    source[name] = c
                notes.append(f"'{c}' split into {len(top)} yes/no columns")
            elif nu <= 30:
                for g in s.value_counts().head(12).index:
                    name = f"{c} = {g}"
                    X[name] = (s == g).astype(float)
                    source[name] = c
            else:
                skipped.append(f"{c} (free text / too many different values)")
    X = X.dropna(axis=1, how="all")
    if tnum is not None:                                                    # leakage guard
        for name in list(X.columns):
            r = X[name].corr(tnum) if X[name].nunique() > 1 else np.nan
            if pd.notna(r) and abs(r) >= 0.98:
                skipped.append(f"{name} (almost identical to the target, r={r:.2f})")
                X = X.drop(columns=name)
                source.pop(name, None)
    return X, source, notes, skipped


def _make_models(kind, n=0):
    big = n > 4000                                           # large tables: a leaner forest is 3x faster, same accuracy
    trees = 300 if n <= 2000 else (100 if big else 150)
    leaf = 3 if big else 2
    from sklearn.pipeline import Pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    imp = lambda: SimpleImputer(strategy="median")                           # noqa: E731
    if kind == "regression":
        from sklearn.dummy import DummyRegressor
        from sklearn.linear_model import Ridge
        from sklearn.ensemble import RandomForestRegressor
        models = {
            "baseline (always guess the average)": DummyRegressor(strategy="mean"),
            "linear model (ridge)": Pipeline([("imp", imp()), ("sc", StandardScaler()), ("m", Ridge(alpha=1.0))]),
            "random forest": Pipeline([("imp", imp()), ("m", RandomForestRegressor(
                n_estimators=trees, min_samples_leaf=leaf, max_features=0.5 if big else 1.0, random_state=0, n_jobs=1))]),
        }
        if n >= 150:
            from sklearn.neural_network import MLPRegressor
            from sklearn.compose import TransformedTargetRegressor
            models["neural network (small MLP)"] = TransformedTargetRegressor(
                regressor=Pipeline([("imp", imp()), ("sc", StandardScaler()),
                                    ("m", MLPRegressor(hidden_layer_sizes=(32, 16), max_iter=500,
                                                       early_stopping=True, random_state=0))]),
                transformer=StandardScaler())
        try:
            from xgboost import XGBRegressor
            models["xgboost"] = Pipeline([("imp", imp()), ("m", XGBRegressor(
                n_estimators=trees, max_depth=3, learning_rate=0.05 if n <= 2000 else 0.1, subsample=0.9,
                random_state=0, n_jobs=1, verbosity=0))])
        except Exception:
            pass
    else:
        from sklearn.dummy import DummyClassifier
        from sklearn.linear_model import LogisticRegression
        from sklearn.ensemble import RandomForestClassifier
        models = {
            "baseline (always guess the most common)": DummyClassifier(strategy="most_frequent"),
            "logistic regression": Pipeline([("imp", imp()), ("sc", StandardScaler()),
                                             ("m", LogisticRegression(max_iter=1000))]),
            "random forest": Pipeline([("imp", imp()), ("m", RandomForestClassifier(
                n_estimators=trees, min_samples_leaf=leaf, random_state=0, n_jobs=1))]),
        }
        if n >= 150:
            from sklearn.neural_network import MLPClassifier
            models["neural network (small MLP)"] = Pipeline([
                ("imp", imp()), ("sc", StandardScaler()),
                ("m", MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=1000, alpha=1e-3,
                                    random_state=0))])
    return models


def _importance(model, X, y, scoring, source=None):
    """Per-column importance of a fitted model. Uses SHAP for tree models if installed, else permutation."""
    names = list(X.columns)
    try:
        import shap
        est = model.named_steps["m"]
        if hasattr(est, "feature_importances_"):
            Xs = X.sample(min(len(X), 400), random_state=0)                    # SHAP on a subsample is enough
            Xi = pd.DataFrame(model.named_steps["imp"].transform(Xs), columns=names)
            arr = np.abs(np.array(shap.TreeExplainer(est).shap_values(Xi)))
            ax = [i for i, sz in enumerate(arr.shape) if sz == len(names)][-1]
            return np.asarray(arr.mean(axis=tuple(i for i in range(arr.ndim) if i != ax))), "SHAP"
    except Exception:
        pass
    from sklearn.metrics import check_scoring
    rng = np.random.default_rng(0)
    ix = rng.choice(len(X), min(len(X), 1500), replace=False)
    Xs, ys = X.iloc[ix].reset_index(drop=True), y.iloc[ix].reset_index(drop=True)
    scorer = check_scoring(model, scoring=scoring)
    base = scorer(model, Xs, ys)
    groups = {}
    for c in names:                                                            # one-hot columns of one input move together
        groups.setdefault(source[c] if source else c, []).append(c)
    out = {}
    for g, cs in groups.items():
        drops = []
        for _ in range(8):
            Xp = Xs.copy()
            Xp[cs] = Xs[cs].iloc[rng.permutation(len(Xs))].to_numpy()
            drops.append(base - scorer(model, Xp, ys))
        out[g] = max(float(np.mean(drops)), 0.0)
    return np.array([out[source[c] if source else c] / len(groups[source[c] if source else c]) for c in names]), "permutation"


def predict(arg):
    """predict <column>: can the other columns predict it? Honest, cross-validated, with guardrails."""
    if not need_df() or not _need_sklearn():
        return
    t = find_col(arg.strip()) if arg.strip() else None
    if t is None:
        print(f"❌ Usage: predict <column>. Columns: {', '.join(map(str, S.df.columns))}")
        return
    d = S.df[S.df[t].notna()]
    sampled = False
    if len(d) > 8000:                                      # cross-validating many forests on huge tables is slow
        d, sampled = d.sample(8000, random_state=0), True
    y = d[t]
    if is_num(y):
        kind = "regression"
    elif 2 <= y.nunique() <= 15:
        kind = "classification"
    else:
        print(f"❌ '{t}' is neither a number nor a category with a few classes, so there is nothing to predict.")
        return
    if len(d) < 20:
        print(f"❌ Only {len(d)} rows have a known '{t}'; need at least 20 for an honest result.")
        return
    X, source, notes, skipped = build_features(d.drop(columns=[c for c in ("cluster",) if c in d.columns]), t)
    if X.shape[1] == 0:
        print("❌ No usable input columns left after removing IDs, text and look-alikes of the target.")
        return
    from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict
    n = len(d)
    folds = 5 if n >= 50 else 3
    print(f"🧠 Predicting '{t}': {kind}, {n} rows, {X.shape[1]} input columns, {folds}-fold cross-validation")
    if sampled:
        print("   • large table: a random sample of 8,000 rows was used (plenty for a stable result)")
    for line in notes:
        print("   •", line)
    if skipped:
        print("   • not used:", "; ".join(skipped[:6]))
    if n < 50:
        print(f"   ⚠️  small dataset ({n} rows): treat results as a rough guide")

    models = _make_models(kind, n)
    results = {}
    if kind == "regression":
        from sklearn.metrics import r2_score, mean_absolute_error
        yv = y.astype(float)
        cv = KFold(folds, shuffle=True, random_state=0)
        for name, model in models.items():
            try:
                pred = bounded_predict(cross_val_predict(model, X, yv, cv=cv, n_jobs=1), yv)
            except Exception as e:
                print(f"   (skipped {name}: {e})")
                continue
            results[name] = (r2_score(yv, pred), mean_absolute_error(yv, pred), pred)
        table = pd.DataFrame({"model": list(results), "R2": [round(v[0], 3) for v in results.values()],
                              "typical error": [round(v[1], 4) for v in results.values()]})
        scoring = "r2"
    else:
        from sklearn.metrics import accuracy_score, f1_score
        yv = y.astype(str)
        cv = (StratifiedKFold(folds, shuffle=True, random_state=0) if yv.value_counts().min() >= folds
              else KFold(folds, shuffle=True, random_state=0))
        for name, model in models.items():
            try:
                pred = cross_val_predict(model, X, yv, cv=cv, n_jobs=1)
            except Exception as e:
                print(f"   (skipped {name}: {e})")
                continue
            results[name] = (accuracy_score(yv, pred), f1_score(yv, pred, average="macro", zero_division=0), pred)
        table = pd.DataFrame({"model": list(results), "accuracy": [round(v[0], 3) for v in results.values()],
                              "macro F1": [round(v[1], 3) for v in results.values()]})
        scoring = "accuracy"
    print(table.to_string(index=False))
    if len(results) > 2:
        first = list(results)[0]
        lin = next((k for k in results if k.startswith(("linear model", "logistic"))), None)
        flex = [k for k in results if k != first and k != lin]
        if lin and flex:
            top_flex = max(flex, key=lambda k: results[k][0])
            gap = results[top_flex][0] - results[lin][0]
            floor = 0.2 if kind == "regression" else results[first][0] + 0.05
            if gap >= (0.10 if kind == "regression" else 0.05) and results[top_flex][0] >= floor:
                print(f"   • non-linear pattern: the straight-line model scores {results[lin][0]:.2f} but "
                      f"{top_flex} scores {results[top_flex][0]:.2f}. The inputs interact or bend "
                      f"(the XOR situation: no single straight line separates the outcomes).")
    base = list(results)[0]
    contenders = {k: v for k, v in results.items() if k != base}
    if not contenders:
        return
    best = max(contenders, key=lambda k: contenders[k][0])
    score, second, pred = results[best]

    if kind == "regression":
        gain = 1 - second / results[base][1] if results[base][1] else 0
        strength = ("no better than guessing the average" if score < 0.1 else "a weak signal" if score < 0.3
                    else "a moderate fit" if score < 0.6 else "a good fit")
        has_signal = score >= 0.1
        size = f"{abs(gain):.0%} {'smaller' if gain >= 0 else 'LARGER'}"
        print(f"\n{'✅' if has_signal else '⚠️ '} Best: {best} — {strength}. Typical error ±{second:,.4g} vs "
              f"±{results[base][1]:,.4g} for blind guessing ({size}); explains {max(score, 0):.0%} of the "
              f"variation (out-of-sample).")
    else:
        b_acc = results[base][0]
        strength = ("no better than always guessing the most common class" if score <= b_acc + 0.02
                    else "better than guessing")
        has_signal = score > b_acc + 0.02
        print(f"\n{'✅' if has_signal else '⚠️ '} Best: {best} — {strength}. Accuracy {score:.0%} vs {b_acc:.0%} for "
              f"always guessing '{yv.value_counts().index[0]}' (macro F1 {second:.2f}).")

    fitted = models[best].fit(X, yv)
    imp, how = _importance(fitted, X, yv, scoring, source)
    agg = {}
    for name, v in zip(X.columns, imp):
        agg[source[name]] = agg.get(source[name], 0.0) + float(max(v, 0))
    total = sum(agg.values()) or 1.0
    ranked = sorted(agg.items(), key=lambda kv: -kv[1])
    if has_signal:
        print("   Most useful inputs (" + how + "): " + ", ".join(f"{k} ({v / total:.0%})" for k, v in ranked[:5]))
        print("   Note: importance shows what the model leans on, not what causes " + str(t) + ".")
    else:
        print(f"   No importance list: the model found no real signal, so any ranking would be noise. "
              f"These columns do not predict {t}.")

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.2))
    top = ranked[:8][::-1]
    if has_signal:
        a1.barh([k[:28] for k, _ in top], [v / total for _, v in top], color="tab:blue")
        a1.set_title("What drives the prediction")
    else:
        a1.text(0.5, 0.5, "No reliable signal:\nthe inputs do not predict\n" + str(t), ha="center", va="center")
        a1.axis("off")
    if kind == "regression":
        a2.scatter(yv, pred, alpha=0.6)
        lo, hi = float(min(yv.min(), pred.min())), float(max(yv.max(), pred.max()))
        a2.plot([lo, hi], [lo, hi], "r--")
        a2.set_xlabel("actual")
        a2.set_ylabel("predicted")
        a2.set_title("Actual vs predicted (cross-validated)")
    else:
        from sklearn.metrics import confusion_matrix
        labs = sorted(yv.unique())
        cm = confusion_matrix(yv, pred, labels=labs, normalize="true")
        a2.imshow(cm, cmap="Blues", vmin=0, vmax=1)
        a2.set_xticks(range(len(labs)))
        a2.set_yticks(range(len(labs)))
        a2.set_xticklabels([str(x)[:12] for x in labs], rotation=40, ha="right")
        a2.set_yticklabels([str(x)[:12] for x in labs])
        for i in range(len(labs)):
            for j in range(len(labs)):
                a2.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=8)
        a2.set_title("Predicted vs actual class (cross-validated)")
    fig.tight_layout()
    if want_html():
        html_predict(kind, t, ranked, total, has_signal, yv, pred, d)
    save_fig(fig, "predict_" + norm(t) + ".png")


def cluster(arg):
    """cluster [k]: group similar rows. Reports how real the groups are (silhouette) and what defines each."""
    if not need_df() or not _need_sklearn():
        return
    from sklearn.cluster import KMeans
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import silhouette_score
    from sklearn.decomposition import PCA
    d = S.df
    feats = [c for c in _model_features(d) if c != "cluster"]
    if len(feats) < 2 or len(d) < 20:
        print("❌ Clustering needs at least 2 numeric columns and 20 rows.")
        return
    Xi = SimpleImputer(strategy="median").fit_transform(d[feats])
    Xt = Xi.copy()
    for j in range(Xt.shape[1]):                                       # tame heavy right tails before measuring distance
        if Xt[:, j].min() >= 0 and pd.Series(Xt[:, j]).skew() > 1.5:
            Xt[:, j] = np.log1p(Xt[:, j])
    Z = StandardScaler().fit_transform(Xt)
    k_req = int(arg.strip()) if arg.strip().isdigit() else None
    cands = [k_req] if k_req else list(range(2, max(2, min(6, len(d) // 10)) + 1))
    best = None
    for k in cands:
        km = KMeans(n_clusters=k, n_init=10, random_state=0).fit(Z)
        sil = silhouette_score(Z, km.labels_, sample_size=min(len(Z), 3000), random_state=0)
        if best is None or sil > best[0]:
            best = (sil, k, km)
    sil, k, km = best
    order = np.argsort(-np.bincount(km.labels_))                 # biggest group = Group 1
    remap = {int(old): new for new, old in enumerate(order)}
    labels = np.array([remap[int(x)] for x in km.labels_])
    mean_all, std_all = Xi.mean(axis=0), Xi.std(axis=0) + 1e-9
    cats = [c for c in d.columns if _is_text(d[c]) and 2 <= d[c].nunique() <= 30 and not is_id_col(c)
            and c != "cluster"][:2]
    print(f"🧩 {k} groups found using: {', '.join(feats)}")
    verdict = ("no real structure — the groups are arbitrary slices of one cloud" if sil < 0.25
               else "weak-to-moderate structure — groups overlap" if sil < 0.5 else "clear, well-separated groups")
    print(f"   separation quality {sil:.2f}: {verdict}")
    for g in range(k):
        m = labels == g
        z = (Xi[m].mean(axis=0) - mean_all) / std_all
        top = sorted(zip(feats, z), key=lambda p: -abs(p[1]))[:3]          # explicit name <-> value pairing
        desc = ", ".join(f"{'high' if v > 0 else 'low'} {name}" for name, v in top if abs(v) >= 0.4) \
            or "close to average on every column"
        print(f"   Group {g + 1}: {int(m.sum())} rows ({m.mean():.0%}) — {desc}")
        for c in cats:
            vc = d.loc[m, c].value_counts(normalize=True)
            if len(vc):
                print(f"      most common {c}: {vc.index[0]} ({vc.iloc[0]:.0%})")
        if m.mean() < 0.05:
            print("      ⚠️  tiny group: may just be outliers")
    pts = PCA(n_components=2, random_state=0).fit_transform(Z)
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    for g in range(k):
        ax.scatter(pts[labels == g, 0], pts[labels == g, 1], alpha=0.7, label=f"Group {g + 1}")
    ax.legend()
    ax.set_title(f"{k} groups (2D view, separation {sil:.2f})")
    fig.tight_layout()
    if want_html():
        html_cluster(d, feats, Xi, labels, pts, k, sil)
    save_fig(fig, "clusters.png")
    snap()
    S.df = S.df.copy()
    S.df["cluster"] = [f"Group {x + 1}" for x in labels]
    print("   Added a 'cluster' column (use 'undo' to remove it).")


def anomaly(arg):
    """anomaly [n]: the n most unusual rows, with the columns that make them unusual (always shows n)."""
    if not need_df() or not _need_sklearn():
        return
    from sklearn.ensemble import IsolationForest
    from sklearn.impute import SimpleImputer
    d = S.df
    first = arg.split()[0] if arg.split() else ""
    n_show = int(first) if first.isdigit() else 5
    feats = [c for c in _model_features(d) if c != "cluster"]
    if not feats or len(d) < 20:
        print("❌ Anomaly detection needs at least one numeric column and 20 rows.")
        return
    X = d[feats]
    Xi = SimpleImputer(strategy="median").fit_transform(X)
    raw = -IsolationForest(n_estimators=300, contamination="auto", random_state=0, n_jobs=1).fit(Xi).score_samples(Xi)
    score = (raw - raw.min()) / (raw.max() - raw.min() + 1e-12)
    order = np.argsort(-raw)[:n_show]
    med = np.median(Xi, axis=0)
    mad = np.median(np.abs(Xi - med), axis=0) * 1.4826
    sd = Xi.std(axis=0)
    scale = np.where(mad > 0, mad, np.where(sd > 0, sd, 1.0))
    missing = X.isna().to_numpy()
    label_col = next((c for c in d.columns if _is_text(d[c]) and not is_id_col(c)
                      and d[c].nunique() >= 0.9 * len(d) and d[c].astype(str).str.len().mean() < 80), None)
    print(f"🚨 {len(order)} most unusual rows (of {len(d)}), judged on: {', '.join(feats)}")
    why_all = []
    for rank, i in enumerate(order, 1):
        z = (Xi[i] - med) / scale
        reasons = []
        # every value is paired with its own column name here: no guessing, no LLM involved
        for name, zj, v, m_, was_missing in sorted(zip(feats, z, Xi[i], med, missing[i]), key=lambda p: -abs(p[1])):
            if was_missing or abs(zj) < 2.5:
                continue
            reasons.append(f"{name} = {v:,.4g}, {abs(zj):.1f}x the typical spread {'above' if zj > 0 else 'below'} "
                           f"the median ({m_:,.4g})")
            if len(reasons) == 3:
                break
        if not reasons:
            reasons = ["unusual combination of values rather than one extreme column"]
        why_all.append("; ".join(reasons))
        label = str(d.iloc[i][label_col]) if label_col else f"row {i + 1}"
        print(f"  #{rank} {label}  (unusualness {score[i]:.2f})")
        for r in reasons:
            print(f"      - {r}")
    out = d.iloc[order].copy()
    out.insert(0, "unusualness", np.round(score[order], 2))
    out.insert(1, "why", why_all)
    S.last = out.reset_index(drop=True)
    if want_html():
        html_anomaly(d, feats, Xi, score, order, why_all)
    print("   (full rows are in the last result: 'save anomalies.csv' keeps them)")


_SUMLIKE = re.compile(r"revenue|sales|income|gross|amount|quantity|qty|units|count|total|cost|profit")


def forecast(arg):
    """forecast <number column> by <date column> [next N]: trend (+ yearly pattern) with an honest backtest."""
    if not need_df():
        return
    d = S.df
    m = re.match(r"^(.+?)\s+by\s+(.+?)(?:\s+(?:next|for)\s+(\d+))?$", arg.strip(), re.I)
    dates = list(d.select_dtypes("datetime").columns)
    x = find_col(m.group(1)) if m else (find_col(arg.strip()) if arg.strip() else None)
    dc = find_col(m.group(2)) if m else (dates[0] if dates else None)
    horizon = int(m.group(3)) if m and m.group(3) else 6
    if x is None or dc is None or not is_num(d[x]) or not pd.api.types.is_datetime64_any_dtype(d[dc]):
        print("❌ Usage: forecast <number column> by <date column> [next N]   (needs one numeric and one date column)")
        return
    agg = "sum" if _SUMLIKE.search(norm(x)) else "mean"
    t = d[[dc, x]].dropna().sort_values(dc)
    span = (t[dc].max() - t[dc].min()).days
    freq, label = ("MS", "month") if span > 365 else ("W", "week") if span > 60 else ("D", "day")
    res = t.set_index(dc)[x].resample(freq)
    ser = res.sum(min_count=1) if agg == "sum" else res.mean()        # empty period = no data, not zero
    gaps = int(ser.isna().sum())
    n = len(ser)
    if n < 8:
        print(f"❌ Only {n} {label}s of history; need at least 8 to forecast honestly.")
        return
    if gaps / n > 0.4:
        print(f"❌ {gaps} of {n} {label}s have no data at all, so a forecast would mostly be invented. "
              f"Need a denser history.")
        return
    ser = ser.interpolate(limit_direction="both")
    y = ser.to_numpy(dtype=float)
    future_idx = pd.date_range(ser.index[-1], periods=horizon + 1, freq=freq)[1:]
    season = np.concatenate([ser.index.month, future_idx.month]) if (freq == "MS" and n >= 24) else None

    def fit_predict(yy, h, seas):
        k = len(yy)
        tt = np.arange(k + h)
        cols = [np.ones(k + h), tt]
        if seas is not None:
            cols += [(seas[:k + h] == mth).astype(float) for mth in range(2, 13)]
        A = np.column_stack(cols)
        coef = np.linalg.lstsq(A[:k], yy, rcond=None)[0]
        resid = yy - A[:k] @ coef
        sd = float(np.sqrt(np.sum(resid ** 2) / max(k - A.shape[1], 1)))
        return A[k:] @ coef, sd

    hold = max(3, min(6, n // 4))
    sb = season[:n] if season is not None else None
    bt, _ = fit_predict(y[:-hold], hold, sb)
    bt = bounded_predict(bt, y)
    mae_model = float(np.mean(np.abs(bt - y[-hold:])))
    mae_naive = float(np.mean(np.abs(y[-hold - 1] - y[-hold:])))
    pred, sd = fit_predict(y, horizon, season)
    pred = bounded_predict(pred, y)
    lo, hi = pred - 1.96 * sd, pred + 1.96 * sd
    if float(np.nanmin(y)) >= 0:
        lo = np.clip(lo, 0, None)
    print(f"📈 Forecast of {x} ({agg} per {label}, {n} {label}s of history"
          f"{', yearly pattern included' if season is not None else ''}); gaps filled: {gaps}")
    verdict = "beats" if mae_model < mae_naive else "does NOT beat"
    print(f"   Backtest on the last {hold} {label}s: model error {mae_model:,.4g} vs {mae_naive:,.4g} for "
          f"'repeat the last value' — the model {verdict} the naive guess.")
    out = pd.DataFrame({label: future_idx.strftime("%Y-%m-%d"), "forecast": np.round(pred, 2),
                        "low (95%)": np.round(lo, 2), "high (95%)": np.round(hi, 2)})
    set_last(out)
    if mae_model >= mae_naive:
        print("   ⚠️  Treat this as illustrative only: the series is too noisy for a trend line to help.")
    print("   Method: linear trend" + (" + monthly pattern" if season is not None else "") +
          "; the band is a rough 95% range from past errors, and it never goes below 0 for non-negative data.")
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(ser.index, y, label="history")
    ax.plot(future_idx, pred, "r--", label="forecast")
    ax.fill_between(future_idx, lo, hi, color="red", alpha=0.15, label="95% range")
    ax.set_title(f"{x} ({agg} per {label})")
    ax.legend()
    fig.tight_layout()
    if want_html():
        html_forecast(ser.index, y, future_idx, pred, lo, hi, x, label, agg)
    save_fig(fig, "forecast_" + norm(x) + ".png")


# ================================================================ report
def report(arg=""):
    if not need_df():
        return
    os.makedirs(OUT_DIR, exist_ok=True)
    if arg.strip().lower() == "html":                       # optional: full ydata-profiling report
        try:
            from ydata_profiling import ProfileReport
        except ImportError:
            print("❌ ydata-profiling is not installed. Run: pip install ydata-profiling   (or use plain 'report')")
            return
        path = os.path.join(OUT_DIR, "profile.html")
        ProfileReport(S.df, minimal=True, title="Jarvis data profile").to_file(path)
        print(f"📝 Profile written to: {path}")
        open_image(path)
        return
    png = overview(show=False)
    probs = quality_lines(S.df)
    lines = ["# Data analysis report", "",
             f"Generated by Jarvis on {pd.Timestamp.now():%Y-%m-%d %H:%M}", "",
             "## Dataset", f"{len(S.df):,} rows x {len(S.df.columns)} columns", "",
             "```", profile_text(), "```", "", "## Data quality"]
    lines += [f"- {p}" for p in probs] or ["- No obvious problems found."]
    lines += ["", "## Insights"] + [f"- {x}" for x in insight_lines(S.df)]
    if png:
        lines += ["", "## Overview chart", f"![overview]({os.path.basename(png)})"]
    path = os.path.join(OUT_DIR, "report.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"📝 Report written to: {path}")


# ================================================================ misc tools
def clean_text_file(path):
    content = readfile(path)
    if not content:
        return
    print("🧹 Jarvis is cleaning the text file...")
    system = ("You are an expert technical editor. Fix typos and tidy the formatting. "
              "Return ONLY the polished content.")
    cleaned = chat(TALK_MODEL, system, content)
    if not cleaned:
        return
    os.makedirs(OUT_DIR, exist_ok=True)
    out_path = os.path.join(OUT_DIR, "cleaned_" + os.path.basename(clean_input_path(path)))
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(cleaned)
    print(f"✅ Cleaned file written to: {out_path}")


def fetch(url):
    print(f"🌐 Fetching content from: {url} ...")
    try:
        r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=10)
        r.raise_for_status()
        soup = BeautifulSoup(r.text, "html.parser")
        for tag in soup(["script", "style"]):
            tag.extract()
        text = re.sub(r"\n\s*\n", "\n\n", md(str(soup))).strip()
        print("\n--- Fetched Markdown Content ---")
        print(text[:1000])
        return text
    except Exception as e:
        print(f"❌ Failed to fetch URL: {e}")
        return ""


# ================================================================ main loop
HELP = """LOAD & CLEAN
  load <file>        load csv/xlsx/tsv (auto-detects encoding, delimiter, header row), profile + dashboard
  dclean <file>      load + full cleaning (nulls, placeholders like -1/999, spellings, typos, duplicates)
  autoclean          run the full cleaning on the data already loaded
  sheet <name|n>     pick the Excel sheet for the next load ('sheet auto' resets)
  skip <n|auto>      force the header row (rows above it are ignored)
MODELS (need scikit-learn)
  predict <column>   can the other columns predict it? cross-validated, honest vs a blind guess
  cluster [k]        group similar rows; says how real the groups are and what defines each
  anomaly [n]        the n most unusual rows and exactly which columns make them unusual
  forecast <num> by <date> [next N]   trend (+ yearly pattern) with a backtest against a naive guess
UNDERSTAND
  quality            list data problems (outliers, impossible values, duplicates, inconsistent spellings)
  insights           statistically-checked findings: group differences, correlations, trends
  profile            column types, nulls, unique counts, numeric summary
  report [html]      write output\\report.md (profile + quality + insights + chart); 'html' needs ydata-profiling
VISUALISE (interactive pages open in your browser: hover, zoom, click; needs plotly)
  dashboard          key metrics: a few readable charts, each with one sentence saying what it shows
  chart options      everything you can chart for THIS data, and what is left out and why
  chart <request>    YOU choose, Jarvis keeps it readable. e.g.  chart average price by category
                     chart total sales over time | chart count by status | chart price vs rating | chart map
                     chart status = Failed by region (share of rows)    add 'top 5' or average/total/median/highest/lowest
  explore            ONE interactive page for ANY dataset: dropdowns for distributions, X vs Y, group means, trends
  charts [interactive|png|both]   choose the chart type (default both)
  viz                auto dashboard            viz <column>           one column
  viz <num> by <cat|date>   boxplot / trend    viz <num> vs <num>     scatter + trend line
  corr               correlation heatmap       plot <request>         let the model draw (less reliable)
ASK (plain English works)
  average price by category | total quantity per warehouse | top 5 supplier | count by status
  show rows where price is null | count rows where rating > 8 | list rows where status is Out of Stock
  how many Out of Stock per supplier | missing | unique status | correlation price and quantity
  sql <query>        run DuckDB SQL on the table 'df'
EDIT
  fill all | fill <col> median|mean|mode|zero|<value>      dropna [col]      drop <col,col>
  dropsubtotals      remove rows that are the sum of their neighbours (they double-count)
  unpivot            turn month/year columns (Jan..Dec, 2019, 2020...) into rows
  apply (make last result the dataset)   undo   save <name.csv|xlsx>
OTHER   read <file> | clean [textfile] | fetch <url> | help | exit"""


KNOWN = ["help", "load", "dclean", "autoclean", "sheet", "skip", "quality", "check", "insights", "analyse",
         "analyze", "profile", "report", "viz", "overview", "corr", "plot", "sql", "fill", "drop", "dropna",
         "save", "undo", "apply", "read", "clean", "fetch", "predict", "cluster", "anomaly", "anomalies",
         "outliers", "forecast", "explore", "charts", "dropsubtotals", "unpivot", "chart", "dashboard", "exit", "quit"]
NL_START = re.compile(r"^(average|total|top|how|show|list|count|unique|correlation|describe|missing|what|which|"
                      r"find|get|display|rows|mean|sum|max|min|median)\b", re.I)


def main():
    print("=" * 70)
    print("🤖 JARVIS DATA ANALYST ONLINE v3.2")
    print("Type 'help' for commands. Start with: dclean <file>")
    print("=" * 70)
    active_text_file = None
    while True:
        try:
            cmd_in = input("\nJarvis >> ").strip()
            if not cmd_in:
                continue
            if cmd_in.lower() in ("exit", "quit"):
                print("🤖 Goodbye, Sir.")
                break
            parts = cmd_in.split(" ", 1)
            cmd = parts[0].lower()
            arg = parts[1].strip() if len(parts) > 1 else ""

            if cmd not in KNOWN and not safe_exists(cmd_in) and not NL_START.match(cmd_in):
                near = difflib.get_close_matches(cmd, KNOWN, n=1, cutoff=0.82)
                if near:
                    print(f"   (interpreting '{cmd}' as '{near[0]}')")
                    cmd = near[0]

            if cmd == "help":
                print(HELP)
            elif cmd == "load":
                if clean_input_path(arg).lower().endswith((".md", ".txt")):
                    active_text_file = clean_input_path(arg)
                load(arg)
            elif cmd == "dclean":
                dclean(arg)
            elif cmd == "autoclean":
                autoclean()
            elif cmd == "sheet":
                set_sheet(arg)
            elif cmd == "skip":
                set_skip(arg)
            elif cmd in ("quality", "check"):
                if need_df():
                    print_quality(S.df)
            elif cmd in ("insights", "insight", "analyse", "analyze"):
                print_insights()
            elif cmd == "profile":
                profile()
            elif cmd == "report":
                report(arg)
            elif cmd == "predict":
                predict(arg)
            elif cmd == "cluster":
                cluster(arg)
            elif cmd in ("anomaly", "anomalies", "outliers"):
                anomaly(arg)
            elif cmd == "forecast":
                forecast(arg)
            elif cmd == "overview":
                viz("")
            elif cmd == "explore":
                explore(arg)
            elif cmd == "charts":
                set_charts(arg)
            elif cmd == "viz":
                viz(arg)
            elif cmd == "corr":
                corr_chart()
            elif cmd == "plot":
                plot(arg)
            elif cmd == "sql":
                sql(arg)
            elif cmd == "fill":
                fill(arg)
            elif cmd == "drop":
                drop_cols(arg)
            elif cmd == "dropna":
                dropna_rows(arg)
            elif cmd == "dropsubtotals":
                dropsubtotals(arg)
            elif cmd == "chart":
                chart(arg)
            elif cmd == "dashboard":
                dashboard()
            elif cmd == "unpivot":
                unpivot(arg)
            elif cmd == "save":
                save(arg)
            elif cmd == "undo":
                undo()
            elif cmd == "apply":
                apply_last()
            elif cmd == "read":
                readfile(arg, show=True)
            elif cmd == "clean":
                target = clean_input_path(arg)
                if target.lower() in ("", "file", "this file"):
                    target = active_text_file
                if target:
                    clean_text_file(target)
                else:
                    print("❌ Specify a file, or load a .md/.txt file first. (For data: autoclean)")
            elif cmd == "fetch":
                fetch(arg)
            elif safe_exists(cmd_in):
                load(cmd_in)
            else:
                ask(cmd_in)
        except (KeyboardInterrupt, EOFError):
            print("\n🤖 Goodbye, Sir.")
            break
        except Exception as e:
            print(f"❌ Unexpected error: {e}")


if __name__ == "__main__":
    main()
