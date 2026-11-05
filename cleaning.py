"""Jarvis cleaning: value parsing, file reading, smart cleaning, quality/insights."""
import os
import re
import io
import csv
import json
import gzip
import math
import difflib
import functools
import warnings
import unicodedata
from collections import Counter

import numpy as np
import pandas as pd

from state import ENCODINGS, S
from security import norm, is_num, _is_text, is_id_col, _derived, _base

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


_BRACKET = re.compile(r"\[[^\]]*\]")


def _fix_separators(t, dot_thousands=False):
    t = re.sub(r"(?<=\d)[eE][-+]?0+$", "", t)
    if re.fullmatch(r"[-+]?\d{1,3}(,\d{3})+(\.\d+)?", t):
        return t.replace(",", "")
    if re.fullmatch(r"[-+]?\d{1,3}(\.\d{3}){2,}(,\d+)?", t) or re.fullmatch(r"[-+]?\d{1,3}(\.\d{3})+,\d{1,2}", t):
        return t.replace(".", "").replace(",", ".")
    if dot_thousands and re.fullmatch(r"[-+]?\d{1,3}(\.\d{3})+", t):
        return t.replace(".", "")
    if re.fullmatch(r"[-+]?\d+,\d{1,2}", t):
        return t.replace(",", ".")
    return t.replace(",", "")


def parse_num(v, dot_thousands=False):
    if not isinstance(v, str):
        return np.nan
    t = word_to_num(_BRACKET.sub("", v).strip())
    neg = False
    if len(t) > 2 and t[0] == "(" and t[-1] == ")":
        neg, t = True, t[1:-1]
    t = _CUR.sub("", t.strip())
    t = re.sub(r"[$\u20ac\xa3%\s]", "", t)
    t = _fix_separators(t, dot_thousands)
    m = re.fullmatch(r"([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)([kKmMbB]?)", t)
    if not m:
        return np.nan
    x = float(m.group(1)) * _MULT[m.group(2).lower()]
    return -x if neg else x


_CURRENCY_WORDS = {"kes", "ksh", "kshs", "sh", "shs", "usd", "us", "eur", "gbp", "ugx", "tzs", "rwf", "etb", "zar", "ngn",
                   "ghs", "inr", "cad", "aud", "kes.", "k"}
_TRAIL_UNIT = re.compile(r"\(?\s*([-+]?\d[\d.,]*)\s*([A-Za-z][A-Za-z.\s/]{0,11}?)\.?\s*\)?")
_LEAD_QUAL = re.compile(r"(?:approx(?:imately)?\.?|about|around|circa|est(?:imated)?\.?|~|\u2248)\s*([-+]?\d[\d.,]*)", re.I)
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
    if not isinstance(v, str):
        return np.nan
    t = _BRACKET.sub("", v).strip()
    if re.search(r"\d[\d,.]*\s*(?:[/\u2013\u2014-]|\bto\b)\s*\d", t):
        return np.nan
    lead = re.match(r"^\D*", t).group(0)
    if (sum(ch.isalpha() for ch in lead) >= 2 and lead.strip(" .:-").lower() not in _CURRENCY_WORDS
            and not _LEAD_QUAL.fullmatch(t)):
        return np.nan
    m = _TRAIL_UNIT.fullmatch(t) or _LEAD_QUAL.fullmatch(t)
    if m:
        return parse_num(m.group(1))
    if sum(ch.isalpha() for ch in t) > 2:
        return np.nan
    t = re.sub(r"(?<=\d)[oO](?=\d)", "0", t)
    t = re.sub(r"(?<=\d)[eE][-+]?0*$", "", t)
    t = t.replace(":", ".")
    if any(not re.fullmatch(r"[.,]{1,2}", sep) for sep in re.split(r"\d+", t)[1:-1]):
        return np.nan
    t = re.sub(r"[^\d.,+\-]", "", t)
    t = re.sub(r"^\++", "", t)
    t = re.sub(r"[.,]{2,}", lambda m: m.group(0)[-1], t)
    t = t.rstrip(".,")
    if not re.search(r"\d", t):
        return np.nan
    return parse_num(t)


DATE_RE = re.compile(r"^(\d{1,4})[/\-.](\d{1,2})[/\-.](\d{1,4})"
                     r"(?:[ T]\d{1,2}:\d{2}(?::\d{2})?(?:\.\d+)?\s?(?:[AaPp][Mm])?\s?(?:Z|[+-]\d{2}:?\d{2})?)?$")
DATE_HINT = re.compile(r"date|time|(^|_)(day|month|year)($|_)|_at$|restock|created|updated|dob|birth|expir")
RANGE_RE = re.compile(r"^\D{0,6}?(\d[\d,]*\.?\d*)\s*([kKmM]?)\s*(?:-|\u2013|\u2014|\bto\b)\s*\D{0,6}?"
                      r"(\d[\d,]*\.?\d*)\s*([kKmM]?)(?:\D.*)?$")

_COMMON_FORMATS = ["%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d", "%Y/%m/%d", "%d %b %Y", "%d %B %Y", "%b %d, %Y", "%B %d, %Y"]
_MONTH_FIRST_FORMATS = ["%m/%d/%Y %H:%M:%S", "%m/%d/%Y %H:%M", "%m/%d/%Y", "%m-%d-%Y"] + _COMMON_FORMATS
_DAY_FIRST_FORMATS = ["%d/%m/%Y %H:%M:%S", "%d/%m/%Y %H:%M", "%d/%m/%Y", "%d-%m-%Y", "%d.%m.%Y"] + _COMMON_FORMATS


def _to_datetime(s, dayfirst):
    iso = s.astype(str).str.match(r"^\d{4}[-/.]\d{1,2}[-/.]\d{1,2}")
    if iso.mean() > 0.5:
        dayfirst = False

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
        uniq = pd.Series(pd.unique(x.dropna().astype(str)))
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
                out[bad] = mixed(uniq[bad], first)
        else:
            out = mixed(uniq, first)
        lookup = pd.Series(out.values, index=uniq.values)
        return x.astype(str).map(lookup).where(x.notna())

    if dayfirst and iso.any() and not iso.all():
        t = pd.concat([conv(s[iso], False), conv(s[~iso], True)]).reindex(s.index)
    else:
        t = conv(s, dayfirst)
    return t.dt.tz_localize(None)


def parse_dates(s, name, log):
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
        if vals.str.len().mean() > 60:
            d[c] = s
            continue
        uniq = vals.unique()
        keep_text = (vals.str.match(r"^0\d").mean() > 0.1) or (vals.str.fullmatch(r"\d{10,}").mean() > 0.5)
        if not keep_text and vals.str.contains(r"\d").mean() >= 0.5:
            dot_th = vals.str.match(r"^\d{1,3}(\.\d{3}){2,}$").mean() >= 0.3
            try:
                fast = s.astype(float)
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
            if 0.5 <= ratio < 1.0:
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
        low = vals.str.lower()
        if low.isin(YESNO_MAP).all() and low.nunique() >= 2 and low.nunique() > len(set(YESNO_MAP[x] for x in low.unique())):
            d[c] = s.str.lower().map(YESNO_MAP)
            log.append(f"'{c}': standardised Yes/No values")
            continue
        if vals.str.fullmatch(r"\d{1,2}:\d{2}(?::\d{2})?\s*(?:[AaPp]\.?[Mm]\.?)?").mean() >= 0.8:
            new = s.map(_clock24)
            if not new.fillna("").equals(s.fillna("")):
                log.append(f"'{c}': standardised clock times to HH:MM (kept as times, not dates)")
            d[c] = new
            continue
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
    out, last, last_has_sub = [], "", False
    for t, s in zip(top, sub):
        if t:
            last, last_has_sub = t, bool(s)
        elif s and last_has_sub:
            t = last
        out.append(f"{t} {s}".strip() if t and s and t.lower() != s.lower() else (t or s))
    return out


def _stacked_header(raw, h):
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

    if h + 2 < n:
        top, sub = _row_cells(raw, h), _row_cells(raw, h + 1)
        if sum(1 for s in top if s) >= 2 and labels_over_numbers(h + 1) >= 2:
            return _combine_headers(top, sub), h + 2
    if h >= 1:
        top, sub = _row_cells(raw, h - 1), _row_cells(raw, h)
        n_top, n_sub = sum(1 for s in top if s), sum(1 for s in sub if s)

        def numeric_kind(j):
            vals = [str(v).strip() for v in raw.iloc[h + 1: h + 21, j] if str(v).strip().lower() not in _NA_CELLS]
            return None if len(vals) < 3 else bool(np.mean([not math.isnan(parse_num(x)) for x in vals]) >= 0.7)

        groups_ok = True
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
    pos = [j for j, s in enumerate(ref) if s and j < data.shape[1]]
    if len(pos) < 2:
        return pd.Series(False, index=data.index)
    hit = pd.concat([data.iloc[:, j].astype(str).str.strip().str.lower().eq(ref[j].lower()) for j in pos], axis=1)
    return hit.mean(axis=1) >= 0.8


def _total_rows(d):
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
        for v in data.values():
            if isinstance(v, list) and v and isinstance(v[0], dict):
                return pd.json_normalize(v)
        if all(isinstance(v, list) for v in data.values()):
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
    out, last, last_has_sub = [], "", False
    for t, s in zip(top, sub):
        if t:
            last, last_has_sub = t, bool(s)
        elif s and last_has_sub:
            t = last
        out.append(f"{t} {s}".strip() if t and s and t.lower() != s.lower() else (t or s))
    return out


def _stacked_header(raw, h):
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

    if h + 2 < n:
        top, sub = _row_cells(raw, h), _row_cells(raw, h + 1)
        if sum(1 for s in top if s) >= 2 and labels_over_numbers(h + 1) >= 2:
            return _combine_headers(top, sub), h + 2
    if h >= 1:
        top, sub = _row_cells(raw, h - 1), _row_cells(raw, h)
        n_top, n_sub = sum(1 for s in top if s), sum(1 for s in sub if s)

        def numeric_kind(j):
            vals = [str(v).strip() for v in raw.iloc[h + 1: h + 21, j] if str(v).strip().lower() not in _NA_CELLS]
            return None if len(vals) < 3 else bool(np.mean([not math.isnan(parse_num(x)) for x in vals]) >= 0.7)

        groups_ok = True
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
    pos = [j for j, s in enumerate(ref) if s and j < data.shape[1]]
    if len(pos) < 2:
        return pd.Series(False, index=data.index)
    hit = pd.concat([data.iloc[:, j].astype(str).str.strip().str.lower().eq(ref[j].lower()) for j in pos], axis=1)
    return hit.mean(axis=1) >= 0.8


def _total_rows(d):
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
        for v in data.values():
            if isinstance(v, list) and v and isinstance(v[0], dict):
                return pd.json_normalize(v)
        if all(isinstance(v, list) for v in data.values()):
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
    t = unicodedata.normalize("NFKD", str(v)).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "", t.lower())


def _risky_pair(a, b):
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
        if rest[:1] in " -/,(" and re.search(r"[a-z]{3,}", rest):
            return True
    return False


def _edit_le1(a, b):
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
        m = re.fullmatch(r"([A-Za-z]{4,})\d", str(v))
        if m and m.group(1).lower() in lowers and v not in mapping:
            base = lowers[m.group(1).lower()]
            if counts[base] >= c:
                mapping[v] = base
                notes.append(f"stray digit {v!r} -> {base!r}")
    for v, c in counts.items():
        sv = str(v).strip()
        if 1 <= len(sv) <= 2 and sv.isalpha() and v not in mapping:
            cands = [w for w in counts.index if w != v and w not in mapping and len(str(w)) >= 3
                     and str(w).lower().startswith(sv.lower())]
            if len(cands) == 1 and counts[cands[0]] >= c:
                mapping[v] = cands[0]
                notes.append(f"abbreviation {v!r} -> {cands[0]!r}")
    for v, c in counts.items():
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
            strict = total > rare_limit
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
    r = _canon_country_str(str(v))
    return v if r is None else r


def country_map(s, force=False):
    uniq = list(s.dropna().unique())
    if not uniq:
        return {}
    if len(uniq) > 300 and not force:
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
    try:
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
try:
    from scipy import stats as _st
except Exception:
    _st = None

NONNEG = re.compile(r"qty|quantity|price|amount|cost|salary|(^|_)age($|_)|count|total|revenue|"
                    r"sales|stock|units|weight|height|rating|score|distance|duration")

_MONTH_COL = re.compile(r"^(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*(_?(19|20)?\d{2})?$")
_YEAR_COL = re.compile(r"^_?(19|20)\d{2}$")


def _subtotal_rows(d, max_span=40):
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


def _wide_columns(d):
    numeric = [c for c in d.columns if pd.api.types.is_numeric_dtype(d[c])]
    months = [c for c in numeric if _MONTH_COL.match(str(c).lower())]
    years = [c for c in numeric if _YEAR_COL.match(str(c).lower())]
    if len(months) >= 4:
        return "month", months
    if len(years) >= 3:
        return "year", years
    return None


def quality_lines(d):
    n = len(d)
    probs = []
    dup = int(d.duplicated().sum())
    if dup:
        probs.append(f"{dup} exact duplicate rows -> 'autoclean' removes them")
    for c in d.columns:
        s = d[c]
        nn = s.isna().mean() if n else 0
        if is_id_col(c):
            k = int(s.dropna().duplicated().sum())
            if k and s.nunique() >= 0.5 * max(int(s.notna().sum()), 1):
                probs.append(f"'{c}' looks like an ID but {k} values repeat (check they are legit repeats)")
        if n and s.nunique() <= 1 and s.notna().any():
            probs.append(f"'{c}' has a single value everywhere -> useless for analysis")
        if _derived(d, c):
            pass
        elif nn >= 0.4:
            probs.append(f"'{c}' is {nn:.0%} missing -> consider 'drop {c}'")
        elif nn >= 0.05:
            probs.append(f"'{c}' is {nn:.0%} missing -> 'fill {c} median' or 'dropna {c}'")
        if is_num(s) and not is_id_col(c):
            x = s.dropna()
            if len(x) >= 20 and x.nunique() > 10:
                q1, q3 = x.quantile(0.25), x.quantile(0.75)
                iqr = q3 - q1
                if iqr > 0:
                    out = int(((x < q1 - 1.5 * iqr) | (x > q3 + 1.5 * iqr)).sum())
                    if out:
                        probs.append(f"'{c}' has {out} outliers ({out / len(x):.1%}); range {x.min():,.4g} to "
                                     f"{x.max():,.4g} -> 'viz {c}' to inspect")
            if NONNEG.search(norm(c)):
                neg = int((x < 0).sum())
                if neg:
                    probs.append(f"'{c}' has {neg} negative values, which look impossible for this column")
            sv = sentinel_values(s)
            if sv:
                probs.append(f"'{c}' contains placeholder-looking values {sv} -> 'autoclean' nulls them")
            if len(x) and (x == 0).mean() >= 0.3:
                probs.append(f"'{c}' is {(x == 0).mean():.0%} zeros (real zeros or missing?)")
        elif _is_text(s):
            mapping, notes = text_fix_map(s)
            if mapping:
                probs.append(f"'{c}' has {len(mapping)} inconsistent spellings, e.g. {notes[0]} -> 'autoclean' fixes")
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
        probs.append(f"{n_tot} 'Total' row(s) will double-count in sums -> 'autoclean' removes them")
    sub_rows = _subtotal_rows(d)
    if sub_rows:
        probs.append(f"{len(sub_rows)} rows look like subtotals (each equals the sum of neighbouring rows, e.g. row "
                     f"{sub_rows[0] + 1}); sums over the whole table will double-count -> 'dropsubtotals' removes them")
    wide = _wide_columns(d)
    if wide:
        probs.append(f"{len(wide[1])} columns ({wide[1][0]} ... {wide[1][-1]}) look like one measure laid out sideways "
                     f"-> 'unpivot' turns them into rows so trends, forecasts and group questions work")
    return probs


def print_quality(d, brief=False):
    probs = quality_lines(d)
    print(f"\n Data quality: {len(d):,} rows x {len(d.columns)} columns")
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
    import math as _math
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
    import math as _math
    t = pd.crosstab(a, b)
    if t.shape[0] < 2 or t.shape[1] < 2 or t.values.sum() < 30:
        return None
    obs = t.values.astype(float)
    exp = np.outer(obs.sum(1), obs.sum(0)) / obs.sum()
    chi2 = ((obs - exp) ** 2 / exp).sum()
    v = _math.sqrt(chi2 / (obs.sum() * (min(obs.shape) - 1)))
    p = float(_st.chi2.sf(chi2, (obs.shape[0] - 1) * (obs.shape[1] - 1))) if _st is not None else None
    return v, p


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
    num_ind = [v for v in num if not _derived(d, v)]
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
                assoc.append((r[0], f"'{a}' and '{b}' are associated (Cramer's V={r[0]:.2f})."))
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


def print_insights(df):
    print("\n Insights")
    for line in insight_lines(df):
        print("  *", line)
