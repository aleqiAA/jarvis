"""Jarvis charts: static PNG (matplotlib) and interactive HTML (plotly) visualisations."""
import os
import re
import json
import math
import textwrap

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from state import S, OUT_DIR
from security import norm, is_num, _is_text, is_id_col, find_col, need_df, _derived, _base

# ---------------------------------------------------------------- constants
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
_NOUNS = {"", "rows", "row", "records", "record", "things", "items", "entries", "number", "count", "how many", "orders",
          "trips", "loans", "people", "points", "points"}


# ---------------------------------------------------------------- helpers
def _fmt(v):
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


def _slug(s):
    return re.sub(r"[^a-z0-9]+", "_", str(s).lower()).strip("_")[:30] or "x"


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


def _labels(idx):
    out = []
    for i in idx:
        if isinstance(i, (int, float, np.integer, np.floating)) and not pd.isna(i):
            out.append(f"{i:g}")
        else:
            out.append(str(i)[:30])
    return out


# ---------------------------------------------------------------- open / save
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


def save_fig(fig, name, show=True):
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


def save_html(fig, name, show=True):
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


# ---------------------------------------------------------------- profile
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


# ---------------------------------------------------------------- column roles
def _column_roles(d):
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


# ---------------------------------------------------------------- plan_* functions
def _default_agg(measure):
    return "sum" if _ADDITIVE.search(str(measure)) else "mean"


def _apply_agg(frame, key, val, agg):
    if agg == "count":
        return frame.groupby(key).size()
    return frame.groupby(key)[val].agg(agg)


def _band_series(s, bands=8):
    q = pd.qcut(s, q=min(bands, int(s.nunique())), duplicates="drop")
    cats = q.cat.categories
    lab = {c: f"{_fmt(c.left)} to {_fmt(c.right)}" for c in cats}
    return q.map(lab).astype(object), cats


def plan_bar(d, dim, measure=None, agg=None, top=MAX_BARS, event=None):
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
    if event is not None:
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
    if top == MAX_BARS and nu <= MAX_BARS + 4:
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
        solid = [r for r in real if r[2] >= 20]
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
    order = ["D", "W", "M", "Q", "Y"]
    start = order.index(grain) if grain in order else 0
    for g in order[start:]:
        if len(pd.period_range(s.min().to_period(g), s.max().to_period(g), freq=g)) <= MAX_POINTS:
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
        miss_t = float(s.isna().mean())
        if miss_t >= 0.05:
            notes.append(f"{miss_t:.0%} of rows have no {tcol} and are left out.")
    else:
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
        ends_ok = v0 > 0 and v0 >= 0.1 * pk[1] and v1 >= 0.1 * pk[1]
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
    if kind == "bar":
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
    vals = s.dropna().astype(str).str.strip()
    vc = vals.str.lower().value_counts()
    for v in vc.index:
        if v in _YES:
            return vals[vals.str.lower() == v].iloc[0]
    rare = [v for v in vc.index if v not in ("u", "unknown")] or list(vc.index)
    v = rare[-1]
    return vals[vals.str.lower() == v].iloc[0]


# ---------------------------------------------------------------- static PNG drawing
def _plain_axes(ax, x=False, y=False):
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


# ---------------------------------------------------------------- dashboard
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


def dashboard(show=True):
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
        except Exception as e:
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


# ---------------------------------------------------------------- chart command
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
    name = name.strip().strip("'\"")
    if not name:
        return None
    c = _strict_col(name)
    if c:
        return c
    return find_col(name)


def _strict_col(name):
    n = norm(name)
    for c in S.df.columns:
        if norm(c) == n or norm(c).rstrip("s") == n.rstrip("s"):
            return c
    return None


def _parse_chart_request(q):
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


def chart(arg=""):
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


# ---------------------------------------------------------------- static PNG drawing
def _plain_axes(ax, x=False, y=False):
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


# ---------------------------------------------------------------- dashboard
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


def dashboard(show=True):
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
    if want_html():
        try:
            _write_explorer(d, inp, show)
        except Exception as e:
            print(f"   (interactive page skipped: {type(e).__name__}: {e})")
    path = None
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


# ---------------------------------------------------------------- chart command
def _strict_col(name):
    n = norm(name)
    for c in S.df.columns:
        if norm(c) == n or norm(c).rstrip("s") == n.rstrip("s"):
            return c
    return None


def _resolve(name, inp, d):
    name = name.strip().strip("'\"")
    if not name:
        return None
    c = _strict_col(name)
    if c:
        return c
    return find_col(name)


def _parse_chart_request(q):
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


def chart(arg=""):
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
        if r == "measure":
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


# ---------------------------------------------------------------- viz commands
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


# ---------------------------------------------------------------- overview / legacy
def _overview_legacy(show=True):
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


def overview(show=True):
    if not need_df():
        return
    try:
        return dashboard(show)
    except Exception as e:
        print(f"   (key-metrics page failed: {type(e).__name__}: {e}; showing the basic overview instead)")
        return _overview_legacy(show)


def show_overview():
    print()
    profile()
    print()
    overview()


# ---------------------------------------------------------------- plotly helpers
def _plotly():
    try:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
        return go, make_subplots
    except ImportError:
        return None


def _label_series(d):
    col = next((c for c in d.columns if _is_text(d[c]) and not is_id_col(c) and d[c].nunique() >= 0.9 * len(d)
                and d[c].astype(str).str.len().mean() < 80), None)
    if col:
        return d[col].astype(str).to_numpy(), col
    return np.array([f"row {i + 1}" for i in range(len(d))]), None


def _hist_bar(go, s, color="#1f77b4", name=""):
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


# ---------------------------------------------------------------- html_* plotly charts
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
    if len(t) > 20000:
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
                      xaxis_title="axis 1" if Xi.shape[1] > 1 else feats[0],
                      yaxis_title="axis 2" if Xi.shape[1] > 1 else "unusualness")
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


# ---------------------------------------------------------------- interactive explorer page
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
    meas = inp["measures"][:6]
    flags = inp["flags"][:3]
    dims = [c for c in inp["dims"] if c not in meas][:6]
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
                    s = plan_time(d, t, None if m == "__rows" else m, "count" if m == "__rows" else a)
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
                s = plan_scatter(d, a, b, max_points=700) if a != b else plan_hist(d, a)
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


def explore(arg=""):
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
    groups = {}

    def add(panel, label, trace):
        row = panels.index(panel) + 1
        trace.visible = not groups.get(panel)
        fig.add_trace(trace, row=row, col=1)
        groups.setdefault(panel, []).append((label, len(fig.data) - 1))

    def _interest(c):
        s = d[c]
        if is_id_col(c) or (_is_text(s) and s.nunique() > 0.9 * max(len(d), 1)):
            return 3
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

    menus = []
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
