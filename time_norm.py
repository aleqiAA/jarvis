"""Time normalization for messy education datasets: year repair, key derivation, window intersection."""
import re
import pandas as pd
import numpy as np
from dataclasses import dataclass
from typing import List, Tuple, Optional
from pathlib import Path
import sys

# ─── Borrowed from jarvis.py for comma-thousands repair (lines 353-382) ───
_BRACKET = re.compile(r"\[[^\]]*\]")
_CUR = re.compile(r"[$€£]")
_MULT = {"k": 1e3, "m": 1e6, "b": 1e9, "": 1}


def _fix_separators(t: str, dot_thousands: bool = False) -> str:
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


def parse_num(v, dot_thousands: bool = False):
    """'$1,200' / '45%' / '37K' / '(500)' / '8,6' / '8[x]' / '2,015' -> float, else NaN."""
    if not isinstance(v, str):
        return np.nan
    t = _BRACKET.sub("", v).strip()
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


# ─── Cohort track → years offset mapping ───
COHORT_TRACK_OFFSET = {
    "4 year june": 4,
    "5 year june": 5,
    "6 year june": 6,
    "4 year august": 4,
    "5 year august": 5,
}


@dataclass
class TimeWindowReport:
    dataset: str
    time_columns: List[str]
    raw_year_range: Tuple[int, int]
    derived_keys: List[str]
    chosen_window: Tuple[int, int]
    notes: List[str]


_TIME_NAME_PATTERNS = [
    r"year", r"date", r"cohort", r"school.*year", r"report.*year",
    r"academic.*year", r"fiscal.*year", r"graduat.*year"
]
_TIME_NAME_REGEX = re.compile("|".join(_TIME_NAME_PATTERNS), re.I)


def detect_time_columns(df: pd.DataFrame) -> List[str]:
    """Return columns likely to contain year/date values by name + sample inspection."""
    candidates = []
    for col in df.columns:
        col_str = str(col)
        col_lower = col_str.lower()
        # Strong signal: column name explicitly matches time patterns
        if _TIME_NAME_REGEX.search(col_str):
            # But filter out percentage/rate/count/total columns even if they have "year"/"cohort" in name
            if any(x in col_lower for x in ["%", "pct", "percent", "rate", "share", "of cohort", "of grad", "total", "count", "number", "#"]):
                continue
            candidates.append(col)
            continue
        # Weak signal: sample values - only if column name has NO count/total/number indicators
        if any(x in col_lower for x in ["%", "pct", "percent", "rate", "count", "total", "number", "#", "share", "of cohort", "of grad"]):
            continue
        # Also skip columns that look like IDs/codes (contain "dbn", "id", "code", "num")
        if any(x in col_lower for x in ["dbn", " id", "code", "num "]):
            continue
        sample = df[col].dropna().astype(str).head(1000)
        if len(sample) == 0:
            continue
        parsed = sample.apply(parse_num)
        valid = parsed.dropna()
        if len(valid) >= len(sample) * 0.5:
            yr_min, yr_max = int(valid.min()), int(valid.max())
            # Strict year range + integer-like (no decimals in years)
            if 1800 <= yr_min <= yr_max <= 2100 and (valid % 1 == 0).all():
                # Years should be mostly 4-digit (1900-2099), not 3-digit counts like 734
                if valid.between(1900, 2099).mean() >= 0.8:
                    # Additional check: years should be reasonably distributed
                    if valid.nunique() > 1:
                        candidates.append(col)
    return candidates


def repair_year_column(s: pd.Series) -> pd.Series:
    """Fix `2,015` → 2015 using parse_num logic; coerce to Int64 nullable.
    Also handles datetime columns by extracting the year."""
    # If already datetime, extract year
    if pd.api.types.is_datetime64_any_dtype(s):
        repaired = s.dt.year
    else:
        repaired = s.apply(lambda v: parse_num(v) if isinstance(v, str) else v)
    # only keep values in reasonable year range
    repaired = repaired.where((repaired >= 1800) & (repaired <= 2100))
    return repaired.astype("Int64")


def derive_graduation_year(df: pd.DataFrame, cohort_col: str, track_col: str) -> pd.Series:
    """Map cohort_year + cohort_track ('4 year June', etc.) → graduation year."""
    if cohort_col not in df.columns or track_col not in df.columns:
        return pd.Series(index=df.index, dtype="Int64")
    cohort = pd.to_numeric(df[cohort_col], errors="coerce")
    track = df[track_col].astype(str).str.strip().str.lower()
    offset = track.map(COHORT_TRACK_OFFSET)
    grad_year = cohort + offset
    grad_year = grad_year.where(grad_year.notna() & (grad_year >= 1800) & (grad_year <= 2100))
    return grad_year.astype("Int64")


def normalize_dataset_time(df: pd.DataFrame, name: str) -> Tuple[pd.DataFrame, TimeWindowReport]:
    """Run detection → repair → derivation; return enriched DF + report."""
    df = df.copy()
    time_cols = detect_time_columns(df)
    derived_keys = []
    notes = []
    year_vals = []

    for col in time_cols:
        # repair this column in place
        repaired = repair_year_column(df[col])
        if repaired.notna().any():
            new_col = f"{col}_year"
            df[new_col] = repaired
            derived_keys.append(new_col)
            year_vals.extend(repaired.dropna().astype(int).tolist())
            notes.append(f"Repaired {col} → {new_col}")

    # Special handling for graduation cohort data
    cohort_cols = [c for c in df.columns if "cohort" in c.lower() and "year" in c.lower()]
    track_cols = [c for c in df.columns if c.lower().strip() in ("cohort", "cohort type", "track")]
    if cohort_cols and track_cols:
        for cc in cohort_cols:
            for tc in track_cols:
                grad = derive_graduation_year(df, cc, tc)
                if grad.notna().any():
                    gcol = f"{cc}_graduation_year"
                    df[gcol] = grad
                    derived_keys.append(gcol)
                    year_vals.extend(grad.dropna().astype(int).tolist())
                    notes.append(f"Derived graduation_year from {cc} + {tc}")

    raw_min = min(year_vals) if year_vals else 0
    raw_max = max(year_vals) if year_vals else 0

    report = TimeWindowReport(
        dataset=name,
        time_columns=time_cols,
        raw_year_range=(raw_min, raw_max),
        derived_keys=derived_keys,
        chosen_window=(0, 0),  # filled by intersect_windows
        notes=notes,
    )
    return df, report


def intersect_windows(reports: List[TimeWindowReport]) -> Tuple[Tuple[int, int], List[str]]:
    """Compute common window across datasets; return (min_year, max_year) + notes."""
    # Filter out datasets with no valid time columns (raw_year_range == (0, 0))
    valid_reports = [r for r in reports if r.raw_year_range[0] > 0 and r.raw_year_range[1] > 0]
    if not valid_reports:
        return (0, 0), ["No valid year windows found in any dataset"]

    windows = [(r.raw_year_range[0], r.raw_year_range[1]) for r in valid_reports]
    common_min = max(w[0] for w in windows)
    common_max = min(w[1] for w in windows)

    all_reports_str = ', '.join(f'{r.dataset}={r.raw_year_range}' for r in reports)
    notes = [f"Individual windows: {all_reports_str}"]

    if common_min <= common_max:
        notes.append(f"Common intersection across {len(valid_reports)} datasets with time dims: [{common_min}, {common_max}]")
    else:
        notes.append(f"No overlap: max min={common_min} > min max={common_max}; using union [{min(w[0] for w in windows)}, {max(w[1] for w in windows)}]")
        common_min, common_max = min(w[0] for w in windows), max(w[1] for w in windows)

    return (common_min, common_max), notes


if __name__ == "__main__":
    # Quick manual test
    import sys
    test_files = [
        r"C:\Jarvis\data\2014-15_-_2018-19_NYC_Regents_Exam_-_Public_20261203.csv",
        r"C:\Jarvis\data\Graduation_results_for_Cohorts_2012_to_2019_(Classes_of_2016_to_2023)_20261203.csv",
    ]
    reports = []
    for f in test_files:
        df = pd.read_csv(f, nrows=10000, encoding="utf-8-sig")
        df, rpt = normalize_dataset_time(df, Path(f).stem)
        reports.append(rpt)
        print(f"\n=== {rpt.dataset} ===")
        print(f"  time_columns: {rpt.time_columns}")
        print(f"  raw_year_range: {rpt.raw_year_range}")
        print(f"  derived_keys: {rpt.derived_keys}")
        print(f"  notes: {rpt.notes}")
    if len(reports) >= 2:
        window, notes = intersect_windows(reports)
        print(f"\n=== INTERSECTION ===")
        print(f"  window: {window}")
        for n in notes:
            print(f"  {n}")