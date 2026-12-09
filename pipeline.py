#!/usr/bin/env python3
"""
Headless pipeline: load → clean → time-normalize → insights → charts → store.
Run: python pipeline.py <path-to-dataset> [--name NAME] [--out-dir DIR]

Produces per dataset:
  - SQLite database (data table)
  - insights.json (insights, quality, time report, charts, cleaning log)
"""

import os
import sys
import json
import sqlite3
import argparse
import contextlib
import io
import importlib.util
import traceback
from pathlib import Path
from typing import Optional

import pandas as pd

# ─── Configure per-run output dir BEFORE importing jarvis ───
DEFAULT_OUT_ROOT = Path(os.environ.get("JARVIS_OUT_DIR", r"C:\Jarvis\output"))
DEFAULT_OUT_ROOT.mkdir(parents=True, exist_ok=True)
os.environ["JARVIS_HOME"] = str(DEFAULT_OUT_ROOT.parent)  # so jarvis.OUT_DIR follows

# ─── Import jarvis module ───
JARVIS_PY = Path(__file__).with_name("jarvis.py")
spec = importlib.util.spec_from_file_location("jarvis", JARVIS_PY)
J = importlib.util.module_from_spec(spec)
with contextlib.redirect_stdout(io.StringIO()):
    spec.loader.exec_module(J)

# Ensure PNG output mode
J.S.chart_mode = "png"

# ─── Import time_norm ───
from time_norm import normalize_dataset_time, intersect_windows, TimeWindowReport

# ─── Import senior insights ───
try:
    from senior_insights import generate_senior_insights
    SENIOR_INSIGHTS_AVAILABLE = True
except ImportError:
    SENIOR_INSIGHTS_AVAILABLE = False
    print("⚠️ senior_insights module not available (install scikit-learn for advanced insights)")

# ─── Import analyst brain ───
try:
    from analyst_brain import run_analyst_brain
    ANALYST_BRAIN_AVAILABLE = True
except ImportError as e:
    ANALYST_BRAIN_AVAILABLE = False
    print(f"⚠️ analyst_brain module not available: {e}")


def quiet(fn, *a, **k):
    """Suppress stdout from a function call."""
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **k)


def run_pipeline(
    input_path: str,
    name: Optional[str] = None,
    out_dir: Optional[Path] = None,
    existing_reports: Optional[list] = None,
    goal: Optional[str] = None,
    target: Optional[str] = None,
    no_llm: bool = False,
    max_seconds: int = 60
):
    """Run the full pipeline on a single dataset."""
    out_dir = out_dir or (DEFAULT_OUT_ROOT / (name or Path(input_path).stem))
    out_dir.mkdir(parents=True, exist_ok=True)

    log = []
    dataset_name = name or Path(input_path).stem

    # ── 1. INGEST ──
    print(f"📥 Ingesting: {input_path}")
    df = J.robust_read(input_path, log=log)

    # ── 2. CLEAN ──
    print("🧹 Cleaning...")
    df = J.to_numeric_cols(df, log=log, soft=True)
    df = J.smart_clean(df, log=log)

    # ── 3. TIME NORMALIZE ──
    print("🕐 Normalizing time...")
    df, time_report = normalize_dataset_time(df, dataset_name)

    # If we have reports from other datasets, compute intersection
    all_reports = (existing_reports or []) + [time_report]
    common_window, window_notes = intersect_windows(all_reports)
    time_report.chosen_window = common_window
    time_report.notes.extend(window_notes)

    # ── 4. UNDERSTAND ──
    print("📊 Computing insights...")
    insights = J.insight_lines(df)
    quality = J.quality_lines(df)

    # ── 4b. SENIOR INSIGHTS (ML-powered deep analysis) ──
    senior_insights = None
    if SENIOR_INSIGHTS_AVAILABLE:
        print("🧠 Computing senior data engineer insights...")
        senior_insights = generate_senior_insights(df, dataset_name)
        print(f"   Found {senior_insights['total_insights']} insights "
              f"({senior_insights['by_severity'].get('critical', 0)} critical, "
              f"{senior_insights['by_severity'].get('high', 0)} high, "
              f"{senior_insights['by_severity'].get('medium', 0)} medium)")

    # ── 5. ANALYZE (evidence-based ML tournament) ──
    analysis = None
    if ANALYST_BRAIN_AVAILABLE:
        print("🧠 Running evidence-based analysis tournament...")
        try:
            analysis = run_analyst_brain(
                df, goal=goal, target=target, no_llm=no_llm, max_seconds=max_seconds, log=log, dataset_name=dataset_name
            )
            if analysis.get("error"):
                print(f"   ⚠️ Analysis error: {analysis['error']}")
            else:
                decision = analysis.get("tournament", {}).get("decision_log", {})
                winner = decision.get("winner")
                confidence = analysis.get("confidence", "low")
                print(f"   Winner: {winner or 'none'} | Confidence: {confidence}")
        except Exception as e:
            print(f"   ⚠️ Analysis failed: {e}")
            analysis = {"error": str(e), "traceback": traceback.format_exc()}

    # ── 6. CHARTS (via dashboard specs) ──
    print("📈 Generating charts...")
    specs, _ = J._dashboard_specs(df)
    chart_paths = []
    for i, spec in enumerate(specs):
        try:
            path = J._save_spec_png(spec, f"{dataset_name}_chart_{i}", show=False)
            if not path.endswith(".png"):
                path = path + ".png"
            chart_paths.append(path)
        except Exception as e:
            print(f"  ⚠️ Chart {i} failed: {e}")

    # ── 6. STORE ──
    print("💾 Storing artifacts...")
    # Write SQLite
    db_path = out_dir / f"{dataset_name}.db"
    conn = sqlite3.connect(db_path)
    df.to_sql("data", conn, if_exists="replace", index=False)
    conn.close()

    # Write analysis.json (separate file for the evidence-based analysis)
    if analysis:
        analysis_path = out_dir / "analysis.json"
        with open(analysis_path, "w", encoding="utf-8") as f:
            json.dump(analysis, f, indent=2, default=str)
        print(f"   Analysis: {analysis_path}")

    # Store insights + quality + time_report + chart_paths + senior_insights + analysis_summary
    insights_data = {
        "dataset": dataset_name,
        "source_file": str(input_path),
        "rows": int(len(df)),
        "columns": list(df.columns),
        "dtypes": {c: str(df[c].dtype) for c in df.columns},
        "insights": insights,
        "quality": quality,
        "senior_insights": senior_insights,
        "analysis": analysis,
        "time_report": {
            "dataset": time_report.dataset,
            "time_columns": time_report.time_columns,
            "raw_year_range": time_report.raw_year_range,
            "derived_keys": time_report.derived_keys,
            "chosen_window": time_report.chosen_window,
            "notes": time_report.notes,
        },
        "charts": [str(p) for p in chart_paths],
        "log": log,
    }
    insights_path = out_dir / "insights.json"
    with open(insights_path, "w", encoding="utf-8") as f:
        json.dump(insights_data, f, indent=2, default=str)

    print(f"✅ Pipeline complete → {out_dir}")
    print(f"   DB: {db_path}")
    print(f"   Insights: {insights_path}")
    print(f"   Charts: {len(chart_paths)} generated")
    return insights_data, time_report


def main():
    ap = argparse.ArgumentParser(description="Run Jarvis headless pipeline on a dataset")
    ap.add_argument("input", help="Path to CSV/Excel file")
    ap.add_argument("--name", help="Dataset name (default: file stem)")
    ap.add_argument("--out-dir", type=Path, help="Override output directory")
    ap.add_argument("--goal", help="Analysis goal description (e.g., 'predict student scores')")
    ap.add_argument("--target", help="Target column name (overrides auto-detection)")
    ap.add_argument("--no-llm", action="store_true", help="Disable Ollama narration")
    ap.add_argument("--max-seconds", type=int, default=60, help="Max seconds per candidate model")
    args = ap.parse_args()

    run_pipeline(
        args.input,
        args.name,
        args.out_dir,
        goal=args.goal,
        target=args.target,
        no_llm=args.no_llm,
        max_seconds=args.max_seconds
    )


if __name__ == "__main__":
    main()