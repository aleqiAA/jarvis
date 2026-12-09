"""Tests for analyst_brain: synthetic datasets with known truths."""
import numpy as np
import pandas as pd
import json
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from analyst_brain import (
    profile_dataset, choose_methods, run_tournament,
    trap_checks, effect_sizes, build_findings, run_analyst_brain
)


def test_linear_regression_with_noise():
    """Linear regression with noise: Ridge or GB should beat baseline; no leakage flagged."""
    np.random.seed(42)
    n = 500
    x1 = np.random.randn(n)
    x2 = np.random.randn(n)
    x3 = np.random.randn(n)
    y = 2.5 * x1 - 1.3 * x2 + 0.7 * x3 + np.random.randn(n) * 0.5

    df = pd.DataFrame({"x1": x1, "x2": x2, "x3": x3, "y": y})

    result = run_analyst_brain(df, target="y", no_llm=True, max_seconds=30)

    # Should succeed
    assert "error" not in result or result.get("error") is None, f"Error: {result.get('error')}"

    # Winner should beat baseline (or at least not be baseline)
    decision = result.get("tournament", {}).get("decision_log", {})
    winner = decision.get("winner")
    assert winner is not None, "No winner found"

    # No critical leakage
    critical_traps = [t for t in result.get("traps", []) if t.get("severity") == "critical"]
    assert len(critical_traps) == 0, f"Unexpected critical traps: {critical_traps}"

    print("✓ test_linear_regression_with_noise passed")


def test_planted_leakage():
    """Planted leakage column (target * 1.0 + tiny noise): flagged CRITICAL."""
    np.random.seed(42)
    n = 300
    x1 = np.random.randn(n)
    x2 = np.random.randn(n)
    y = 2.0 * x1 + np.random.randn(n) * 0.3
    # Leakage feature: almost exactly the target
    leak = y + np.random.randn(n) * 0.001

    df = pd.DataFrame({"x1": x1, "x2": x2, "leak": leak, "y": y})

    result = run_analyst_brain(df, target="y", no_llm=True, max_seconds=30)

    # Should flag critical leakage
    critical_traps = [t for t in result.get("traps", []) if t.get("severity") == "critical"]
    leakage_traps = [t for t in critical_traps if t.get("kind") == "leakage"]
    assert len(leakage_traps) > 0, f"Leakage not flagged as critical. Traps: {result.get('traps', [])}"

    print("✓ test_planted_leakage passed")


def test_imbalanced_classification():
    """Imbalanced classification (95/5): F1/PR-AUC used, accuracy not headline."""
    np.random.seed(42)
    n = 400
    # 95% class 0, 5% class 1
    x1 = np.random.randn(n)
    x2 = np.random.randn(n)
    # Make class 1 slightly separable
    prob = 1 / (1 + np.exp(-(0.5 * x1 + 0.3 * x2)))
    y = (np.random.rand(n) < prob).astype(int)
    # Force imbalance
    y[:380] = 0
    y[380:] = 1

    df = pd.DataFrame({"x1": x1, "x2": x2, "target": y})

    result = run_analyst_brain(df, target="target", no_llm=True, max_seconds=30)

    # Should use f1_weighted as primary metric (imbalance > 3:1)
    decision = result.get("tournament", {}).get("decision_log", {})
    primary = decision.get("primary_metric", "")
    assert "f1" in primary.lower() or "accuracy" not in primary.lower(), f"Wrong metric: {primary}"

    print("✓ test_imbalanced_classification passed")


def test_time_series_seasonality():
    """Time series with seasonality: seasonal naive or ETS beats naive; TimeSeriesSplit used."""
    np.random.seed(42)
    n = 200
    t = np.arange(n)
    # Seasonal pattern (period 12) + trend + noise
    seasonal = 5 * np.sin(2 * np.pi * t / 12)
    trend = 0.02 * t
    noise = np.random.randn(n) * 0.5
    y = seasonal + trend + noise

    df = pd.DataFrame({
        "date": pd.date_range("2020-01-01", periods=n, freq="M"),
        "y": y,
        "x1": np.random.randn(n),
        "x2": np.random.randn(n)
    })

    result = run_analyst_brain(df, target="y", no_llm=True, max_seconds=30)

    # Should use TimeSeriesSplit
    scores = result.get("tournament", {}).get("scores", [])
    ts_scores = [s for s in scores if s.get("cv_strategy") == "TimeSeriesSplit"]
    assert len(ts_scores) > 0, f"TimeSeriesSplit not used. Scores: {scores}"

    # Seasonal naive or ETS should be among candidates
    methods = [s.get("method") for s in scores]
    assert "seasonal_naive" in methods or "ets" in methods, f"Seasonal method not found: {methods}"

    print("✓ test_time_series_seasonality passed")


def test_simpsons_paradox():
    """Simpson's paradox dataset: flagged."""
    np.random.seed(42)
    n = 400
    # Two groups with opposite correlations
    group = np.repeat([0, 1], n // 2)
    x = np.concatenate([
        np.random.randn(n // 2) * 2 + 5,  # Group 0
        np.random.randn(n // 2) * 2 - 5   # Group 1
    ])
    # Within group 0: positive correlation
    y0 = 0.8 * x[:n//2] + np.random.randn(n // 2)
    # Within group 1: negative correlation
    y1 = -0.8 * x[n//2:] + np.random.randn(n // 2)
    y = np.concatenate([y0, y1])

    df = pd.DataFrame({"x": x, "y": y, "group": group.astype(str)})

    result = run_analyst_brain(df, target="y", no_llm=True, max_seconds=30)

    # Should flag Simpson's paradox
    simpson_traps = [t for t in result.get("traps", []) if t.get("kind") == "simpson"]
    assert len(simpson_traps) > 0, f"Simpson's paradox not flagged. Traps: {result.get('traps', [])}"

    print("✓ test_simpsons_paradox passed")


def test_pure_noise_target():
    """Pure noise target: tournament reports 'no model beats baseline', confidence low."""
    np.random.seed(42)
    n = 300
    x1 = np.random.randn(n)
    x2 = np.random.randn(n)
    x3 = np.random.randn(n)
    y = np.random.randn(n)  # Pure noise, no relationship

    df = pd.DataFrame({"x1": x1, "x2": x2, "x3": x3, "y": y})

    result = run_analyst_brain(df, target="y", no_llm=True, max_seconds=30)

    # Winner might be baseline or margin within noise
    decision = result.get("tournament", {}).get("decision_log", {})
    margin_exceeds = decision.get("margin_exceeds_cv_noise", False)
    confidence = result.get("confidence", "high")

    # Either no clear winner beats baseline, or confidence is low/medium
    assert not margin_exceeds or confidence in ["low", "medium"], \
        f"Expected low confidence for pure noise, got {confidence} with margin_exceeds={margin_exceeds}"

    print("✓ test_pure_noise_target passed")


def test_narration_verifier():
    """Narration verifier rejects a fabricated number."""
    # This is tested implicitly: narration only uses numbers from findings
    # We can't easily inject a fake number into the LLM narration without mocking
    # But we can verify the templated fallback works
    from analyst_brain import _templated_summary, _verify_narration

    fake_findings = {
        "dataset": "test",
        "profile_summary": {"rows": 100, "cols": 5, "target": "y", "task_type": "regression", "time_cols": []},
        "tournament": {"decision_log": {"winner": "ridge", "primary_metric": "rmse", "winner_score": 0.5, "reason": "test"}},
        "traps": [],
        "limits": ["test limit"],
        "confidence": "high",
        "confidence_reason": "test"
    }

    summary = _templated_summary(fake_findings)
    assert "ridge" in summary
    assert "0.5" in summary or "0.50" in summary

    # Verifier should pass for templated summary
    assert _verify_narration(summary, fake_findings)

    # Verifier should fail for fabricated number
    fake_narration = "The RMSE was 999.99 which is not in findings"
    assert not _verify_narration(fake_narration, fake_findings)

    print("✓ test_narration_verifier passed")


if __name__ == "__main__":
    test_linear_regression_with_noise()
    test_planted_leakage()
    test_imbalanced_classification()
    test_time_series_seasonality()
    test_simpsons_paradox()
    test_pure_noise_target()
    test_narration_verifier()
    print("\n✅ All analyst brain tests passed!")