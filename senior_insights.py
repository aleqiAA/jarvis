"""Senior Data Engineer insights: distribution analysis, segments, anomalies, actionable recommendations."""
import numpy as np
import pandas as pd
import json
import warnings
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
from pathlib import Path

warnings.filterwarnings("ignore")

try:
    from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
    from sklearn.inspection import permutation_importance
    from sklearn.preprocessing import LabelEncoder
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA
    from scipy import stats
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False


@dataclass
class Insight:
    """Structured insight with severity, category, and actionable recommendation."""
    title: str
    description: str
    category: str  # 'quality', 'distribution', 'relationship', 'segment', 'anomaly', 'recommendation'
    severity: str  # 'critical', 'high', 'medium', 'low', 'info'
    action: str    # specific actionable recommendation
    evidence: Dict[str, Any]  # supporting statistics
    confidence: float  # 0-1 confidence in the finding


def _is_numeric(series: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(series)


def _is_categorical(series: pd.Series) -> bool:
    return series.nunique() <= 50 and not _is_numeric(series)


def _is_datetime(series: pd.Series) -> bool:
    return pd.api.types.is_datetime64_any_dtype(series)


def _is_id(series: pd.Series) -> bool:
    return series.nunique() == len(series) and len(series) > 10


def analyze_distribution(series: pd.Series, name: str) -> List[Insight]:
    """Deep distribution analysis for numeric columns."""
    insights = []
    x = series.dropna()
    if len(x) < 20 or not _is_numeric(series):
        return insights

    # Zero-inflation check
    zero_pct = (x == 0).mean()
    if zero_pct > 0.3:
        insights.append(Insight(
            title=f"'{name}' is zero-inflated ({zero_pct:.0%} zeros)",
            description=f"High proportion of zeros suggests a two-process generating mechanism (e.g., 'no event' vs 'event with value'). Consider hurdle/zero-inflated models.",
            category="distribution",
            severity="high" if zero_pct > 0.5 else "medium",
            action="Split analysis: model zero vs non-zero separately, or use zero-inflated regression.",
            evidence={"zero_pct": zero_pct, "non_zero_mean": float(x[x > 0].mean()), "non_zero_median": float(x[x > 0].median())},
            confidence=0.9
        ))

    # Heavy tails / outliers via IQR
    q1, q3 = x.quantile([0.25, 0.75])
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    outliers = x[(x < lower) | (x > upper)]
    outlier_pct = len(outliers) / len(x)
    if outlier_pct > 0.05:
        insights.append(Insight(
            title=f"'{name}' has {outlier_pct:.1%} outliers (IQR method)",
            description=f"Outliers range from {outliers.min():,.2f} to {outliers.max():,.2f}. May indicate data quality issues or true extreme events.",
            category="anomaly",
            severity="high" if outlier_pct > 0.15 else "medium",
            action="Investigate top/bottom 1% rows. Cap at percentiles (e.g., 1st/99th) for modeling, or use robust scalers.",
            evidence={"outlier_count": len(outliers), "outlier_pct": outlier_pct, "bounds": [float(lower), float(upper)], "extreme_min": float(outliers.min()), "extreme_max": float(outliers.max())},
            confidence=0.85
        ))

    # Multimodality check (Hartigan's dip test approximation via histogram peaks)
    hist, bins = np.histogram(x, bins=min(30, len(x.unique())))
    peaks = sum(1 for i in range(1, len(hist)-1) if hist[i] > hist[i-1] and hist[i] > hist[i+1])
    if peaks >= 2:
        insights.append(Insight(
            title=f"'{name}' appears multimodal ({peaks} peaks detected)",
            description="Multiple peaks suggest distinct subpopulations. A single mean/median is misleading.",
            category="distribution",
            severity="medium",
            action="Segment by a categorical column (e.g., region, product, cohort) and analyze each group separately. Consider mixture models.",
            evidence={"n_peaks": peaks, "mean": float(x.mean()), "median": float(x.median()), "std": float(x.std())},
            confidence=0.7
        ))

    # Skewness with actionable interpretation
    skew = x.skew()
    if abs(skew) > 2:
        direction = "right" if skew > 0 else "left"
        insights.append(Insight(
            title=f"'{name}' is extremely {direction}-skewed (skew={skew:.2f})",
            description=f"Mean ({x.mean():,.2f}) is {'much larger' if skew > 0 else 'much smaller'} than median ({x.median():,.2f}). Standard parametric tests will be invalid.",
            category="distribution",
            severity="high",
            action=f"Apply log/Box-Cox transform before linear modeling. Use median/IQR for summary stats. Consider quantile regression.",
            evidence={"skew": float(skew), "mean": float(x.mean()), "median": float(x.median()), "recommended_transform": "log1p" if skew > 0 else "sqrt"},
            confidence=0.95
        ))

    # High cardinality numeric that might be categorical (e.g., zip codes, IDs)
    if x.nunique() < 20 and len(x) > 100:
        unique_ratio = x.nunique() / len(x)
        if unique_ratio < 0.05:
            insights.append(Insight(
                title=f"'{name}' is numeric but low-cardinality ({x.nunique()} unique values, {unique_ratio:.1%} ratio)",
                description="Likely a categorical variable encoded as integers (e.g., status codes, ratings). Treating as continuous is wrong.",
                category="quality",
                severity="medium",
                action="Convert to categorical dtype. Use one-hot/ordinal encoding for modeling.",
                evidence={"unique_values": int(x.nunique()), "sample_values": sorted(x.unique()[:10].tolist())},
                confidence=0.8
            ))

    return insights


def analyze_categorical(series: pd.Series, name: str, df: pd.DataFrame) -> List[Insight]:
    """Deep categorical analysis: dominance, rare categories, target leakage signals."""
    insights = []
    x = series.dropna()
    if len(x) < 10 or not _is_categorical(series):
        return insights

    vc = x.value_counts(normalize=True)
    top_pct = vc.iloc[0]

    # Extreme dominance
    if top_pct > 0.9:
        insights.append(Insight(
            title=f"'{name}' is dominated by '{vc.index[0]}' ({top_pct:.1%})",
            description="Near-constant feature provides no discriminative power. May indicate data collection bias or a filter applied upstream.",
            category="quality",
            severity="high",
            action="Drop for modeling unless the rare class is the target (e.g., fraud). If target, use stratified sampling.",
            evidence={"dominant_value": str(vc.index[0]), "dominant_pct": float(top_pct), "n_categories": int(len(vc))},
            confidence=0.95
        ))
    elif top_pct > 0.6:
        insights.append(Insight(
            title=f"'{name}' is imbalanced: top category '{vc.index[0]}' is {top_pct:.1%}",
            description="Moderate imbalance. May affect model performance on minority classes.",
            category="quality",
            severity="medium",
            action="Use class weights, SMOTE, or stratified CV. Report per-class metrics, not just accuracy.",
            evidence={"dominant_value": str(vc.index[0]), "dominant_pct": float(top_pct), "n_categories": int(len(vc))},
            confidence=0.8
        ))

    # Rare categories (long tail)
    rare = vc[vc < 0.01]
    if len(rare) > 5:
        insights.append(Insight(
            title=f"'{name}' has {len(rare)} rare categories (<1% each, {rare.sum():.1%} combined)",
            description="Many sparse categories increase dimensionality and overfitting risk.",
            category="quality",
            severity="medium",
            action="Bucket rare categories into 'Other' or use target encoding with smoothing.",
            evidence={"rare_count": int(len(rare)), "rare_combined_pct": float(rare.sum())},
            confidence=0.85
        ))

    # Potential target leakage: high cardinality + correlation with target (if target-like col exists)
    return insights


def analyze_relationships(df: pd.DataFrame) -> List[Insight]:
    """Cross-column relationships: functional dependencies, proxy detection, redundancy."""
    insights = []
    numeric_cols = [c for c in df.columns if _is_numeric(df[c]) and not _is_id(df[c])]
    cat_cols = [c for c in df.columns if _is_categorical(df[c]) and not _is_id(df[c])]

    # Functional dependency: A -> B (B determined by A)
    for a in cat_cols:
        for b in numeric_cols:
            if a == b:
                continue
            grouped = df.groupby(a)[b].agg(['mean', 'std', 'count'])
            # If std is near 0 for all groups, b is functionally dependent on a
            if (grouped['std'].fillna(0) < grouped['mean'].abs() * 0.01).all() and grouped['count'].min() >= 5:
                insights.append(Insight(
                    title=f"Functional dependency detected: '{a}' → '{b}'",
                    description=f"'{b}' is nearly constant within each '{a}' group. One column is redundant.",
                    category="relationship",
                    severity="medium",
                    action="Drop one column to reduce multicollinearity. Keep the one with business meaning.",
                    evidence={"determinant": a, "dependent": b, "group_means": grouped['mean'].to_dict()},
                    confidence=0.9
                ))

    # Near-duplicate numeric columns (correlation > 0.98)
    if len(numeric_cols) >= 2:
        corr_matrix = df[numeric_cols].corr()
        for i, a in enumerate(numeric_cols):
            for b in numeric_cols[i+1:]:
                r = corr_matrix.loc[a, b]
                if abs(r) > 0.98:
                    insights.append(Insight(
                        title=f"Near-duplicate columns: '{a}' ↔ '{b}' (r={r:.3f})",
                        description="Nearly identical information. Increases dimensionality without new signal.",
                        category="relationship",
                        severity="high",
                        action="Drop one. Keep the one with better interpretability or fewer missing values.",
                        evidence={"col_a": a, "col_b": b, "correlation": float(r)},
                        confidence=0.99
                    ))

    return insights


def detect_segments(df: pd.DataFrame, max_clusters: int = 5) -> List[Insight]:
    """Unsupervised segmentation to find natural cohorts."""
    insights = []
    if not SKLEARN_AVAILABLE or len(df) < 50:
        return insights

    numeric_cols = [c for c in df.columns if _is_numeric(df[c]) and not _is_id(df[c]) and df[c].notna().sum() > len(df) * 0.5]
    if len(numeric_cols) < 2:
        return insights

    # Prepare data: fill NA with median, standardize
    X = df[numeric_cols].fillna(df[numeric_cols].median())
    X_scaled = (X - X.mean()) / X.std()

    # Try KMeans with different k, pick by silhouette
    best_k, best_score = 2, -1
    for k in range(2, min(max_clusters, len(X) // 10) + 1):
        try:
            km = KMeans(n_clusters=k, n_init=10, random_state=42)
            labels = km.fit_predict(X_scaled)
            from sklearn.metrics import silhouette_score
            score = silhouette_score(X_scaled, labels)
            if score > best_score:
                best_score, best_k = score, k
        except Exception:
            continue

    if best_score > 0.3:  # Meaningful separation
        km = KMeans(n_clusters=best_k, n_init=10, random_state=42)
        df['_segment'] = km.fit_predict(X_scaled)

        segment_sizes = df['_segment'].value_counts().sort_index()
        insights.append(Insight(
            title=f"Natural segments discovered: {best_k} clusters (silhouette={best_score:.2f})",
            description=f"Data naturally splits into {best_k} groups. Segment sizes: {segment_sizes.to_dict()}. "
                        f"Each segment has distinct numeric profiles.",
            category="segment",
            severity="high",
            action="Profile each segment: compare means of key metrics. Name segments by their distinguishing features. Use as cohort feature in modeling.",
            evidence={"n_segments": best_k, "silhouette": float(best_score), "segment_sizes": segment_sizes.to_dict(),
                      "segment_means": df.groupby('_segment')[numeric_cols].mean().to_dict()},
            confidence=0.8
        ))
        df.drop(columns=['_segment'], inplace=True)

    return insights


def feature_importance_analysis(df: pd.DataFrame, target_hint: str = None) -> List[Insight]:
    """ML-based feature importance to find predictive signals."""
    insights = []
    if not SKLEARN_AVAILABLE or len(df) < 30:
        return insights

    numeric_cols = [c for c in df.columns if _is_numeric(df[c]) and not _is_id(df[c]) and df[c].notna().sum() > len(df) * 0.5]
    if len(numeric_cols) < 2:
        return insights

    # Try each numeric column as target, find best predictable ones
    for target in numeric_cols[:5]:  # Limit to avoid explosion
        X = df[numeric_cols].drop(columns=[target]).fillna(df[numeric_cols].median())
        y = df[target].fillna(df[target].median())

        if y.nunique() < 5:  # Classification
            le = LabelEncoder()
            y_enc = le.fit_transform(y.astype(str))
            if len(set(y_enc)) < 2:
                continue
            model = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42, n_jobs=-1)
            model.fit(X, y_enc)
            importances = model.feature_importances_
            task_type = "classification"
        else:  # Regression
            model = RandomForestRegressor(n_estimators=100, max_depth=5, random_state=42, n_jobs=-1)
            model.fit(X, y)
            importances = model.feature_importances_
            task_type = "regression"

        # Top features
        feat_imp = sorted(zip(X.columns, importances), key=lambda x: x[1], reverse=True)[:3]
        top_feat = feat_imp[0]
        if top_feat[1] > 0.15:  # Meaningful importance
            insights.append(Insight(
                title=f"'{target}' is predictable from '{top_feat[0]}' (importance={top_feat[1]:.2f}, {task_type})",
                description=f"Random Forest {task_type} shows '{top_feat[0]}' is the strongest predictor of '{target}'. "
                            f"Top 3: {', '.join(f'{f} ({i:.2f})' for f, i in feat_imp)}.",
                category="relationship",
                severity="medium",
                action=f"Engineer features from '{top_feat[0]}' (interactions, bins, lags). Check for leakage: is '{top_feat[0]}' available at prediction time?",
                evidence={"target": target, "top_features": {f: float(i) for f, i in feat_imp}, "task_type": task_type},
                confidence=0.75
            ))

    return insights


def time_series_insights(df: pd.DataFrame) -> List[Insight]:
    """Time-series specific: trend, seasonality, gaps, structural breaks."""
    insights = []
    date_cols = [c for c in df.columns if _is_datetime(df[c])]
    if not date_cols:
        return insights

    date_col = date_cols[0]
    d = df.sort_values(date_col).dropna(subset=[date_col])

    # Gap analysis
    d['_gap'] = d[date_col].diff().dt.days
    median_gap = d['_gap'].median()
    max_gap = d['_gap'].max()
    if max_gap > median_gap * 5:
        insights.append(Insight(
            title=f"Large time gaps detected in '{date_col}' (max={max_gap:.0f} days, median={median_gap:.0f})",
            description="Irregular time intervals break standard time-series assumptions (ARIMA, exponential smoothing).",
            category="quality",
            severity="medium",
            action="Resample to regular frequency (forward-fill or interpolate). Or use irregular-time models (Gaussian Processes, RNNs with time embeddings).",
            evidence={"max_gap_days": float(max_gap), "median_gap_days": float(median_gap), "total_span_days": float((d[date_col].max() - d[date_col].min()).days)},
            confidence=0.85
        ))

    # Monotonic trend in numeric columns over time
    numeric_cols = [c for c in df.columns if _is_numeric(df[c]) and not _is_id(df[c])]
    for num_col in numeric_cols[:5]:
        if d[num_col].notna().sum() < 20:
            continue
        x = np.arange(len(d))
        y = d[num_col].fillna(d[num_col].median()).values
        slope, _, r_value, p_value, _ = stats.linregress(x, y)
        if p_value < 0.01 and abs(r_value) > 0.3:
            direction = "increasing" if slope > 0 else "decreasing"
            insights.append(Insight(
                title=f"'{num_col}' has significant {direction} trend over time (r={r_value:.2f}, p={p_value:.3f})",
                description=f"Linear trend explains {r_value**2:.0%} of variance. Non-stationary — differencing needed for ARIMA.",
                category="distribution",
                severity="medium",
                action="Difference the series (y_t - y_{t-1}) for stationary modeling. Or include time as explicit feature in ML models.",
                evidence={"column": num_col, "slope_per_day": float(slope), "r_squared": float(r_value**2), "p_value": float(p_value)},
                confidence=0.8
            ))

    d.drop(columns=['_gap'], inplace=True, errors='ignore')
    return insights


def actionable_recommendations(df: pd.DataFrame, all_insights: List[Insight]) -> List[Insight]:
    """Generate prioritized actionable recommendations from all findings."""
    recs = []

    # Collect critical/high severity issues
    critical = [i for i in all_insights if i.severity in ('critical', 'high')]
    if not critical:
        return recs

    # Data cleaning priority
    quality_issues = [i for i in critical if i.category == 'quality']
    if quality_issues:
        recs.append(Insight(
            title="PRIORITY: Fix data quality issues before modeling",
            description=f"Found {len(quality_issues)} high-severity quality issues: " +
                        "; ".join(i.title for i in quality_issues[:3]),
            category="recommendation",
            severity="critical",
            action="Run cleaning pipeline (deduplication, outlier capping, rare category bucketing, type correction) before any modeling.",
            evidence={"issues": [i.title for i in quality_issues]},
            confidence=0.95
        ))

    # Redundancy removal
    redundant = [i for i in critical if i.category == 'relationship' and 'duplicate' in i.title.lower() or 'functional' in i.title.lower()]
    if redundant:
        recs.append(Insight(
            title="PRIORITY: Remove redundant columns",
            description=f"Found {len(redundant)} near-duplicate or functionally dependent column pairs.",
            category="recommendation",
            severity="high",
            action="Drop one column from each redundant pair. Retain the column with business meaning or fewer nulls.",
            evidence={"pairs": [i.evidence for i in redundant]},
            confidence=0.95
        ))

    # Segmentation opportunity
    segments = [i for i in all_insights if i.category == 'segment']
    if segments:
        recs.append(Insight(
            title="OPPORTUNITY: Build segment-specific models",
            description=f"Natural segments found (silhouette={segments[0].evidence.get('silhouette', 'N/A'):.2f}). "
                        f"Global model may underperform vs. segment-specific models.",
            category="recommendation",
            severity="medium",
            action="Train separate models per segment, or add segment as feature. Compare global vs. segmented performance.",
            evidence={"segments": [s.evidence for s in segments]},
            confidence=0.8
        ))

    # Feature engineering targets
    pred_insights = [i for i in all_insights if i.category == 'relationship' and 'predictable' in i.title.lower()]
    if pred_insights:
        recs.append(Insight(
            title="FEATURE ENGINEERING: Strong predictive signals detected",
            description=f"{len(pred_insights)} target columns have clear top predictors. "
                        f"Example: {pred_insights[0].title}",
            category="recommendation",
            severity="medium",
            action="Create interaction features, binned versions, and lag features from top predictors. Validate no leakage.",
            evidence={"targets": [i.evidence.get('target') for i in pred_insights]},
            confidence=0.75
        ))

    return recs


def generate_senior_insights(df: pd.DataFrame, dataset_name: str = "") -> Dict[str, Any]:
    """Main entry point: run all analyses and return structured report."""
    all_insights = []

    # Column-level analyses
    for col in df.columns:
        if _is_numeric(df[col]):
            all_insights.extend(analyze_distribution(df[col], col))
        elif _is_categorical(df[col]):
            all_insights.extend(analyze_categorical(df[col], col, df))

    # Cross-column analyses
    all_insights.extend(analyze_relationships(df))
    all_insights.extend(detect_segments(df))
    all_insights.extend(feature_importance_analysis(df))
    all_insights.extend(time_series_insights(df))

    # Actionable recommendations
    all_insights.extend(actionable_recommendations(df, all_insights))

    # Sort by severity then confidence
    severity_order = {'critical': 0, 'high': 1, 'medium': 2, 'low': 3, 'info': 4}
    all_insights.sort(key=lambda i: (severity_order.get(i.severity, 5), -i.confidence))

    # Convert to serializable format
    return {
        "dataset": dataset_name,
        "total_insights": len(all_insights),
        "by_category": {cat: len([i for i in all_insights if i.category == cat]) for cat in
                        ['quality', 'distribution', 'relationship', 'segment', 'anomaly', 'recommendation']},
        "by_severity": {sev: len([i for i in all_insights if i.severity == sev]) for sev in
                        ['critical', 'high', 'medium', 'low', 'info']},
        "insights": [
            {
                "title": i.title,
                "description": i.description,
                "category": i.category,
                "severity": i.severity,
                "action": i.action,
                "evidence": i.evidence,
                "confidence": round(i.confidence, 2)
            }
            for i in all_insights
        ]
    }


if __name__ == "__main__":
    # Quick test on a sample
    import sys
    test_file = sys.argv[1] if len(sys.argv) > 1 else None
    if test_file:
        df = pd.read_csv(test_file, nrows=10000)
        result = generate_senior_insights(df, Path(test_file).stem)
        print(json.dumps(result, indent=2, default=str))