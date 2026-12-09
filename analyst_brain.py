"""Evidence-based ANALYZE brain: profiles data, chooses methods by deterministic rules,
runs tournaments under CV, checks traps, computes effect sizes, emits structured JSON."""
import warnings
import json
import time
import numpy as np
import pandas as pd
from typing import Optional, List, Dict, Any, Tuple
from dataclasses import dataclass, asdict
from pathlib import Path
from copy import deepcopy
import traceback

# ML imports
from sklearn.base import clone
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import (
    cross_val_score, StratifiedKFold, KFold, TimeSeriesSplit, train_test_split
)
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge, LogisticRegression, LinearRegression
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier, IsolationForest
from sklearn.cluster import KMeans
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score,
    accuracy_score, f1_score, roc_auc_score, silhouette_score
)
from sklearn.inspection import permutation_importance
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import VarianceThreshold
from scipy import stats
from scipy.stats import shapiro, normaltest
import statsmodels.api as sm
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.stats.outliers_influence import variance_inflation_factor

# Suppress routine warnings
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

# ─── Configuration ───
MAX_PROFILE_ROWS = 200_000
CV_FOLDS = 5
MAX_CANDIDATE_SECONDS = 60
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)


# ─── Data Structures ───
@dataclass
class MethodPlan:
    """Plan for a single candidate method with rationale."""
    method: str
    why_chosen: str
    metrics: List[str]
    cv_strategy: str
    params: Dict[str, Any]

    def to_dict(self):
        return asdict(self)


@dataclass
class Finding:
    """A single trap check or effect finding."""
    kind: str  # 'leakage', 'multicollinearity', 'outlier_influence', 'normality', 'temporal_leakage', 'simpson', 'effect'
    severity: str  # 'info', 'warn', 'critical'
    message: str
    evidence: Dict[str, Any]
    action: str

    def to_dict(self):
        return asdict(self)


# ─── Utility Functions ───
def _safe_sample(df: pd.DataFrame, max_rows: int = MAX_PROFILE_ROWS) -> Tuple[pd.DataFrame, bool]:
    """Sample dataframe if too large. Returns (sampled_df, was_sampled)."""
    if len(df) > max_rows:
        return df.sample(n=max_rows, random_state=RANDOM_SEED), True
    return df, False


def _is_numeric(series: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(series)


def _is_categorical(series: pd.Series) -> bool:
    return (series.nunique() <= 50) and not _is_numeric(series)


def _is_datetime(series: pd.Series) -> bool:
    return pd.api.types.is_datetime64_any_dtype(series)


def _is_id_like(series: pd.Series) -> bool:
    """High cardinality unique identifier.
    Excludes continuous numeric variables (float with many unique values)."""
    if len(series) <= 10:
        return False
    unique_ratio = series.nunique() / len(series)
    if unique_ratio <= 0.95:
        return False
    # Continuous floats with many unique values are NOT ID-like
    if _is_numeric(series) and series.dtype.kind == 'f':
        return False
    # Integer columns with high cardinality might be IDs
    return True


def _is_constant(series: pd.Series) -> bool:
    return series.nunique() <= 1


def _time_cols(df: pd.DataFrame) -> List[str]:
    return [c for c in df.columns if _is_datetime(df[c])]


def _numeric_cols(df: pd.DataFrame, exclude: List[str] = None) -> List[str]:
    exclude = exclude or []
    return [c for c in df.columns if _is_numeric(df[c]) and c not in exclude]


def _categorical_cols(df: pd.DataFrame, exclude: List[str] = None) -> List[str]:
    exclude = exclude or []
    return [c for c in df.columns if _is_categorical(df[c]) and c not in exclude]


def _bootstrap_ci(values: np.ndarray, confidence: float = 0.95) -> Tuple[float, float]:
    """Percentile bootstrap CI."""
    if len(values) < 2:
        return float(np.mean(values)), float(np.mean(values))
    n_boot = 1000
    boots = np.random.choice(values, size=(n_boot, len(values)), replace=True).mean(axis=1)
    alpha = (1 - confidence) / 2
    return float(np.percentile(boots, alpha * 100)), float(np.percentile(boots, (1 - alpha) * 100))


# ─── 1. PROFILE DATASET ───
def profile_dataset(df: pd.DataFrame, goal: Optional[str] = None) -> Dict[str, Any]:
    """Profile the dataset: structure, quality, candidate targets."""
    original_len = len(df)
    df, was_sampled = _safe_sample(df)

    profile = {
        "rows": int(original_len),
        "profiled_rows": int(len(df)),
        "was_sampled": was_sampled,
        "cols": int(len(df.columns)),
        "dtypes": {c: str(df[c].dtype) for c in df.columns},
        "memory_mb": float(df.memory_usage(deep=True).sum() / 1e6),
        "missing_pct": {c: float(df[c].isna().mean()) for c in df.columns},
        "cardinality": {c: int(df[c].nunique()) for c in df.columns},
        "skew": {},
        "kurtosis": {},
        "outlier_share_iqr": {},
        "duplicate_rows": int(df.duplicated().sum()),
        "id_like_cols": [],
        "constant_cols": [],
        "time_cols": _time_cols(df),
        "candidate_targets": [],
    }

    # Numeric stats
    for c in df.columns:
        if _is_numeric(df[c]):
            x = df[c].dropna()
            if len(x) > 1:
                profile["skew"][c] = float(x.skew())
                profile["kurtosis"][c] = float(x.kurtosis())
                q1, q3 = x.quantile([0.25, 0.75])
                iqr = q3 - q1
                if iqr > 0:
                    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
                    outliers = ((x < lower) | (x > upper)).sum()
                    profile["outlier_share_iqr"][c] = float(outliers / len(x))
                else:
                    profile["outlier_share_iqr"][c] = 0.0

    # ID-like and constant columns
    for c in df.columns:
        if _is_id_like(df[c]):
            profile["id_like_cols"].append(c)
        if _is_constant(df[c]):
            profile["constant_cols"].append(c)

    # Candidate targets: rank by signal potential
    exclude_modeling = set(profile["id_like_cols"] + profile["constant_cols"])
    for c in df.columns:
        if c in exclude_modeling:
            continue
        missing = profile["missing_pct"][c]
        if missing > 0.5:
            continue

        if _is_numeric(df[c]):
            # Regression target: prefer high variance, low missing, not too skewed
            variance = float(df[c].var())
            skew_abs = abs(profile["skew"].get(c, 0))
            score = variance / (1 + missing * 10 + skew_abs)
            profile["candidate_targets"].append({
                "column": c,
                "task_type": "regression",
                "reason": f"Numeric, variance={variance:.2f}, missing={missing:.0%}, skew={skew_abs:.2f}",
                "score": score,
            })
        elif _is_categorical(df[c]):
            # Classification target: prefer balanced, low missing
            vc = df[c].value_counts(normalize=True)
            balance = 1 - vc.iloc[0]  # 0 = perfectly imbalanced, ~0.5 = balanced
            score = balance / (1 + missing * 10)
            profile["candidate_targets"].append({
                "column": c,
                "task_type": "classification",
                "reason": f"Categorical, {len(vc)} classes, top={vc.iloc[0]:.0%}, missing={missing:.0%}",
                "score": score,
            })

    profile["candidate_targets"].sort(key=lambda x: x["score"], reverse=True)

    # Class balance for top categorical target
    if profile["candidate_targets"]:
        top_cat = next((t for t in profile["candidate_targets"] if t["task_type"] == "classification"), None)
        if top_cat:
            vc = df[top_cat["column"]].value_counts()
            profile["class_balance"] = {str(k): int(v) for k, v in vc.items()}

    return profile


# ─── 2. CHOOSE METHODS ───
def choose_methods(profile: Dict[str, Any], goal: Optional[str] = None, target: Optional[str] = None) -> List[MethodPlan]:
    """Deterministic method selection based on profile."""
    plans = []
    n = profile["profiled_rows"]
    time_cols = profile.get("time_cols", [])
    has_time = len(time_cols) > 0

    # Determine target
    if target:
        if target not in [c["column"] for c in profile["candidate_targets"]]:
            raise ValueError(f"Target '{target}' not in candidate targets")
        task_type = next(c["task_type"] for c in profile["candidate_targets"] if c["column"] == target)
    elif profile["candidate_targets"]:
        task_type = profile["candidate_targets"][0]["task_type"]
        target = profile["candidate_targets"][0]["column"]
    else:
        task_type = "unsupervised"
        target = None

    # Exclude target from features
    exclude = profile["id_like_cols"] + profile["constant_cols"]
    if target:
        exclude = exclude + [target]

    # ── Supervised: Regression ───
    if task_type == "regression":
        plans.append(MethodPlan(
            method="baseline_mean",
            why_chosen="Dumb baseline: predict mean of target",
            metrics=["rmse", "mae", "r2"],
            cv_strategy="TimeSeriesSplit" if has_time else "KFold",
            params={}
        ))
        plans.append(MethodPlan(
            method="ridge",
            why_chosen="Regularized linear baseline; handles collinearity; fast",
            metrics=["rmse", "mae", "r2"],
            cv_strategy="TimeSeriesSplit" if has_time else "KFold",
            params={"alpha": 1.0}
        ))
        if n >= 200:
            plans.append(MethodPlan(
                method="hist_gradient_boosting",
                why_chosen="Non-linear, handles missing natively, fast, good default",
                metrics=["rmse", "mae", "r2"],
                cv_strategy="TimeSeriesSplit" if has_time else "KFold",
                params={"max_iter": 200, "learning_rate": 0.1, "max_depth": 6, "random_state": RANDOM_SEED}
            ))

    # ── Supervised: Classification ───
    elif task_type == "classification":
        # Check imbalance
        if target and target in profile.get("class_balance", {}):
            counts = list(profile["class_balance"][target].values())
            imbalance_ratio = max(counts) / min(counts) if min(counts) > 0 else 999
        else:
            imbalance_ratio = 1

        primary_metric = "f1_weighted" if imbalance_ratio > 3 else "accuracy"

        plans.append(MethodPlan(
            method="baseline_majority",
            why_chosen=f"Dumb baseline: predict majority class (imbalance_ratio={imbalance_ratio:.1f})",
            metrics=[primary_metric],
            cv_strategy="StratifiedKFold" if not has_time else "TimeSeriesSplit",
            params={}
        ))
        plans.append(MethodPlan(
            method="logistic_regression",
            why_chosen="Linear baseline with class weights for imbalance",
            metrics=[primary_metric],
            cv_strategy="StratifiedKFold" if not has_time else "TimeSeriesSplit",
            params={"class_weight": "balanced", "max_iter": 500, "random_state": RANDOM_SEED}
        ))
        if n >= 200:
            plans.append(MethodPlan(
                method="hist_gradient_boosting",
                why_chosen="Non-linear, handles missing natively, class_weight for imbalance",
                metrics=[primary_metric],
                cv_strategy="StratifiedKFold" if not has_time else "TimeSeriesSplit",
                params={"max_iter": 200, "learning_rate": 0.1, "max_depth": 6, "class_weight": "balanced", "random_state": RANDOM_SEED}
            ))

    # ── Unsupervised ───
    else:
        # Clustering
        if n >= 50:
            numeric_features = len(_numeric_cols(pd.DataFrame(profile["dtypes"], index=[0]).T, exclude))
            if numeric_features >= 2:
                plans.append(MethodPlan(
                    method="kmeans_silhouette",
                    why_chosen="Unsupervised: find natural clusters via silhouette sweep (k=2..8)",
                    metrics=["silhouette"],
                    cv_strategy="none",
                    params={"k_range": (2, min(8, n // 10)), "n_init": 10, "random_state": RANDOM_SEED}
                ))

        # Anomaly detection
        if n >= 100:
            numeric_features = len(_numeric_cols(pd.DataFrame(profile["dtypes"], index=[0]).T, exclude))
            if numeric_features >= 1:
                plans.append(MethodPlan(
                    method="isolation_forest",
                    why_chosen="Unsupervised: anomaly detection on numeric features",
                    metrics=["anomaly_score"],
                    cv_strategy="none",
                    params={"contamination": "auto", "random_state": RANDOM_SEED}
                ))

    # Time-series specific methods
    if has_time and target and task_type == "regression":
        plans.append(MethodPlan(
            method="naive_forecast",
            why_chosen="Time baseline: last observed value",
            metrics=["rmse", "mae"],
            cv_strategy="TimeSeriesSplit",
            params={}
        ))
        plans.append(MethodPlan(
            method="seasonal_naive",
            why_chosen="Seasonal baseline: same season last year",
            metrics=["rmse", "mae"],
            cv_strategy="TimeSeriesSplit",
            params={"season_length": 12}
        ))
        try:
            # Test if statsmodels ETS works
            from statsmodels.tsa.holtwinters import ExponentialSmoothing
            plans.append(MethodPlan(
                method="ets",
                why_chosen="Exponential smoothing with trend/seasonality (statsmodels)",
                metrics=["rmse", "mae"],
                cv_strategy="TimeSeriesSplit",
                params={"trend": "add", "seasonal": "add", "seasonal_periods": 12}
            ))
        except Exception:
            pass

    return plans


# ─── 3. RUN TOURNAMENT ───
def _get_cv_splitter(cv_strategy: str, n_splits: int, y: np.ndarray = None, time_idx: np.ndarray = None):
    """Return appropriate CV splitter."""
    if cv_strategy == "TimeSeriesSplit":
        return TimeSeriesSplit(n_splits=n_splits)
    elif cv_strategy == "StratifiedKFold":
        return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_SEED)
    elif cv_strategy == "KFold":
        return KFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_SEED)
    return None


def _build_model(method: str, params: Dict, task_type: str):
    """Instantiate model from method name and params."""
    params = params or {}

    if method == "baseline_mean":
        return "baseline_mean", None
    elif method == "baseline_majority":
        return "baseline_majority", None
    elif method == "ridge":
        return "ridge", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", Ridge(**params))
        ])
    elif method == "logistic_regression":
        return "logistic_regression", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(**params))
        ])
    elif method == "hist_gradient_boosting":
        if task_type == "regression":
            model = HistGradientBoostingRegressor(**params)
        else:
            model = HistGradientBoostingClassifier(**params)
        return "hist_gradient_boosting", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", model)
        ])
    elif method == "kmeans_silhouette":
        return "kmeans_silhouette", params  # params holds k_range
    elif method == "isolation_forest":
        return "isolation_forest", IsolationForest(**params)
    elif method == "naive_forecast":
        return "naive_forecast", None
    elif method == "seasonal_naive":
        return "seasonal_naive", params
    elif method == "ets":
        return "ets", params

    return method, None


def _score_baseline_mean(y_true, y_pred):
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred))
    }


def _score_baseline_majority(y_true, y_pred):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    }


def run_tournament(df: pd.DataFrame, plans: List[MethodPlan], target: Optional[str], profile: Dict) -> Dict[str, Any]:
    """Run cross-validated tournament with baselines and trap-aware splits."""
    if not target or not plans:
        return {"scores": [], "decision_log": {"winner": None, "reason": "No target or no plans"}}

    # Prepare features and target
    exclude = profile["id_like_cols"] + profile["constant_cols"] + [target]
    feature_cols = [c for c in df.columns if c not in exclude and (_is_numeric(df[c]) or _is_categorical(df[c]))]

    if not feature_cols:
        return {"scores": [], "decision_log": {"winner": None, "reason": "No usable features"}}

    X = df[feature_cols].copy()
    y = df[target].copy()

    # Handle missing target
    mask = y.notna()
    X, y = X[mask], y[mask]
    if len(y) < 10:
        return {"scores": [], "decision_log": {"winner": None, "reason": "Too few target rows"}}

    # Encode categorical features
    for c in X.columns:
        if _is_categorical(X[c]):
            X[c] = X[c].astype(str).fillna("missing")

    # Determine task type from first plan's why_chosen
    first_plan = plans[0] if plans else None
    is_classification = first_plan and ("classification" in first_plan.why_chosen.lower() or "f1" in str(first_plan.metrics).lower())

    # Time index for TimeSeriesSplit
    time_idx = None
    if profile.get("time_cols"):
        time_idx = np.arange(len(df))  # Use row order as time proxy

    scores = []
    start_time = time.time()

    for plan in plans:
        method_name = plan.method
        cv_strat = plan.cv_strategy
        plan_start = time.time()

        try:
            cv = _get_cv_splitter(cv_strat, CV_FOLDS, y.values, time_idx)
            if cv is None:
                scores.append({"method": method_name, "error": "No CV splitter", "cv_strategy": cv_strat})
                continue

            fold_scores = []
            for fold_idx, (train_idx, val_idx) in enumerate(cv.split(X, y)):
                if time.time() - plan_start > MAX_CANDIDATE_SECONDS:
                    raise TimeoutError(f"Exceeded {MAX_CANDIDATE_SECONDS}s per candidate")

                X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
                y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

                if method_name == "baseline_mean":
                    pred = np.full(len(y_val), y_train.mean())
                    fold_scores.append(_score_baseline_mean(y_val, pred))
                elif method_name == "baseline_majority":
                    majority = y_train.mode().iloc[0]
                    pred = np.full(len(y_val), majority)
                    fold_scores.append(_score_baseline_majority(y_val, pred))
                elif method_name == "naive_forecast":
                    pred = np.full(len(y_val), y_train.iloc[-1])
                    fold_scores.append(_score_baseline_mean(y_val, pred))
                elif method_name == "seasonal_naive":
                    season = plan.params.get("season_length", 12)
                    if len(y_train) >= season:
                        pred = np.array([y_train.iloc[-(season - i % season)] for i in range(len(y_val))])
                    else:
                        pred = np.full(len(y_val), y_train.mean())
                    fold_scores.append(_score_baseline_mean(y_val, pred))
                elif method_name == "ets":
                    try:
                        model = ExponentialSmoothing(y_train, **plan.params).fit()
                        pred = model.forecast(len(y_val))
                        fold_scores.append(_score_baseline_mean(y_val, pred))
                    except Exception:
                        fold_scores.append(_score_baseline_mean(y_val, np.full(len(y_val), y_train.mean())))
                else:
                    # Sklearn pipeline models
                    model_name, pipeline = _build_model(method_name, plan.params, "regression" if not is_classification else "classification")
                    if pipeline is None:
                        continue
                    pipeline.fit(X_train, y_train)
                    pred = pipeline.predict(X_val)
                    if is_classification:
                        fold_scores.append(_score_baseline_majority(y_val, pred))
                    else:
                        fold_scores.append(_score_baseline_mean(y_val, pred))

            # Aggregate fold scores
            if fold_scores:
                keys = fold_scores[0].keys()
                agg = {}
                for k in keys:
                    vals = np.array([s[k] for s in fold_scores])
                    agg[f"{k}_mean"] = float(vals.mean())
                    agg[f"{k}_std"] = float(vals.std())
                    ci_low, ci_high = _bootstrap_ci(vals)
                    agg[f"{k}_ci95"] = [ci_low, ci_high]
                agg["method"] = method_name
                agg["cv_strategy"] = cv_strat
                agg["n_folds"] = len(fold_scores)
                scores.append(agg)

        except Exception as e:
            scores.append({"method": method_name, "error": str(e), "cv_strategy": cv_strat})

    # Decision log
    primary_metric = plans[0].metrics[0]
    primary_key = f"{primary_metric}_mean"

    valid_scores = [s for s in scores if primary_key in s]
    if valid_scores:
        if "r2" in primary_metric or "accuracy" in primary_metric or "f1" in primary_metric:
            # Higher is better
            valid_scores.sort(key=lambda x: x[primary_key], reverse=True)
        else:
            # Lower is better (RMSE, MAE)
            valid_scores.sort(key=lambda x: x[primary_key])

        winner = valid_scores[0]
        runner_up = valid_scores[1] if len(valid_scores) > 1 else None

        margin = abs(winner[primary_key] - runner_up[primary_key]) if runner_up else 0
        winner_std = winner.get(f"{primary_metric}_std", 0)

        decision = {
            "winner": winner["method"],
            "runner_up": runner_up["method"] if runner_up else None,
            "primary_metric": primary_metric,
            "winner_score": winner[primary_key],
            "runner_up_score": runner_up[primary_key] if runner_up else None,
            "margin": margin,
            "margin_exceeds_cv_noise": margin > 2 * winner_std if winner_std > 0 else False,
            "reason": f"{winner['method']} wins on {primary_metric}={winner[primary_key]:.4f}"
                      f"{' (margin > 2x CV std)' if margin > 2 * winner_std else ' (margin within CV noise)'}"
        }
    else:
        decision = {"winner": None, "reason": "No valid scores"}

    return {"scores": scores, "decision_log": decision}


# ─── 4. TRAP CHECKS ───
def trap_checks(df: pd.DataFrame, target: Optional[str], profile: Dict) -> List[Dict[str, Any]]:
    """Run data quality and leakage trap checks."""
    findings = []

    if not target or target not in df.columns:
        return findings

    exclude = profile["id_like_cols"] + profile["constant_cols"] + [target]
    feature_cols = [c for c in df.columns if c not in exclude and (_is_numeric(df[c]) or _is_categorical(df[c]))]

    if not feature_cols:
        return findings

    X = df[feature_cols].copy()
    y = df[target].copy()
    mask = y.notna()
    X, y = X[mask], y[mask]

    # Encode categorical features for numeric checks
    X_num = X.copy()
    for c in X_num.columns:
        if _is_categorical(X_num[c]):
            le = LabelEncoder()
            X_num[c] = le.fit_transform(X_num[c].astype(str).fillna("missing"))

    # 1. Leakage: features with |corr| > 0.95 to target
    if _is_numeric(y):
        for c in X_num.columns:
            if X_num[c].nunique() <= 1:
                continue
            try:
                corr = abs(X_num[c].corr(y))
                if corr > 0.95:
                    findings.append(Finding(
                        kind="leakage",
                        severity="critical",
                        message=f"Feature '{c}' has |corr|={corr:.3f} with target — likely leakage",
                        evidence={"feature": c, "correlation": float(corr), "threshold": 0.95},
                        action="Remove or investigate: feature may be a proxy/target transform"
                    ).to_dict())
            except Exception:
                pass

    # 2. Multicollinearity: VIF > 10
    if len(X_num.columns) >= 2:
        X_vif = X_num.dropna(axis=1, how="all")
        if len(X_vif.columns) >= 2:
            X_vif = X_vif.fillna(X_vif.median())
            # Drop exact duplicate columns to avoid infinite VIF
            dup_mask = X_vif.T.duplicated(keep='first')
            if dup_mask.any():
                X_vif = X_vif.loc[:, ~dup_mask]
            if len(X_vif.columns) >= 2:
                for c in X_vif.columns:
                    if X_vif[c].nunique() <= 1:
                        continue
                    try:
                        vif = variance_inflation_factor(X_vif.values, X_vif.columns.get_loc(c))
                        if vif > 10:
                            findings.append(Finding(
                                kind="multicollinearity",
                                severity="warn",
                                message=f"Feature '{c}' has VIF={vif:.1f} > 10 — multicollinearity",
                                evidence={"feature": c, "vif": float(vif), "threshold": 10},
                                action="Consider dropping one of the correlated features or use regularization"
                            ).to_dict())
                    except Exception:
                        pass

    # 3. Outlier influence: share beyond 3 IQR
    if _is_numeric(y):
        q1, q3 = y.quantile([0.25, 0.75])
        iqr = q3 - q1
        if iqr > 0:
            lower, upper = q1 - 3 * iqr, q3 + 3 * iqr
            outliers = ((y < lower) | (y > upper)).sum()
            share = outliers / len(y)
            if share > 0.01:
                findings.append(Finding(
                    kind="outlier_influence",
                    severity="warn" if share < 0.05 else "critical",
                    message=f"Target has {share:.1%} extreme outliers (3 IQR) — may distort models",
                    evidence={"outlier_share": float(share), "count": int(outliers), "bounds": [float(lower), float(upper)]},
                    action="Use robust metrics, cap outliers, or try quantile regression"
                ).to_dict())

    # 4. Normality of target (for parametric test choice)
    if _is_numeric(y) and len(y) >= 20:
        y_clean = y.dropna()
        if len(y_clean) >= 20:
            try:
                # Shapiro-Wilk (small samples) or D'Agostino
                if len(y_clean) <= 5000:
                    stat, p = shapiro(y_clean.sample(min(5000, len(y_clean)), random_state=RANDOM_SEED))
                    test = "shapiro"
                else:
                    stat, p = normaltest(y_clean)
                    test = "dagostino"
                is_normal = p > 0.05
                findings.append(Finding(
                    kind="normality",
                    severity="info",
                    message=f"Target normality ({test}): p={p:.4f} — {'normal' if is_normal else 'non-normal'}",
                    evidence={"test": test, "p_value": float(p), "is_normal": is_normal, "n": int(len(y_clean))},
                    action="Non-normal: prefer non-parametric tests (Mann-Whitney, Spearman) and robust regression"
                ).to_dict())
            except Exception:
                pass

    # 5. Temporal leakage: random split on time-ordered data
    if profile.get("time_cols") and len(profile["time_cols"]) > 0:
        findings.append(Finding(
            kind="temporal_leakage",
            severity="warn",
            message="Time column(s) present — random CV would leak future into past",
            evidence={"time_columns": profile["time_cols"]},
            action="Ensure TimeSeriesSplit is used (tournament does this automatically)"
        ).to_dict())

    # 6. Simpson's paradox: headline correlation flips in subgroups
    if _is_numeric(y):
        cat_cols = [c for c in X.columns if _is_categorical(X[c]) and X[c].nunique() <= 10 and X[c].nunique() > 1]
        for c in cat_cols[:3]:  # Limit to top 3 categorical
            groups = X[c].dropna().unique()
            if len(groups) >= 2:
                group_corrs = []
                for g in groups:
                    mask_g = (X[c] == g)
                    if mask_g.sum() >= 20:
                        try:
                            corr = X_num.loc[mask_g, X_num.columns[0]].corr(y[mask_g]) if len(X_num.columns) > 0 else 0
                            if not np.isnan(corr):
                                group_corrs.append((g, corr))
                        except Exception:
                            pass
                if len(group_corrs) >= 2:
                    signs = [np.sign(c) for _, c in group_corrs]
                    if len(set(signs)) > 1:  # Signs differ
                        overall_corr = X_num[X_num.columns[0]].corr(y) if len(X_num.columns) > 0 else 0
                        findings.append(Finding(
                            kind="simpson",
                            severity="warn",
                            message=f"Simpson's paradox suspected: overall corr={overall_corr:.3f} but subgroups disagree",
                            evidence={"by_group": {str(g): float(c) for g, c in group_corrs}, "overall": float(overall_corr)},
                            action="Analyze within groups separately; don't trust aggregate correlation"
                        ).to_dict())

    return findings


# ─── 5. EFFECT SIZES ───
def _cohens_d(x1: np.ndarray, x2: np.ndarray) -> float:
    n1, n2 = len(x1), len(x2)
    var1, var2 = np.var(x1, ddof=1), np.var(x2, ddof=1)
    pooled = np.sqrt(((n1-1)*var1 + (n2-1)*var2) / (n1+n2-2))
    return (np.mean(x1) - np.mean(x2)) / pooled if pooled > 0 else 0


def _cliffs_delta(x1: np.ndarray, x2: np.ndarray) -> float:
    # Simplified: proportion of pairs where x1 > x2 minus proportion where x1 < x2
    n1, n2 = len(x1), len(x2)
    if n1 * n2 == 0:
        return 0
    greater = sum(1 for a in x1 for b in x2 if a > b)
    less = sum(1 for a in x1 for b in x2 if a < b)
    return (greater - less) / (n1 * n2)


def _cramers_v(table: pd.DataFrame) -> float:
    chi2 = stats.chi2_contingency(table)[0]
    n = table.values.sum()
    min_dim = min(table.shape) - 1
    return np.sqrt(chi2 / (n * min_dim)) if n > 0 and min_dim > 0 else 0


def effect_sizes(df: pd.DataFrame, target: Optional[str], profile: Dict) -> List[Dict[str, Any]]:
    """Compute effect sizes with CIs and practical significance."""
    effects = []

    if not target or target not in df.columns:
        return effects

    exclude = profile["id_like_cols"] + profile["constant_cols"] + [target]
    feature_cols = [c for c in df.columns if c not in exclude and (_is_numeric(df[c]) or _is_categorical(df[c]))]

    if not feature_cols:
        return effects

    y = df[target].dropna()
    mask = df[target].notna()

    # Determine if target is numeric or categorical
    y_is_numeric = _is_numeric(y)

    tests = []
    for c in feature_cols[:15]:  # Cap number of tests
        x = df.loc[mask, c].dropna()
        common_idx = x.index.intersection(y.index)
        if len(common_idx) < 20:
            continue
        x, y_aligned = x.loc[common_idx], y.loc[common_idx]

        if y_is_numeric and _is_numeric(x):
            # Numeric vs Numeric: Pearson + Spearman
            try:
                pearson_r, pearson_p = stats.pearsonr(x, y_aligned)
                spearman_r, spearman_p = stats.spearmanr(x, y_aligned)

                # CI for Pearson via Fisher transform
                z = np.arctanh(pearson_r)
                se = 1 / np.sqrt(len(x) - 3)
                z_low, z_high = z - 1.96 * se, z + 1.96 * se
                ci = [float(np.tanh(z_low)), float(np.tanh(z_high))]

                meaningful = abs(pearson_r) > 0.3  # Medium effect threshold

                tests.append({
                    "test": "numeric_numeric",
                    "feature": c,
                    "target": target,
                    "pearson_r": float(pearson_r),
                    "pearson_p": float(pearson_p),
                    "pearson_ci95": ci,
                    "spearman_r": float(spearman_r),
                    "spearman_p": float(spearman_p),
                    "practically_meaningful": meaningful,
                    "threshold": "pearson |r| > 0.3"
                })
            except Exception:
                pass

        elif y_is_numeric and _is_categorical(x):
            # Group vs Numeric: Cohen's d or Cliff's delta + MWU/t-test
            groups = x.unique()
            if len(groups) == 2:
                g1, g2 = groups[0], groups[1]
                x1 = y_aligned[x == g1].values
                x2 = y_aligned[x == g2].values
                if len(x1) >= 5 and len(x2) >= 5:
                    # Normality check for test choice
                    try:
                        _, p_norm1 = shapiro(x1) if len(x1) <= 5000 else normaltest(x1)
                        _, p_norm2 = shapiro(x2) if len(x2) <= 5000 else normaltest(x2)
                        use_parametric = p_norm1 > 0.05 and p_norm2 > 0.05
                    except Exception:
                        use_parametric = False

                    if use_parametric:
                        stat, p = stats.ttest_ind(x1, x2, equal_var=False)
                        test_used = "t-test"
                    else:
                        stat, p = stats.mannwhitneyu(x1, x2, alternative="two-sided")
                        test_used = "mann-whitney"

                    d = _cohens_d(x1, x2)
                    delta = _cliffs_delta(x1, x2)

                    meaningful = abs(d) > 0.5 or abs(delta) > 0.3

                    tests.append({
                        "test": "group_numeric",
                        "feature": c,
                        "target": target,
                        "groups": [str(g1), str(g2)],
                        "test_used": test_used,
                        "statistic": float(stat),
                        "p_value": float(p),
                        "cohens_d": float(d),
                        "cliffs_delta": float(delta),
                        "practically_meaningful": meaningful,
                        "threshold": "Cohen's d > 0.5 or Cliff's delta > 0.3"
                    })

        elif not y_is_numeric and _is_categorical(x):
            # Categorical vs Categorical: Cramér's V + Chi-square
            ct = pd.crosstab(x, y_aligned)
            if ct.shape[0] >= 2 and ct.shape[1] >= 2:
                try:
                    chi2, p, dof, _ = stats.chi2_contingency(ct)
                    v = _cramers_v(ct)
                    meaningful = v > 0.3
                    tests.append({
                        "test": "categorical_categorical",
                        "feature": c,
                        "target": target,
                        "cramers_v": float(v),
                        "chi2": float(chi2),
                        "p_value": float(p),
                        "dof": int(dof),
                        "practically_meaningful": meaningful,
                        "threshold": "Cramér's V > 0.3"
                    })
                except Exception:
                    pass

    # Multiple testing correction (Benjamini-Hochberg)
    if len(tests) > 10:
        p_vals = [t.get("p_value", t.get("pearson_p", 1.0)) for t in tests]
        from scipy.stats import rankdata
        ranked = rankdata(p_vals)
        m = len(p_vals)
        bh_threshold = [0.05 * (r / m) for r in ranked]
        for i, t in enumerate(tests):
            t["bh_corrected"] = True
            t["bh_threshold"] = bh_threshold[i]
            t["significant_after_bh"] = p_vals[i] < bh_threshold[i]
    else:
        for t in tests:
            t["bh_corrected"] = False

    return tests


# ─── 6. BUILD FINDINGS ───
def build_findings(profile: Dict, tournament: Dict, traps: List, effects: List, dataset_name: str = "") -> Dict[str, Any]:
    """Assemble final structured JSON."""
    # Determine confidence
    decision = tournament.get("decision_log", {})
    winner = decision.get("winner")
    margin_exceeds = decision.get("margin_exceeds_cv_noise", False)
    n_traps_critical = sum(1 for t in traps if t.get("severity") == "critical")
    n_traps_warn = sum(1 for t in traps if t.get("severity") == "warn")

    if n_traps_critical > 0:
        confidence = "low"
        reason = f"{n_traps_critical} critical trap(s) found"
    elif n_traps_warn > 2:
        confidence = "low"
        reason = f"{n_traps_warn} warning traps found"
    elif winner and margin_exceeds:
        confidence = "high"
        reason = "Winner beats runner-up by margin exceeding CV noise"
    elif winner:
        confidence = "medium"
        reason = "Winner found but margin within CV noise"
    else:
        confidence = "low"
        reason = "No clear winner"

    limits = [
        "Correlation is not causation",
        "Observational data: unmeasured confounding possible",
        "CV estimates optimistic if temporal leakage exists",
        "Effect sizes from sample; population values may differ",
        "Model selection via CV may overfit to validation folds"
    ]

    if profile.get("was_sampled"):
        limits.insert(0, f"Profiled on {profile['profiled_rows']:,} sampled rows of {profile['rows']:,}")

    return {
        "dataset": dataset_name,
        "profile_summary": {
            "rows": profile["rows"],
            "profiled_rows": profile["profiled_rows"],
            "cols": profile["cols"],
            "target": profile["candidate_targets"][0]["column"] if profile["candidate_targets"] else None,
            "task_type": profile["candidate_targets"][0]["task_type"] if profile["candidate_targets"] else None,
            "time_cols": profile.get("time_cols", []),
            "missingness": {k: v for k, v in profile["missing_pct"].items() if v > 0.1},
            "id_like_excluded": profile["id_like_cols"],
            "constant_excluded": profile["constant_cols"],
        },
        "chosen_methods": [{"method": p.method, "why_chosen": p.why_chosen} for p in tournament.get("plans", [])],
        "tournament": {
            "scores": tournament.get("scores", []),
            "decision_log": decision,
        },
        "traps": traps,
        "effects": effects,
        "limits": limits,
        "confidence": confidence,
        "confidence_reason": reason,
    }


# ─── 7. NARRATE ───
def _extract_numbers(text: str) -> List[float]:
    """Extract all numbers from text."""
    import re
    return [float(m) for m in re.findall(r'-?\d+\.?\d*', text)]


def _verify_narration(narration: str, findings: Dict) -> bool:
    """Check every number in narration exists in findings JSON."""
    nums = _extract_numbers(narration)
    findings_str = json.dumps(findings, default=str)
    for n in nums:
        # Build candidate formats: integer form, plain, 2dp, 3dp, 4dp
        candidates = set()
        if n == int(n):
            candidates.add(str(int(n)))
        candidates.update({str(n), f"{n:.1f}", f"{n:.2f}", f"{n:.3f}", f"{n:.4f}", f"{n:,.2f}", f"{n:,}"})
        # A number is verified if any candidate format appears in findings
        if not any(c in findings_str for c in candidates):
            return False
    return True


def _templated_summary(findings: Dict) -> str:
    """Fallback templated summary from findings JSON."""
    prof = findings["profile_summary"]
    decision = findings["tournament"]["decision_log"]
    traps = findings["traps"]

    lines = [
        f"Dataset: {findings['dataset']} ({prof['rows']:,} rows, {prof['cols']} columns)",
        f"Task: {prof['task_type']} on target '{prof['target']}'",
        f"Time columns: {', '.join(prof['time_cols']) if prof['time_cols'] else 'none'}",
    ]

    if decision.get("winner"):
        lines.append(f"Winner: {decision['winner']} ({decision['primary_metric']}={decision['winner_score']:.4f})")
        lines.append(f"Reason: {decision['reason']}")

    if traps:
        critical = [t for t in traps if t.get("severity") == "critical"]
        warn = [t for t in traps if t.get("severity") == "warn"]
        if critical:
            lines.append(f"⚠️ {len(critical)} critical trap(s): " + "; ".join(t["message"] for t in critical[:3]))
        if warn:
            lines.append(f"⚠️ {len(warn)} warning(s): " + "; ".join(t["message"] for t in warn[:3]))

    lines.append("Limits: " + "; ".join(findings["limits"][:3]))
    lines.append(f"Confidence: {findings['confidence']} ({findings['confidence_reason']})")

    return "\n".join(lines)


def narrate(findings: Dict, model: str = "qwen2.5:3b", ollama_available: bool = False) -> str:
    """Generate narration via local LLM with verification, fallback to template."""
    if not ollama_available:
        return _templated_summary(findings)

    # Try Ollama
    try:
        import ollama
        system = """You are explaining analysis results to a non-expert. You may ONLY use numbers and claims present in the JSON provided. Do not calculate, estimate, or add outside knowledge. If something is not in the JSON, say it was not tested. Structure: 1) What the data is, 2) What was found, 3) Which method won and why, 4) Warnings and traps, 5) What cannot be concluded. Max 250 words. Never claim causation."""
        user = f"Analysis JSON:\n{json.dumps(findings, default=str)[:8000]}"
        response = ollama.chat(model=model, messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user}
        ])
        narration = response["message"]["content"]

        if _verify_narration(narration, findings):
            return narration
        else:
            return _templated_summary(findings) + "\n\n[LLM narration rejected: contained unverified numbers]"
    except Exception as e:
        return _templated_summary(findings) + f"\n\n[LLM unavailable: {e}]"


# ─── MAIN ENTRY POINT ───
def run_analyst_brain(
    df: pd.DataFrame,
    goal: Optional[str] = None,
    target: Optional[str] = None,
    no_llm: bool = False,
    max_seconds: int = MAX_CANDIDATE_SECONDS,
    log: Optional[List] = None,
    dataset_name: str = ""
) -> Dict[str, Any]:
    """Main entry: profile → choose → tournament → traps → effects → findings → (narrate)."""
    global MAX_CANDIDATE_SECONDS
    MAX_CANDIDATE_SECONDS = max_seconds

    if log is None:
        log = []

    try:
        log.append("🧠 ANALYZE: Profiling dataset...")
        profile = profile_dataset(df, goal)

        log.append("🧠 ANALYZE: Choosing methods...")
        plans = choose_methods(profile, goal, target)
        # Store plans for findings
        for p in plans:
            p.method = p.method

        log.append("🧠 ANALYZE: Running tournament...")
        tournament = run_tournament(df, plans, target or (profile["candidate_targets"][0]["column"] if profile["candidate_targets"] else None), profile)
        tournament["plans"] = plans

        log.append("🧠 ANALYZE: Checking traps...")
        traps = trap_checks(df, target or (profile["candidate_targets"][0]["column"] if profile["candidate_targets"] else None), profile)

        log.append("🧠 ANALYZE: Computing effect sizes...")
        effects = effect_sizes(df, target or (profile["candidate_targets"][0]["column"] if profile["candidate_targets"] else None), profile)

        log.append("🧠 ANALYZE: Building findings...")
        findings = build_findings(profile, tournament, traps, effects, dataset_name=dataset_name)

        log.append("🧠 ANALYZE: Narrating...")
        findings["narration"] = narrate(findings, ollama_available=not no_llm)

        log.append("🧠 ANALYZE: Complete")
        return findings

    except Exception as e:
        log.append(f"🧠 ANALYZE ERROR: {e}")
        return {
            "dataset": "",
            "error": str(e),
            "traceback": traceback.format_exc(),
            "confidence": "low",
            "confidence_reason": "Analysis failed",
        }


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        df = pd.read_csv(sys.argv[1], nrows=10000)
        result = run_analyst_brain(df)
        print(json.dumps(result, indent=2, default=str))