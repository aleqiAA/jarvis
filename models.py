import re
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from state import S, OUT_DIR
from security import norm, is_num, _is_text, is_id_col, find_col, need_df, snap, _derived, _base
from charts import want_html, html_predict, html_cluster, html_anomaly, html_forecast, save_fig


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
    pred = np.asarray(pred, dtype=float)
    return np.clip(pred, 0, None) if float(np.nanmin(np.asarray(y, dtype=float))) >= 0 else pred


def _model_features(d):
    return [c for c in d.columns if is_num(d[c]) and not is_id_col(c) and d[c].nunique() > 1
            and not _derived(d, c)]


def build_features(d, target=None):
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
            if s.dropna().astype(str).str.contains(",").mean() >= 0.3:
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
    if tnum is not None:
        for name in list(X.columns):
            r = X[name].corr(tnum) if X[name].nunique() > 1 else np.nan
            if pd.notna(r) and abs(r) >= 0.98:
                skipped.append(f"{name} (almost identical to the target, r={r:.2f})")
                X = X.drop(columns=name)
                source.pop(name, None)
    return X, source, notes, skipped


def _make_models(kind, n=0):
    big = n > 4000
    trees = 300 if n <= 2000 else (100 if big else 150)
    leaf = 3 if big else 2
    from sklearn.pipeline import Pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    imp = lambda: SimpleImputer(strategy="median")  # noqa: E731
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
                ("m", MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=1000, alpha=1e-3, random_state=0))])
    return models


def _importance(model, X, y, scoring, source=None):
    names = list(X.columns)
    try:
        import shap
        est = model.named_steps["m"]
        if hasattr(est, "feature_importances_"):
            Xs = X.sample(min(len(X), 400), random_state=0)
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
    for c in names:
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
    if not need_df() or not _need_sklearn():
        return
    t = find_col(arg.strip()) if arg.strip() else None
    if t is None:
        print(f"❌ Usage: predict <column>. Columns: {', '.join(map(str, S.df.columns))}")
        return
    d = S.df[S.df[t].notna()]
    sampled = False
    if len(d) > 8000:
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
    print(f"🔮 Predicting '{t}': {kind}, {n} rows, {X.shape[1]} input columns, {folds}-fold cross-validation")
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
                      f"{top_flex} scores {results[top_flex][0]:.2f}.")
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
        print(f"   No importance list: the model found no real signal. These columns do not predict {t}.")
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
    for j in range(Xt.shape[1]):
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
    order = np.argsort(-np.bincount(km.labels_))
    remap = {int(old): new for new, old in enumerate(order)}
    labels = np.array([remap[int(x)] for x in km.labels_])
    mean_all, std_all = Xi.mean(axis=0), Xi.std(axis=0) + 1e-9
    cats = [c for c in d.columns if _is_text(d[c]) and 2 <= d[c].nunique() <= 30 and not is_id_col(c)
            and c != "cluster"][:2]
    print(f"🔬 {k} groups found using: {', '.join(feats)}")
    verdict = ("no real structure — the groups are arbitrary slices of one cloud" if sil < 0.25
               else "weak-to-moderate structure — groups overlap" if sil < 0.5 else "clear, well-separated groups")
    print(f"   separation quality {sil:.2f}: {verdict}")
    for g in range(k):
        m = labels == g
        z = (Xi[m].mean(axis=0) - mean_all) / std_all
        top = sorted(zip(feats, z), key=lambda p: -abs(p[1]))[:3]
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
    print(f"🔍 {len(order)} most unusual rows (of {len(d)}), judged on: {', '.join(feats)}")
    why_all = []
    for rank, i in enumerate(order, 1):
        z = (Xi[i] - med) / scale
        reasons = []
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
    ser = res.sum(min_count=1) if agg == "sum" else res.mean()
    gaps = int(ser.isna().sum())
    n = len(ser)
    if n < 8:
        print(f"❌ Only {n} {label}s of history; need at least 8 to forecast honestly.")
        return
    if gaps / n > 0.4:
        print(f"❌ {gaps} of {n} {label}s have no data at all, so a forecast would mostly be invented.")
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
    from security import set_last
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
