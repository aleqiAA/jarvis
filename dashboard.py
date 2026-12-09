"""Jarvis Pipeline Dashboard — generic viewer for pipeline artifacts.

Reads output/*/insights.json + SQLite from the Jarvis headless pipeline.
"""
import json
import sqlite3
from pathlib import Path
from typing import Optional

import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Jarvis Pipeline Dashboard",
    page_icon=":material/psychology:",
    layout="wide",
)

# ─── Constants ───
OUTPUT_ROOT = Path(r"C:\Jarvis\output")


# ─── Data loading ───
@st.cache_data(ttl="1h", max_entries=50)
def list_datasets() -> list[dict]:
    """Find all processed datasets in output/."""
    datasets = []
    if not OUTPUT_ROOT.exists():
        return datasets
    for dataset_dir in OUTPUT_ROOT.iterdir():
        if not dataset_dir.is_dir():
            continue
        insights_path = dataset_dir / "insights.json"
        db_path = dataset_dir / f"{dataset_dir.name}.db"
        if insights_path.exists():
            with open(insights_path, encoding="utf-8") as f:
                data = json.load(f)
            data["_dir"] = str(dataset_dir)
            data["_db_exists"] = db_path.exists()
            data["_db_path"] = str(db_path) if db_path.exists() else None
            datasets.append(data)
    return datasets


@st.cache_data(ttl="1h", max_entries=20)
def load_insights(dataset_name: str) -> dict:
    """Load insights.json for a specific dataset."""
    path = OUTPUT_ROOT / dataset_name / "insights.json"
    with open(path, encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(ttl="1h", max_entries=20)
def query_sqlite(db_path: str, sql: str, limit: int = 1000) -> pd.DataFrame:
    """Execute a SQL query on the dataset's SQLite DB."""
    try:
        conn = sqlite3.connect(db_path)
        df = pd.read_sql_query(sql, conn)
        conn.close()
        if len(df) > limit:
            return df.head(limit)
        return df
    except Exception as e:
        st.error(f"SQL error: {e}")
        return pd.DataFrame()


def get_chart_paths(insights: dict) -> list[str]:
    """Get valid chart image paths — charts are saved to OUTPUT_ROOT, not dataset dir."""
    charts = insights.get("charts", [])
    dataset_name = insights.get("dataset", "")
    if not charts:
        # Fallback: look for {dataset}_chart_*.png in OUTPUT_ROOT
        pattern = f"{dataset_name}_chart_*.png"
        charts = [str(p) for p in OUTPUT_ROOT.glob(pattern)]
    return [c for c in charts if Path(c).exists()]


# ─── UI Components ───

def render_kpi_row(insights: dict):
    """Render KPI cards from insights."""
    time_report = insights.get("time_report", {})
    raw_range = time_report.get("raw_year_range", [0, 0])
    chosen = time_report.get("chosen_window", [0, 0])

    with st.container(horizontal=True, horizontal_alignment="center", vertical_alignment="center"):
        st.metric(
            "Rows",
            f"{insights.get('rows', 0):,}",
            border=True,
        )
        st.metric(
            "Columns",
            len(insights.get("columns", [])),
            border=True,
        )
        st.metric(
            "Time window",
            f"{chosen[0]}–{chosen[1]}" if chosen[0] <= chosen[1] else "none",
            delta=f"raw: {raw_range[0]}–{raw_range[1]}",
            border=True,
        )
        st.metric(
            "Charts",
            len(get_chart_paths(insights)),
            border=True,
        )


def render_quality_section(insights: dict):
    """Render data quality flags."""
    quality = insights.get("quality", [])
    if not quality:
        st.info("No quality issues flagged.")
        return

    with st.container(border=True):
        st.subheader(":material/report_problem: Data Quality Flags")
        for q in quality:
            st.warning(q)


def render_insights_section(insights: dict):
    """Render statistical insights."""
    ins = insights.get("insights", [])
    if not ins:
        return

    with st.container(border=True):
        st.subheader(":material/insights: Statistical Insights")
        for i, item in enumerate(ins):
            st.markdown(f"{i+1}. {item}")


def render_chart_gallery(insights: dict):
    """Display the pipeline-generated chart PNGs."""
    charts = get_chart_paths(insights)
    if not charts:
        st.info("No charts generated for this dataset.")
        return

    with st.container(border=True):
        st.subheader(":material/bar_chart: Generated Charts")
        cols = st.columns(2)
        for i, chart_path in enumerate(charts):
            with cols[i % 2]:
                st.image(chart_path, caption=f"Chart {i+1}", width="stretch")


def render_senior_insights_section(insights: dict):
    """Render senior data engineer insights with severity badges and actions."""
    senior = insights.get("senior_insights")
    if not senior:
        st.info("No senior insights available. Re-run pipeline with scikit-learn installed.")
        return

    # Summary metrics
    total = senior.get("total_insights", 0)
    by_sev = senior.get("by_severity", {})
    by_cat = senior.get("by_category", {})

    col1, col2, col3, col4, col5, col6 = st.columns(6)
    col1.metric("Total", total)
    col2.metric("Critical", by_sev.get("critical", 0))
    col3.metric("High", by_sev.get("high", 0))
    col4.metric("Medium", by_sev.get("medium", 0))
    col5.metric("Low", by_sev.get("low", 0))
    col6.metric("Info", by_sev.get("info", 0))

    st.divider()

    # Category tabs
    cats = ["recommendation", "quality", "distribution", "relationship", "segment", "anomaly"]
    cat_labels = {
        "recommendation": ":material/lightbulb: Actions",
        "quality": ":material/report_problem: Quality",
        "distribution": ":material/bar_chart: Distributions",
        "relationship": ":material/link: Relationships",
        "segment": ":material/groups: Segments",
        "anomaly": ":material/warning: Anomalies",
    }

    cat_tabs = st.tabs([cat_labels[c] for c in cats if by_cat.get(c, 0) > 0])
    cat_idx = 0
    for cat in cats:
        if by_cat.get(cat, 0) == 0:
            continue
        cat_insights = [i for i in senior["insights"] if i["category"] == cat]
        with cat_tabs[cat_idx]:
            for ins in cat_insights:
                sev = ins["severity"]
                sev_colors = {
                    "critical": "🔴",
                    "high": "🟠",
                    "medium": "🟡",
                    "low": "🟢",
                    "info": "🔵",
                }
                badge = f"{sev_colors.get(sev, '⚪')} **{sev.upper()}**"

                with st.container(border=True):
                    st.markdown(f"**{ins['title']}**  \n*{badge}*  \n{ins['description']}")
                    st.caption(f"**Action:** {ins['action']}")

                    # Show evidence as expandable JSON
                    with st.expander("Evidence"):
                        st.json(ins["evidence"])
        cat_idx += 1


def render_sql_editor(insights: dict):
    """SQL query editor against the dataset's SQLite DB."""
    db_path = insights.get("_db_path")
    if not db_path or not Path(db_path).exists():
        st.info("No SQLite database available for this dataset.")
        return

    # Show schema

    with st.container(border=True):
        st.subheader(":material/database: Query the Data")

        # Show schema
        try:
            conn = sqlite3.connect(db_path)
            cur = conn.cursor()
            cur.execute("PRAGMA table_info(data)")
            schema = cur.fetchall()
            conn.close()
            if schema:
                with st.expander("Table schema (`data`)"):
                    st.dataframe(
                        pd.DataFrame(schema, columns=["cid", "name", "type", "notnull", "dflt_value", "pk"]),
                        hide_index=True,
                        width="stretch",
                    )
        except Exception:
            pass

        # Query editor
        default_query = "SELECT * FROM data LIMIT 50"
        query = st.text_area(
            "SQL",
            value=default_query,
            height=120,
            label_visibility="collapsed",
            key=f"sql_{insights.get('dataset', 'unknown')}",
        )

        col1, col2 = st.columns([1, 6])
        with col1:
            run = st.button("Run", type="primary", width="stretch")
        with col2:
            limit = st.number_input("Limit", value=200, min_value=10, max_value=10000, step=50, label_visibility="collapsed")

        if run and query.strip():
            with st.spinner("Querying..."):
                df = query_sqlite(db_path, query.strip(), limit=int(limit))
                if not df.empty:
                    st.dataframe(df, hide_index=True, width="stretch", height=400)
                    st.caption(f"{len(df)} rows returned")
                    # Download button
                    csv = df.to_csv(index=False)
                    st.download_button(
                        "Download CSV",
                        csv,
                        f"{insights['dataset']}_query.csv",
                        "text/csv",
                        width="stretch",
                    )
                else:
                    st.info("No rows returned.")


def render_dataset_sidebar(datasets: list[dict]) -> Optional[dict]:
    """Sidebar dataset picker."""
    with st.sidebar:
        st.title(":material/psychology: Jarvis Pipeline")
        st.caption("Processed datasets")

        if not datasets:
            st.warning("No datasets found in output/")
            return None

        names = [d["dataset"] for d in datasets]
        selected = st.segmented_control(
            "Dataset",
            options=names,
            default=names[0],
            format_func=lambda x: x.replace("_", " ").title(),
        )

        if not selected:
            return None

        # Show metadata for selected
        ds = next(d for d in datasets if d["dataset"] == selected)
        st.divider()
        st.markdown(f"**Source:** `{Path(ds.get('source_file', '')).name}`")
        st.markdown(f"**Rows:** `{ds.get('rows', 0):,}`")
        st.markdown(f"**Columns:** `{len(ds.get('columns', []))}`")
        tr = ds.get("time_report", {})
        cw = tr.get("chosen_window", [0, 0])
        st.markdown(f"**Time window:** `{cw[0]}–{cw[1]}`")

        return ds


def render_page_header():
    """Header with title and refresh."""
    with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
        st.title(":material/psychology: Jarvis Pipeline Dashboard")
        if st.button(":material/refresh: Refresh", type="tertiary"):
            st.cache_data.clear()
            st.rerun()


# ─── Main ───
def main():
    render_page_header()

    datasets = list_datasets()
    selected = render_dataset_sidebar(datasets)

    if not selected:
        st.info("Run the pipeline on a dataset to see it here: `python pipeline.py <file> --name <name>`")
        return

    # Full insights
    insights = load_insights(selected["dataset"])

    # KPI row
    render_kpi_row(insights)

    st.divider()

    # Main content tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        ":material/insights: Insights",
        ":material/psychology: Senior Insights",
        ":material/bar_chart: Charts",
        ":material/report_problem: Quality",
        ":material/database: Query",
    ])

    with tab1:
        render_insights_section(insights)

    with tab2:
        render_senior_insights_section(insights)

    with tab3:
        render_chart_gallery(insights)

    with tab4:
        render_quality_section(insights)

    with tab5:
        render_sql_editor(insights)


if __name__ == "__main__":
    main()