#!/usr/bin/env python3
"""
Jarvis Web UI - Standalone wrapper for jarvis.py
Uses only packages already in requirements: flask, plotly, pandas
No nicegui, no src/ package needed.
"""
import os
import sys
import tempfile
import shutil
import json
import subprocess
from pathlib import Path

# Add current directory to path for importing jarvis
sys.path.insert(0, str(Path(__file__).parent))

import jarvis as J
from jarvis import (
    S, load, dclean, autoclean, ask, chart, dashboard, explore,
    predict, cluster, anomaly, forecast,
    quality_lines, print_quality as quality, print_insights as insights, profile, report,
    fill, drop_cols, dropna_rows, dropsubtotals, unpivot,
    save, undo, apply_last, sql,
    corr_chart, viz, viz_column, viz_by, viz_vs,
)

# Try to import flask
try:
    from flask import Flask, render_template_string, request, jsonify, send_from_directory
    FLASK_AVAILABLE = True
except ImportError:
    FLASK_AVAILABLE = False

# Try to import plotly
try:
    import plotly
    import plotly.graph_objects as go
    import plotly.io as pio
    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False

# ---- HTML Template ----
HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Jarvis Data Analyst</title>
    <style>
        * { box-sizing: border-box; margin: 0; padding: 0; }
        body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; background: #f5f6fa; color: #2c3e50; }
        .container { display: flex; height: 100vh; }
        .sidebar { width: 320px; background: #fff; border-right: 1px solid #e1e4e8; padding: 20px; overflow-y: auto; }
        .main { flex: 1; padding: 20px; overflow-y: auto; }
        .header { font-size: 1.5rem; font-weight: 700; color: #1976d2; margin-bottom: 24px; }
        .section { margin-bottom: 24px; }
        .section-title { font-weight: 600; color: #1976d2; margin-bottom: 12px; font-size: 0.9rem; text-transform: uppercase; letter-spacing: 0.5px; }
        .btn { display: block; width: 100%; padding: 10px 14px; margin-bottom: 8px; background: #f5f5f5; border: 1px solid #e1e4e8; border-radius: 6px; cursor: pointer; font-size: 0.85rem; text-align: left; transition: all 0.15s; }
        .btn:hover { background: #e3f2fd; border-color: #1976d2; color: #1976d2; }
        .btn.primary { background: #1976d2; color: #fff; border-color: #1976d2; }
        .btn.primary:hover { background: #1565c0; }
        .upload-area { border: 2px dashed #ccc; border-radius: 8px; padding: 20px; text-align: center; margin-bottom: 12px; }
        .upload-area.dragover { border-color: #1976d2; background: #e3f2fd; }
        .status-badge { display: inline-block; padding: 4px 10px; border-radius: 12px; font-size: 0.75rem; font-weight: 600; }
        .status-loaded { background: #c8e6c9; color: #2e7d32; }
        .status-empty { background: #ffcdd2; color: #c62828; }
        .chat-area { background: #fff; border: 1px solid #e1e4e8; border-radius: 8px; padding: 16px; margin-top: 16px; min-height: 300px; max-height: 500px; overflow-y: auto; }
        .msg { padding: 10px 14px; margin: 8px 0; border-radius: 8px; font-size: 0.9rem; line-height: 1.5; }
        .msg-user { background: #e3f2fd; margin-left: 20%; }
        .msg-assistant { background: #f5f5f5; margin-right: 20%; }
        .msg-error { background: #ffebee; color: #c62828; }
        .msg-success { background: #e8f5e9; color: #2e7d32; }
        .input-row { display: flex; gap: 8px; margin-top: 16px; }
        .input-row input { flex: 1; padding: 12px; border: 1px solid #ccc; border-radius: 6px; font-size: 1rem; }
        .input-row button { padding: 12px 24px; background: #1976d2; color: #fff; border: none; border-radius: 6px; font-size: 1rem; cursor: pointer; }
        .input-row button:hover { background: #1565c0; }
        .results { margin-top: 16px; }
        table { width: 100%; border-collapse: collapse; font-size: 0.85rem; }
        th, td { padding: 8px 12px; text-align: left; border-bottom: 1px solid #e1e4e8; }
        th { background: #f5f5f5; font-weight: 600; }
        .example-btns { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 8px; }
        .example-btn { padding: 6px 12px; background: #f5f5f5; border: 1px solid #e1e4e8; border-radius: 4px; font-size: 0.8rem; cursor: pointer; }
        .example-btn:hover { background: #e3f2fd; border-color: #1976d2; }
        .log-area { background: #fafafa; border: 1px solid #e1e4e8; border-radius: 8px; padding: 12px; margin-top: 16px; max-height: 200px; overflow-y: auto; font-family: monospace; font-size: 0.8rem; }
        .log-entry { padding: 4px 0; color: #555; }
        .log-info { color: #1976d2; }
        .log-success { color: #2e7d32; }
        .log-error { color: #c62828; }
        .log-warning { color: #f57c00; }
        .chart-container { background: #fff; border: 1px solid #e1e4e8; border-radius: 8px; padding: 16px; margin-top: 16px; }
        select, input[type="text"] { padding: 8px 12px; border: 1px solid #ccc; border-radius: 6px; font-size: 0.85rem; margin-bottom: 8px; width: 100%; }
        .row { display: flex; gap: 12px; }
        .row > * { flex: 1; }
    </style>
</head>
<body>
    <div class="container">
        <aside class="sidebar">
            <div class="header">🤖 Jarvis Data Analyst</div>

            <div class="section">
                <div class="section-title">📁 Load Data</div>
                <div class="upload-area" id="uploadArea">
                    <input type="file" id="fileInput" accept=".csv,.xlsx,.tsv,.json,.parquet" style="display:none;">
                    <p>Drag & drop or click to select CSV, Excel, TSV, JSON, Parquet</p>
                </div>
                <button class="btn" onclick="autoClean()">🧹 Auto-clean</button>
                <button class="btn" onclick="undo()">🔄 Undo</button>
            </div>

            <div class="section">
                <div class="section-title">📊 Dataset Info</div>
                <div id="dataInfo"><span class="status-badge status-empty">No data loaded</span></div>
            </div>

            <div class="section">
                <div class="section-title">⚡ Quick Actions</div>
                <button class="btn" onclick="runDashboard()">📈 Dashboard</button>
                <button class="btn" onclick="runExplore()">🔍 Explore</button>
                <button class="btn" onclick="runQuality()">📋 Quality</button>
                <button class="btn" onclick="runInsights()">💡 Insights</button>
                <button class="btn" onclick="runReport()">📝 Report</button>
            </div>

            <div class="section">
                <div class="section-title">🧠 Models</div>
                <select id="targetSelect"><option value="">Select target column</option></select>
                <div class="row" style="margin-top:8px;">
                    <button class="btn flex-1" onclick="runPredict()">🎯 Predict</button>
                    <button class="btn flex-1" onclick="runForecast()">🔮 Forecast</button>
                </div>
                <button class="btn" onclick="runCluster()" style="margin-top:8px;">🎯 Cluster</button>
                <button class="btn" onclick="runAnomaly()" style="margin-top:8px;">🚨 Anomaly</button>
            </div>

            <div class="section">
                <div class="section-title">📊 Chart Builder</div>
                <select id="chartType">
                    <option value="bar">Bar</option>
                    <option value="line">Line</option>
                    <option value="scatter">Scatter</option>
                    <option value="hist">Histogram</option>
                    <option value="map">Map</option>
                    <option value="count">Count</option>
                </select>
                <select id="chartX"><option value="">X / Measure</option></select>
                <select id="chartY"><option value="">Y / Group by</option></select>
                <select id="chartAgg">
                    <option value="mean">Mean</option>
                    <option value="sum">Sum</option>
                    <option value="count">Count</option>
                    <option value="median">Median</option>
                    <option value="max">Max</option>
                    <option value="min">Min</option>
                </select>
                <button class="btn" onclick="buildChart()">Create Chart</button>
            </div>

            <div class="section">
                <div class="section-title">📋 Output Log</div>
                <div class="log-area" id="logArea"></div>
            </div>
        </aside>

        <main class="main">
            <section class="section">
                <h2 class="section-title">💬 Ask a Question</h2>
                <div class="input-row">
                    <input type="text" id="queryInput" placeholder='e.g., "average amount by branch" or "show rows where status is Pending"'>
                    <button onclick="processQuery()">Ask</button>
                </div>
                <div class="example-btns">
                    <button class="example-btn" onclick="setQuery('average amount by branch')">average amount by branch</button>
                    <button class="example-btn" onclick="setQuery('count by status')">count by status</button>
                    <button class="example-btn" onclick="setQuery('total sales over time')">total sales over time</button>
                    <button class="example-btn" onclick="setQuery('top 5 by revenue')">top 5 by revenue</button>
                </div>
            </section>

            <section id="results" class="results"></section>

            <section class="section">
                <div class="chart-container" id="chartContainer" style="display:none;">
                    <h3 id="chartTitle">Chart</h3>
                    <div id="plotlyChart"></div>
                </div>
            </section>
        </main>
    </div>

    <script>
        // --- State ---
        let currentChart = null;

        // --- Helpers ---
        function log(msg, level = 'info') {
            const logArea = document.getElementById('logArea');
            const entry = document.createElement('div');
            entry.className = 'log-entry log-' + level;
            entry.textContent = '[' + new Date().toLocaleTimeString() + '] ' + msg;
            logArea.insertBefore(entry, logArea.firstChild);
        }

        function setQuery(q) {
            document.getElementById('queryInput').value = q;
        }

        function refreshDataInfo() {
            fetch('/api/data-info')
                .then(r => r.json())
                .then(d => {
                    const el = document.getElementById('dataInfo');
                    if (d.loaded) {
                        el.innerHTML = '<span class="status-badge status-loaded">✅ ' + d.rows + ' rows × ' + d.cols + ' cols</span><br><small>Columns: ' + d.columns.join(', ') + '</small>';
                        if (d.sample) el.innerHTML += '<br><span style="color:#f57c00">⚠️ Sample: ' + (d.sample_frac * 100).toFixed(1) + '% of ' + d.total_rows + ' rows</span>';
                        document.getElementById('targetSelect').innerHTML = '<option value="">Select target column</option>' + d.columns.map(c => '<option value="' + c + '">' + c + '</option>').join('');
                        document.getElementById('chartX').innerHTML = '<option value="">X / Measure</option>' + d.columns.map(c => '<option value="' + c + '">' + c + '</option>').join('');
                        document.getElementById('chartY').innerHTML = '<option value="">Y / Group by</option>' + d.columns.map(c => '<option value="' + c + '">' + c + '</option>').join('');
                    } else {
                        el.innerHTML = '<span class="status-badge status-empty">No data loaded</span>';
                        document.getElementById('targetSelect').innerHTML = '<option value="">Select target column</option>';
                        document.getElementById('chartX').innerHTML = '<option value="">X / Measure</option>';
                        document.getElementById('chartY').innerHTML = '<option value="">Y / Group by</option>';
                    }
                })
                .catch(() => log('Failed to refresh data info', 'error'));
        }

        function logMessage(msg, level = 'info') {
            const logArea = document.getElementById('logArea');
            const entry = document.createElement('div');
            entry.className = 'log-entry log-' + level;
            entry.textContent = '[' + new Date().toLocaleTimeString() + '] ' + msg;
            logArea.insertBefore(entry, logArea.firstChild);
        }

        // --- File Upload ---
        const uploadArea = document.getElementById('uploadArea');
        const fileInput = document.getElementById('fileInput');

        uploadArea.addEventListener('click', () => fileInput.click());
        uploadArea.addEventListener('dragover', e => { e.preventDefault(); uploadArea.classList.add('dragover'); });
        uploadArea.addEventListener('dragleave', () => uploadArea.classList.remove('dragover'));
        uploadArea.addEventListener('drop', e => { e.preventDefault(); uploadArea.classList.remove('dragover'); if (e.dataTransfer.files.length) handleFile(e.dataTransfer.files[0]); });
        fileInput.addEventListener('change', e => { if (e.target.files.length) handleFile(e.target.files[0]); });

        async function handleFile(file) {
            logMessage('📥 Loading ' + file.name + '...', 'info');
            const formData = new FormData();
            formData.append('file', file);
            try {
                const res = await fetch('/api/upload', { method: 'POST', body: formData });
                const data = await res.json();
                if (data.success) {
                    logMessage('✅ Loaded: ' + data.rows + ' rows × ' + data.cols + ' columns', 'success');
                    refreshDataInfo();
                } else {
                    logMessage('❌ ' + data.error, 'error');
                }
            } catch (e) {
                logMessage('❌ Upload failed: ' + e, 'error');
            }
        }

        // --- Core Actions ---
        async function postJson(url, body) {
            const res = await fetch(url, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
            return res.json();
        }

        function autoClean() { postJson('/api/autoclean', {}).then(d => { if (d.success) { logMessage('✅ Autoclean complete', 'success'); refreshDataInfo(); } else logMessage('❌ ' + d.error, 'error'); }); }
        function undo() { postJson('/api/undo', {}).then(d => { if (d.success) { logMessage('↩️ Undo complete', 'success'); refreshDataInfo(); } else logMessage('❌ ' + d.error, 'error'); }); }
        function runDashboard() { logMessage('📈 Generating dashboard...', 'info'); postJson('/api/dashboard', {}).then(d => { if (d.success) logMessage('✅ Dashboard complete', 'success'); else logMessage('❌ ' + d.error, 'error'); }); }
        function runExplore() { logMessage('🔍 Generating explore page...', 'info'); postJson('/api/explore', {}).then(d => { if (d.success) logMessage('✅ Explore opened', 'success'); else logMessage('❌ ' + d.error, 'error'); }); }
        function runQuality() { logMessage('📋 Generating quality...', 'info'); postJson('/api/quality', {}).then(d => { if (d.success) logMessage('✅ Quality complete', 'success'); else logMessage('❌ ' + d.error, 'error'); }); }
        function runInsights() { logMessage('💡 Generating insights...', 'info'); postJson('/api/insights', {}).then(d => { if (d.success) logMessage('✅ Insights complete', 'success'); else logMessage('❌ ' + d.error, 'error'); }); }
        function runReport() { logMessage('📝 Generating report...', 'info'); postJson('/api/report', {}).then(d => { if (d.success) logMessage('✅ Report saved', 'success'); else logMessage('❌ ' + d.error, 'error'); }); }

        function runPredict() { const t = document.getElementById('targetSelect').value; if (!t) return logMessage('❌ Select target', 'error'); logMessage('🎯 Predicting ' + t + '...', 'info'); postJson('/api/predict', { target: t }).then(d => { if (d.success) { logMessage('✅ Predict done', 'success'); refreshDataInfo(); } else logMessage('❌ ' + d.error, 'error'); }); }
        function runForecast() { const t = document.getElementById('targetSelect').value; if (!t) return logMessage('❌ Select target', 'error'); logMessage('🔮 Forecasting ' + t + '...', 'info'); postJson('/api/forecast', { target: t }).then(d => { if (d.success) { logMessage('✅ Forecast done', 'success'); refreshDataInfo(); } else logMessage('❌ ' + d.error, 'error'); }); }
        function runCluster() { logMessage('🎯 Clustering...', 'info'); postJson('/api/cluster', {}).then(d => { if (d.success) { logMessage('✅ Cluster done', 'success'); refreshDataInfo(); } else logMessage('❌ ' + d.error, 'error'); }); }
        function runAnomaly() { logMessage('🚨 Anomaly detection...', 'info'); postJson('/api/anomaly', {}).then(d => { if (d.success) { logMessage('✅ Anomaly done', 'success'); refreshDataInfo(); } else logMessage('❌ ' + d.error, 'error'); }); }

        function buildChart() {
            const type = document.getElementById('chartType').value;
            const x = document.getElementById('chartX').value;
            const y = document.getElementById('chartY').value;
            const agg = document.getElementById('chartAgg').value;
            if (!x) return logMessage('❌ Select X', 'error');
            let req = '';
            if (type === 'count') req = 'chart count by ' + x;
            else if (type === 'bar') req = y ? 'chart ' + agg + ' ' + x + ' by ' + y : 'chart count by ' + x;
            else if (type === 'line') req = agg !== 'count' ? 'chart ' + agg + ' ' + x + ' over time' : 'chart rows over time';
            else if (type === 'scatter') req = y ? 'chart ' + x + ' vs ' + y : 'chart ' + x + ' vs ' + x;
            else if (type === 'hist') req = 'chart ' + x;
            else if (type === 'map') req = 'chart map';
            logMessage('📊 ' + req, 'info');
            postJson('/api/chart', { request: req }).then(d => {
                if (d.success) { logMessage('✅ Chart created', 'success'); renderChart(d.chart); }
                else logMessage('❌ ' + d.error, 'error');
            });
        }

        function renderChart(chartData) {
            if (!window.Plotly) { logMessage('Plotly not loaded', 'warning'); return; }
            const container = document.getElementById('plotlyChart');
            container.style.display = 'block';
            document.getElementById('chartTitle').textContent = chartData.title;
            const traces = [];
            if (chartData.kind === 'bar') {
                if (chartData.vertical) {
                    traces.push({ type: 'bar', x: chartData.labels, y: chartData.values, marker: { color: '#4C78A8' } });
                } else {
                    traces.push({ type: 'bar', orientation: 'h', y: chartData.labels, x: chartData.values, marker: { color: '#4C78A8' } });
                }
            } else if (chartData.kind === 'line') {
                traces.push({ type: 'scatter', mode: 'lines+markers', x: chartData.labels, y: chartData.values, line: { color: '#4C78A8' } });
            } else if (chartData.kind === 'scatter') {
                traces.push({ type: 'scatter', mode: 'markers', x: chartData.x, y: chartData.y, marker: { size: 8, opacity: 0.6, color: '#4C78A8' } });
            } else if (chartData.kind === 'hist') {
                traces.push({ type: 'bar', x: chartData.centers, y: chartData.values, width: chartData.widths, marker: { color: '#4C78A8' } });
            }
            Plotly.newPlot('plotlyChart', { data: traces, layout: { title: chartData.title, margin: { l: 60, r: 20, t: 60, b: 60 }, paper_bgcolor: 'white', plot_bgcolor: 'white' } });
            document.getElementById('chartContainer').style.display = 'block';
        }

        // --- Query ---
        async function processQuery() {
            const input = document.getElementById('queryInput');
            const q = input.value.trim();
            if (!q) return;
            logMessage('💬 ' + q, 'info');
            input.value = '';
            try {
                const res = await postJson('/api/ask', { query: q });
                renderResult(res);
                if (res.success) logMessage('✅ Done', 'success');
                else logMessage('❌ ' + res.error, 'error');
            } catch (e) {
                logMessage('❌ ' + e, 'error');
            }
        }

        function setQuery(q) { document.getElementById('queryInput').value = q; }

        function renderResult(res) {
            const container = document.getElementById('results');
            container.innerHTML = '';
            if (res.success && res.data) {
                if (res.data.columns && res.data.rows) {
                    let html = '<table><thead><tr>';
                    res.data.columns.forEach(c => html += '<th>' + c + '</th>');
                    html += '</tr></thead><tbody>';
                    res.data.rows.slice(0, 100).forEach(row => {
                        html += '<tr>';
                        res.data.columns.forEach(c => html += '<td>' + (row[c] ?? '') + '</td>');
                        html += '</tr>';
                    });
                    html += '</tbody></table>';
                    if (res.data.rows.length > 100) html += '<p style="color:#666;margin-top:8px">Showing 100 of ' + res.data.rows.length + ' rows</p>';
                    container.innerHTML = html;
                } else {
                    container.innerHTML = '<pre>' + JSON.stringify(res.data, null, 2) + '</pre>';
                }
            } else if (res.error) {
                container.innerHTML = '<div class="msg msg-error">Error: ' + res.error + '</div>';
            }
        }

        // --- Init ---
        document.addEventListener('DOMContentLoaded', () => {
            refreshDataInfo();
            document.getElementById('queryInput').addEventListener('keypress', e => { if (e.key === 'Enter') processQuery(); });
        });
    </script>
    {{ plotly_script }}
</body>
</html>
"""

# ---- Flask App ----
if FLASK_AVAILABLE:
    app = Flask(__name__)

    @app.route('/')
    def index():
        plotly_script = ''
        if PLOTLY_AVAILABLE:
            plotly_script = '<script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>'
        return render_template_string(HTML_TEMPLATE, plotly_script=plotly_script)

    @app.route('/api/upload', methods=['POST'])
    def upload():
        if 'file' not in request.files:
            return jsonify(success=False, error='No file')
        f = request.files['file']
        suffix = Path(f.filename).suffix
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tf:
            f.save(tf.name)
            tf_path = tf.name
        try:
            J.load(tf_path, clean=True)
            os.unlink(tf_path)
            return jsonify(success=True, rows=len(J.S.df), cols=len(J.S.df.columns))
        except Exception as e:
            if os.path.exists(tf_path):
                os.unlink(tf_path)
            return jsonify(success=False, error=str(e))

    @app.route('/api/data-info')
    def data_info():
        if J.S.df is None:
            return jsonify(loaded=False)
        cols = list(J.S.df.columns)
        sample = J.S.sample_info
        return jsonify(loaded=True, rows=len(J.S.df), cols=len(cols), columns=cols,
                       sample=bool(sample), sample_frac=sample['frac'] if sample else 0,
                       total_rows=sample['rows_total'] if sample else len(J.S.df))

    @app.route('/api/autoclean', methods=['POST'])
    def autoclean_api():
        if J.S.df is None:
            return jsonify(success=False, error='No data loaded')
        try:
            J.autoclean()
            return jsonify(success=True)
        except Exception as e:
            return jsonify(success=False, error=str(e))

    @app.route('/api/undo', methods=['POST'])
    def undo_api():
        try:
            J.undo()
            return jsonify(success=True)
        except Exception as e:
            return jsonify(success=False, error=str(e))

    @app.route('/api/dashboard', methods=['POST'])
    def dashboard_api():
        try:
            J.dashboard()
            return jsonify(success=True)
        except Exception as e:
            return jsonify(success=False, error=str(e))

    @app.route('/api/explore', methods=['POST'])
    def explore_api():
        try:
            J.explore()
            return jsonify(success=True)
        except Exception as e:
            return jsonify(success=False, error=str(e))

    @app.route('/api/quality', methods=['POST'])
    def quality_api():
        try:
            J.quality()
            return jsonify(success=True)
        except Exception as e:
            return jsonify(success=False, error=str(e))

    @app.route('/api/insights', methods=['POST'])
    def insights_api():
        try:
            J.insights()
            return jsonify(success=True)
        except Exception as e:
            return jsonify(success=False, error=str(e))

    @app.route('/api/report', methods=['POST'])
    def report_api():
        try:
            J.report()
            return jsonify(success=True)
        except Exception as e:
            return jsonify(success=False, error=str(e))

    @app.route('/api/ask', methods=['POST'])
    def ask_api():
        data = request.get_json()
        q = data.get('query', '').strip()
        if not q:
            return jsonify(success=False, error='Empty query')
        try:
            # Capture output
            import io, sys
            old_stdout = sys.stdout
            sys.stdout = io.StringIO()
            J.ask(q)
            output = sys.stdout.getvalue()
            sys.stdout = old_stdout

            # Check if there's a result DataFrame
            if J.S.last is not None and isinstance(J.S.last, J.pd.DataFrame):
                df = J.S.last
                return jsonify(success=True, data={'columns': list(df.columns), 'rows': df.to_dict('records')})
            return jsonify(success=True, data={'output': output})
        except Exception as e:
            return jsonify(success=False, error=str(e))

    @app.route('/api/chart', methods=['POST'])
    def chart_api():
        data = request.get_json()
        req = data.get('request', '').strip()
        if not req:
            return jsonify(success=False, error='Empty request')
        try:
            # Capture chart spec
            import io, sys
            old_stdout = sys.stdout
            sys.stdout = io.StringIO()
            J.chart(req)
            output = sys.stdout.getvalue()
            sys.stdout = old_stdout

            # Try to get the last chart spec
            if hasattr(J, 'S') and hasattr(J.S, 'last_chart') and J.S.last_chart:
                spec = J.S.last_chart
                # Make it JSON serializable
                return jsonify(success=True, chart=spec)
            return jsonify(success=True, output=output)
        except Exception as e:
            return jsonify(success=False, error=str(e))

    @app.route('/api/predict', methods=['POST'])
    def predict_api():
        data = request.get_json()
        target = data.get('target', '').strip()
        if not target:
            return jsonify(success=False, error='No target')
        try:
            import io, sys
            old_stdout = sys.stdout
            sys.stdout = io.StringIO()
            J.predict(target)
            output = sys.stdout.getvalue()
            sys.stdout = old_stdout
            return jsonify(success=True, output=output)
        except Exception as e:
            return jsonify(success=False, error=str(e))

    @app.route('/api/forecast', methods=['POST'])
    def forecast_api():
        data = request.get_json()
        target = data.get('target', '').strip()
        if not target:
            return jsonify(success=False, error='No target')
        try:
            import io, sys
            old_stdout = sys.stdout
            sys.stdout = io.StringIO()
            dates = list(J.S.df.select_dtypes('datetime').columns)
            if not dates:
                return jsonify(success=False, error='No date column')
            J.forecast(f'{target} by {dates[0]}')
            output = sys.stdout.getvalue()
            sys.stdout = old_stdout
            return jsonify(success=True, output=output)
        except Exception as e:
            return jsonify(success=False, error=str(e))

    @app.route('/api/cluster', methods=['POST'])
    def cluster_api():
        try:
            import io, sys
            old_stdout = sys.stdout
            sys.stdout = io.StringIO()
            J.cluster()
            output = sys.stdout.getvalue()
            sys.stdout = old_stdout
            return jsonify(success=True, output=output)
        except Exception as e:
            return jsonify(success=False, error=str(e))

    @app.route('/api/anomaly', methods=['POST'])
    def anomaly_api():
        try:
            import io, sys
            old_stdout = sys.stdout
            sys.stdout = io.StringIO()
            J.anomaly()
            output = sys.stdout.getvalue()
            sys.stdout = old_stdout
            return jsonify(success=True, output=output)
        except Exception as e:
            return jsonify(success=False, error=str(e))

    @app.route('/favicon.ico')
    def favicon():
        return '', 204

    # --- Run ---
    if __name__ == '__main__':
        import sys
        if len(sys.argv) > 1 and sys.argv[1] == '--cli':
            # CLI mode
            J.main()
        else:
            # Web UI mode
            print("🌐 Starting Jarvis Web UI on http://localhost:8501")
            print("   Press Ctrl+C to stop")
            app.run(host='localhost', port=8501, debug=False)
else:
    # Fallback: CLI only
    if __name__ == '__main__':
        J.main()