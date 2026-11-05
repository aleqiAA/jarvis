import contextlib
import importlib.util
import io
import json
import os
import shutil
import sys
import tempfile
import time
import traceback
import warnings

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))


def find_jarvis():
    given = os.environ.get("JARVIS_PY")
    if given:
        return given
    here = HERE
    for _ in range(4):                                  # this folder, then up to three levels above it
        candidate = os.path.join(here, "jarvis.py")
        if os.path.isfile(candidate):
            return candidate
        here = os.path.dirname(here)
    return None


JARVIS_PY = find_jarvis()
if not JARVIS_PY or not os.path.isfile(JARVIS_PY):
    sys.exit("Could not find jarvis.py. Put it in this folder or a parent folder, or point to it:\n"
             "  PowerShell:       $env:JARVIS_PY = \"C:\\Jarvis\\jarvis.py\"\n"
             "  Command Prompt:   set JARVIS_PY=C:\\Jarvis\\jarvis.py")
FAST = "--fast" in sys.argv

HOME = tempfile.mkdtemp(prefix="jarvis_tests_")
for name in os.listdir(os.path.join(HERE, "data")):
    shutil.copy(os.path.join(HERE, "data", name), HOME)
os.environ["JARVIS_HOME"] = HOME

import numpy as np
import pandas as pd

spec = importlib.util.spec_from_file_location("jarvis_under_test", JARVIS_PY)
J = importlib.util.module_from_spec(spec)
with contextlib.redirect_stdout(io.StringIO()):
    spec.loader.exec_module(J)
ORIGINAL_CHAT = J.chat

TESTS = []


def test(name, slow=False):
    def deco(fn):
        TESTS.append((name, fn, slow))
        return fn
    return deco


def quiet(fn, *a, **k):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        r = fn(*a, **k)
    return r, buf.getvalue()


def load(file, clean=True):
    path = file if os.path.isabs(file) else os.path.join(HOME, file)
    _, out = quiet(J.load, path, clean)
    return J.S.df


def load_text(file, clean=True):
    path = os.path.join(HOME, file)
    _, out = quiet(J.load, path, clean)
    return J.S.df, out


def rule(q):
    J.S.last = None
    ok, _ = quiet(J.quick_answer, q)
    return ok, J.S.last


def first_value(frame):
    return frame.iloc[0, 0] if len(frame) == 1 else frame


def ask_with(model, q):
    J.chat = model
    try:
        _, out = quiet(J.ask, q)
    finally:
        J.chat = ORIGINAL_CHAT
    return out


def eq(got, want, label=""):
    assert got == want, f"{label} got {got!r}, expected {want!r}"


def near(got, want, tol=0.01, label=""):
    assert abs(float(got) - float(want)) <= tol, f"{label} got {got}, expected {want}"


# ======================================================================= CLEANING
@test("cleaning: matatu trips (junk lines, repeated headers, footer, units, decimal commas)")
def _():
    d = load("messy_trips.csv")
    eq(len(d), 720, "rows")
    assert d.trip_id.astype(str).str.startswith("T-").all(), "a footer/note line was kept as data"
    eq(int(d.passengers.isna().sum()), 18, "passenger nulls")
    eq(int(d.fuel_litres.isna().sum()), 12, "fuel_litres nulls")
    eq(int(d.distance_km.isna().sum()), 8, "distance nulls")
    near(d.distance_km.max(), 42.8, 0.001, "longest distance (decimal commas must not become x10)")
    eq(sorted(d.status.dropna().unique()), ["Cancelled", "Completed", "Delayed"], "status values")
    eq(d.route.nunique(), 8, "routes")
    assert d.departure_time.astype(str).str.fullmatch(r"\d\d:\d\d|nan").all(), "clock times must stay HH:MM text"
    comp = d[d.status == "Completed"]
    eq(int((comp.fare_collected - comp.fuel_cost).sum()), 399670, "profit of Completed trips")
    avg = d.groupby("vehicle_type").passengers.mean().round(2).to_dict()
    eq(avg, {"14-seater": 10.24, "25-seater": 18.98, "33-seater": 24.56}, "avg passengers")
    fare = d.groupby("route").fare_collected.sum().astype(int).to_dict()
    eq(fare["Nairobi-Thika"], 276020, "Thika fare total")
    eq(fare["Nairobi-Westlands"], 38470, "Westlands fare total")


@test("cleaning: farm deliveries (placeholders 99/9999, typos, units, TOTAL row)")
def _():
    d = load("messy_farm.csv")
    eq(len(d), 320, "rows")
    eq((d.county.nunique(), d.crop.nunique()), (6, 6), "county, crop uniques")
    eq(float(d.quantity_kg.max()), 400.0, "quantity max (9999 placeholders)")
    eq(int(d.quantity_kg.isna().sum()), 28, "quantity nulls")
    eq(float(d.quality_score.max()), 10.0, "quality max (99 placeholders)")
    eq(int(d.quality_score.isna().sum()), 24, "quality nulls")
    eq(int(d.price_per_kg.isna().sum()), 14, "price nulls")
    eq(int(d.delivery_date.isna().sum()), 10, "date nulls")
    assert "Nyeri County" not in set(d.county.dropna()), "'Nyeri County' should merge into 'Nyeri'"


@test("cleaning: sales (mixed date formats, ISO dates in a day-first column)")
def _():
    d = load("messy_sales.csv")
    eq(len(d), 300, "rows")
    eq(float(d.rating.max()), 10.0, "rating max")
    months = d.order_date.dt.month.value_counts().sort_index().to_dict()
    want = {1: 28, 2: 28, 3: 18, 4: 16, 5: 24, 6: 28, 7: 25, 8: 23, 9: 33, 10: 25, 11: 20, 12: 20}
    eq({int(k): int(v) for k, v in months.items()}, want, "orders per month (day/month swaps)")
    ok, last = rule("count rows where category is Electronics and status is Delivered")
    assert ok and int(last.iloc[0, 0]) == 37, "Electronics and Delivered should be 37"


@test("cleaning: clean files stay untouched (no invented problems)")
def _():
    d = load("sacco_loans.csv", clean=False)
    eq(len(d), 1200, "sacco rows")
    assert str(d.issue_date.dtype).startswith("datetime"), "dates not recognised"
    d = load("clean_sales.xlsx", clean=False)
    eq(len(d), 1800, "retail rows")
    eq(int(d.isna().sum().sum()), 0, "nulls in a file with none")
    assert pd.api.types.is_numeric_dtype(d.revenue), "formula column should load as numbers"


# ======================================================================= RULE-BASED ANSWERS
@test("rules: filters with and/or, rates, distinct counts, comparisons")
def _():
    load("sacco_loans.csv", clean=False)
    ok, r = rule("count rows where status is Defaulted"); eq(int(r.iloc[0, 0]), 104, "defaulted")
    ok, r = rule("count rows where loan_type is Business and status is Defaulted"); eq(int(r.iloc[0, 0]), 44, "business+defaulted")
    ok, r = rule("count rows where branch is Kisumu or Nakuru")
    eq(int(r.iloc[0, 0]), int(J.S.df.branch.isin(["Kisumu", "Nakuru"]).sum()), "or filter")
    ok, r = rule("which branch has the highest default rate"); assert ok
    eq(r.iloc[0, 0], "Kisumu", "highest default rate"); near(r.iloc[0, 1], 16.24, 0.01, "rate")
    ok, r = rule("default rate by branch"); assert ok and len(r) == 5
    ok, r = rule("how many members have more than one loan"); eq(int(r.iloc[0, 0]), 365, "members with >1 loan")
    ok, r = rule("compare average interest_rate between Business and School Fees")
    assert ok and set(r.iloc[:, 0]) == {"Business", "School Fees"}
    near(r.set_index(r.columns[0]).loc["Business", "average"], 13.91, 0.01, "business rate")


@test("rules: things that must NOT be answered by a rule (fall through to the model)")
def _():
    load("sacco_loans.csv", clean=False)
    ok, _ = rule("what is the interest rate by loan_type"); assert not ok, "'interest rate' is not a default-style rate"
    d = load("clean_sales.xlsx", clean=False)
    ok, _ = rule("how many customers have more than two orders")
    assert not ok, "'customers' must not match the column customer_segment"
    ok, _ = rule("which branch has the highest follow up rate"); assert not ok, "no value called 'follow up'"


# ======================================================================= MODEL PLUMBING (scripted model, no Ollama)
@test("model plumbing: derived columns, retries, safety")
def _():
    load("sacco_loans.csv", clean=False)
    before = list(J.S.df.columns)
    seen = {}

    def m1(model, system, user):
        seen["u"] = user
        return "```python\nresult = df[df['status'] == 'Active']['amount_minus_repaid_to_date'].sum()\n```"
    out = ask_with(m1, "what is the total outstanding balance (amount minus repaid_to_date) of Active loans")
    assert "amount_minus_repaid_to_date" in seen["u"], "derived column not offered to the model"
    assert "219072400" in out, out
    eq(list(J.S.df.columns), before, "temporary derived column must be removed afterwards")

    calls = []

    def m2(model, system, user):
        calls.append(user)
        if len(calls) == 1:
            return "```python\nresult = df[df['status']=='Active']['amount'] - df[df['status']=='Active']['repaid_to_date'].reset_index(drop=True)\n```"
        return "```python\na = df[df['status']=='Active']\nresult = (a['amount'] - a['repaid_to_date']).sum()\n```"
    out = ask_with(m2, "what is the total outstanding balance of Active loans")
    eq(len(calls), 2, "a mostly-NaN answer must trigger one retry")
    assert "219072400" in out, out

    calls.clear()

    def m3(model, system, user):
        calls.append(user)
        if len(calls) == 1:
            return "```python\nresult = df['member_id'].nunique() - df['member_id'].value_counts().sum()\n```"
        return "```python\nresult = int((df['member_id'].value_counts() > 1).sum())\n```"
    out = ask_with(m3, "how many members have more than a single loan")
    eq(len(calls), 2, "a negative count must trigger a retry")
    assert "365" in out, out

    def m4(model, system, user):
        return "```python\nimport pandas as pd\nresult = len(df)\n```"
    out = ask_with(m4, "give me the size of the table please")
    assert "1200" in out, "import lines should be stripped, not blocked"

    ok, problems = J.safe_code("import os\nresult = 1"); assert not ok
    ok, problems = J.safe_code("result = open('x').read()"); assert not ok
    ok, problems = J.safe_code("result = df.groupby('a')['b'].sum()"); assert ok

    def m5(model, system, user):
        return "```sql\nSELECT * FROM read_csv('x.csv')\n```"
    out = ask_with(m5, "show everything in that file") if False else None
    J.chat = lambda model, system, user: "```sql\nSELECT * FROM read_csv('/etc/passwd')\n```"
    try:
        _, out = quiet(J.sql, "show the file")
    finally:
        J.chat = ORIGINAL_CHAT
    assert "Could not write a working query" in out or "error" in out.lower(), "model-written SQL must not read files"


# ======================================================================= STATISTICS
@test("models: predict finds an XOR pattern and names the right inputs", slow=True)
def _():
    load("clean_sales.xlsx", clean=False)
    _, out = quiet(J.predict, "follow_up_needed")
    assert "non-linear pattern" in out, "XOR warning missing"
    line = next(l for l in out.splitlines() if "Most useful inputs" in l)
    top2 = [p.split(" (")[0].strip() for p in line.split(":", 1)[1].split(",")[:2]]
    eq(sorted(top2), ["new_customer", "promo_item"], "top inputs")
    load("fraud_xor.csv", clean=False)
    _, out = quiet(J.predict, "flagged")
    assert "non-linear pattern" in out
    J.S.df = J.S.df.drop(columns=["foreign_country"])
    _, out = quiet(J.predict, "flagged")
    assert "no better than always guessing" in out, "one input alone must carry no signal"


# ======================================================================= LAYOUTS (generated on the fly)
def write_csv(name, lines):
    path = os.path.join(HOME, name)
    with open(path, "w") as f:
        f.write("\n".join(lines))
    return path


@test("layouts: stacked (two-row) headers, repeated header pairs, merged Excel cells")
def _():
    rng = np.random.default_rng(5)
    male, female, hh = rng.integers(1000, 90000, 30), rng.integers(1000, 90000, 30), rng.integers(300, 30000, 30)
    lines = ["Region,Population,,,Households", ",Male,Female,Total,"]
    for i in range(30):
        lines.append(f"Region {i},{male[i]},{female[i]},{male[i] + female[i]},{hh[i]}")
        if i == 14:
            lines += ["Region,Population,,,Households", ",Male,Female,Total,"]
    d = load(write_csv("lay_a.csv", lines))
    eq(list(d.columns), ["region", "population_male", "population_female", "population_total", "households"], "columns")
    eq(len(d), 30, "rows (repeated header pair removed)")
    from openpyxl import Workbook
    wb = Workbook(); ws = wb.active
    ws.append([None, "Population", None, None, "Housing", None])
    ws.append(["Region", "Male", "Female", "Total", "Units", "Rooms"])
    for i in range(30):
        ws.append([f"Region {i}", int(male[i]), int(female[i]), int(male[i] + female[i]), int(hh[i]), int(hh[i] * 3)])
    ws.merge_cells("B1:D1"); ws.merge_cells("E1:F1")
    p = os.path.join(HOME, "lay_b.xlsx"); wb.save(p)
    d = load(p)
    eq(list(d.columns), ["region", "population_male", "population_female", "population_total", "housing_units", "housing_rooms"], "merged cells")


@test("layouts: things that must NOT be treated as stacked headers")
def _():
    rng = np.random.default_rng(6)
    body = [f"{i},Person {i},{int(rng.integers(1, 90))},{int(rng.integers(20, 60))}" for i in range(30)]
    d, log = load_text(os.path.basename(write_csv("neg1.csv", ["Prepared by,Fleet office,,", "id,name,score,age"] + body)))
    eq(list(d.columns), ["id", "name", "score", "age"], "metadata line above header")
    d = load(write_csv("neg2.csv", ["id,name,score,age"] + body))
    eq(list(d.columns), ["id", "name", "score", "age"], "plain table")
    lines = ["item,weight,price", ",kg,KES"] + [f"I{i},{int(rng.integers(1, 90))},{int(rng.integers(100, 900))}" for i in range(30)]
    d = load(write_csv("neg3.csv", lines))
    eq(list(d.columns), ["item", "weight_kg", "price_kes"], "units row under the header")
    eq(len(d), 30, "units row is not data")


@test("layouts: subtotal rows (top-down and bottom-up) and sideways month/year columns")
def _():
    rng = np.random.default_rng(11)
    rows, parents = [], []
    for c in range(1, 8):
        kids = [(f"County {c} / Sub {s}", int(rng.integers(2000, 60000)), int(rng.integers(2000, 60000)), int(rng.integers(500, 9000)))
                for s in range(1, int(rng.integers(3, 8)))]
        parents.append(len(rows))
        rows.append((f"County {c}", sum(k[1] for k in kids), sum(k[2] for k in kids), sum(k[3] for k in kids)))
        rows += kids
    path = os.path.join(HOME, "hier.csv")
    pd.DataFrame(rows, columns=["area", "male", "female", "households"]).to_csv(path, index=False)
    d = load(path)
    eq(J._subtotal_rows(d), parents, "top-down subtotal rows")
    n0 = len(J.S.df)
    quiet(J.dropsubtotals); eq(len(J.S.df), n0 - len(parents), "rows after dropsubtotals")
    quiet(J.undo); eq(len(J.S.df), n0, "undo restores")
    eq(len(J._subtotal_rows(pd.DataFrame(rng.integers(50, 5000, (2000, 5)), columns=list("abcde")))), 0, "random counts")
    eq(len(J._subtotal_rows(pd.DataFrame({"a": np.cumsum(rng.integers(50, 500, 300)), "b": np.cumsum(rng.integers(50, 500, 300))}))), 0, "running totals")

    mon = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    w = pd.DataFrame({"product": [f"P{i}" for i in range(15)]})
    for m in mon:
        w[m] = rng.integers(100, 900, 15)
    path = os.path.join(HOME, "wide_m.csv"); w.to_csv(path, index=False)
    d = load(path)
    eq(J._wide_columns(d)[0], "month", "month layout")
    quiet(J.unpivot)
    eq((len(J.S.df), list(J.S.df.columns)), (180, ["product", "month", "value"]), "unpivoted shape")
    quiet(J.undo)
    y = pd.DataFrame({"country": [f"C{i}" for i in range(20)]})
    for yr in range(2018, 2024):
        y[str(yr)] = rng.integers(100, 9000, 20)
    path = os.path.join(HOME, "wide_y.csv"); y.to_csv(path, index=False)
    load(path); quiet(J.unpivot)
    eq(sorted(J.S.df.year.unique().tolist()), list(range(2018, 2024)), "years as numbers")
    for f in ["messy_trips.csv", "messy_farm.csv", "messy_sales.csv", "sacco_loans.csv", "clean_sales.xlsx", "fraud_xor.csv"]:
        d = load(f, clean=f.startswith("messy"))
        assert J._wide_columns(d) is None and J._subtotal_rows(d) == [], f"false layout alarm on {f}"


# ======================================================================= CLEANING GUARDS
@test("guards: units, footers and look-alike categories")
def _():
    rng = np.random.default_rng(3)
    n = 100
    vals = [str(int(rng.integers(2, 9))) for _ in range(n)]
    for i in range(0, 30, 2):
        vals[i] = f"{rng.integers(2, 9)} kg"
    for i in range(1, 30, 2):
        vals[i] = f"{rng.integers(100, 900)} g"
    p = os.path.join(HOME, "mixed.csv")
    pd.DataFrame({"item": [f"I{i}" for i in range(n)], "weight": vals, "price": rng.integers(100, 900, n)}).to_csv(p, index=False)
    d = load(p)
    assert not pd.api.types.is_numeric_dtype(d.weight), "kg and g in one column must not be silently merged"
    vals2 = [str(int(rng.integers(2, 9))) for _ in range(n)]
    for i in range(30):
        vals2[i] = f"{rng.integers(2, 9)} {rng.choice(['kg', 'kgs', 'kilos'])}"
    p = os.path.join(HOME, "same_units.csv")
    pd.DataFrame({"item": [f"I{i}" for i in range(n)], "weight": vals2}).to_csv(p, index=False)
    d = load(p)
    assert pd.api.types.is_numeric_dtype(d.weight) and int(d.weight.isna().sum()) == 0, "kg/kgs/kilos is one unit"

    rows = [{"id": f"A-{i:03d}", "name": f"Person {i}", "city": rng.choice(["Nairobi", "Kisumu"]), "score": int(rng.integers(1, 9))} for i in range(40)]
    rows += [{"id": "A-999", "name": "", "city": "", "score": ""}, {"id": "", "name": "John Kamau", "city": "", "score": ""}]
    p = os.path.join(HOME, "legit_tail.csv"); pd.DataFrame(rows).to_csv(p, index=False)
    eq(len(load(p)), 42, "legitimate sparse last rows must be kept")
    rows = [{"id": i, "ref": f"R{i}", "city": rng.choice(["Nairobi", "Kisumu"]), "score": int(rng.integers(1, 9))} for i in range(30)]
    rows.append({"id": "Source: internal report", "ref": "", "city": "", "score": ""})
    p = os.path.join(HOME, "real_footer.csv"); pd.DataFrame(rows).to_csv(p, index=False)
    eq(len(load(p)), 30, "a sentence-like footer line must be dropped")

    def fix(a, na, b, nb):
        m, _ = J.text_fix_map(pd.Series([a] * na + [b] * nb + ["Other"] * 100))
        return m
    for a, b in [("Active", "Inactive"), ("Paid", "Unpaid"), ("Male", "Female"), ("Grade A", "Grade B"),
                 ("Level 1", "Level 2"), ("Approved", "Unapproved"), ("Complete", "Incomplete"), ("Qualified", "Disqualified")]:
        assert not fix(a, 460, b, 40), f"{b!r} must not be merged into {a!r}"
    assert fix("Completed", 500, "Complete", 36), "a frequent one-letter variant should merge"
    assert fix("Mombasa", 500, "Mombassa", 36), "a frequent typo should merge"
    assert not fix("Sales", 300, "Sale", 300), "two equally common look-alike categories must stay separate"


# ======================================================================= REAL PUBLIC FILES (found bugs the synthetic files never showed)
@test("real files: coffee ratings (ranges and codes must not be fused into fake numbers)")
def _():
    d, log = load_text("coffee_ratings.csv")
    eq(len(d), 1339, "rows")
    assert d.harvest_year.dropna().between(1990, 2030).all(), "harvest_year contains fused numbers such as 20092010"
    assert (d.in_country_partner == "Specialty Coffee Association of Indonesia").any(), "a longer organisation name was merged into a shorter one"
    assert "mixed units" in log, "altitude mixes feet and metres and must be left alone"


@test("real files: Nobel winners ('UK' is not 'Ukraine'), Titanic (ticket codes stay text)")
def _():
    d = load("nobel_winners.csv")
    eq(len(d), 969, "rows")
    assert int((d.birth_country == "UK").sum()) >= 50, "UK-born laureates were merged into another country"
    assert int((d.birth_country == "Ukraine").sum()) <= 20, "Ukraine absorbed other countries"
    d = load("titanic.csv")
    assert not pd.api.types.is_numeric_dtype(d.ticket), "ticket codes like 'A/5 21171' must stay text"
    eq(d.shape, (891, 12), "titanic shape")


@test("real files: Kenya water points (month-first dates, no false ID or Total warnings)")
def _():
    d = load("kenya_water_points.csv")
    eq(len(d), 12153, "rows")
    raw = pd.read_csv(os.path.join(HOME, "kenya_water_points.csv"), usecols=["report_date"], dtype=str)["report_date"]
    m = raw.str.extract(r"^(\d{1,2})/(\d{1,2})/(\d{4})").astype(float)
    ok = (m[1] > 12) & m[0].notna()
    parsed = d.report_date
    assert (parsed[ok].dt.day == m[1][ok]).all(), "month-first dates were read day-first"
    amb = (m[0] <= 12) & (m[1] <= 12)
    assert (parsed[amb].dt.month == m[0][amb]).all(), "ambiguous dates must follow the column's month-first pattern"
    lines = J.quality_lines(d)
    assert not any("status_id" in l for l in lines), "a 2-value status_id is a category, not an ID"
    d = load("penguins_raw.csv"); eq(len(d), 344, "penguin rows")
    d = load("beer_awards.csv"); eq(len(d), 4970, "beer rows")
    assert set(d.state.dropna()) >= {"WA", "AK"}, "state codes should be upper-cased"


@test("guards: values that must never be fused, merged or flagged by mistake")
def _():
    for bad in ["4T/2010", "A/5 21171", "C.A. 24579", "PC 17599", "2009/2010", "1950-2200", "STON/O2. 3101282"]:
        assert np.isnan(J.salvage_num(bad)), f"{bad!r} must not be repaired into a number"
    for good, want in {"8,9f": 8.9, "9,.0": 9.0, "++8.7": 8.7, "4o8,035,783": 408035783.0, "12 pax": 12.0, "9.3L": 9.3, "approx 40": 40.0}.items():
        near(J.salvage_num(good), want, 1e-6, good)
    s = pd.Series(["Specialty Coffee Association"] * 300 + ["Specialty Coffee Association of Indonesia"] * 3 + ["Specialty Coffee Ass"] * 2 + ["Other"] * 50)
    m, _ = J.text_fix_map(s)
    assert "Specialty Coffee Association of Indonesia" not in m, "a longer, different name must not merge"
    assert "Specialty Coffee Ass" in m, "a truncated name may merge"
    s = pd.Series(["UK"] * 100 + ["Ukraine"] * 10 + ["France"] * 200)
    m, _ = J.text_fix_map(s)
    assert "UK" not in m, "'UK' is not an abbreviation of 'Ukraine'"
    d = pd.DataFrame({"track": [f"s{i}" for i in range(60)], "artist": ["Total"] * 2 + ["A"] * 58, "plays": range(100, 160)})
    assert not any("Total" in l for l in J.quality_lines(d)), "an artist called Total is not a summary row"


# ======================================================================= GUIDED CHARTS
J.open_image = lambda p: None                      # never pop up a browser or viewer during tests


def chart_text(req):
    _, out = quiet(J.chart, req)
    return out


@test("charts: what each column is (ID, number, category, date, yes/no, place) and what is left out")
def _():
    d = load("sacco_loans.csv", clean=False)
    r = J._column_roles(d)
    eq((r["loan_id"]["role"], r["member_id"]["role"]), ("id", "id"), "IDs")
    eq((r["status"]["role"], r["amount"]["role"], r["issue_date"]["role"]), ("category", "measure", "time"), "roles")
    assert "term_months" in J._chart_inputs(d)["dims"], "a number with a few whole values can be grouped by"
    d = load("kenya_water_points.csv")
    inp = J._chart_inputs(d)
    r = inp["roles"]
    eq((r["row_id"]["role"], r["status_id"]["role"], r["lat_deg"]["role"], r["lon_deg"]["role"]), ("id", "flag", "lat", "lon"), "kenya roles")
    assert inp["geo"] == ("lat_deg", "lon_deg") and "installer" not in inp["dims"], "a 99% empty column must not be offered"
    why = dict(J._why_skipped(d, inp))
    assert "ID" in why["row_id"] and "empty" in why["installer"], why


@test("charts: every number on a chart equals what pandas says")
def _():
    d = load("sacco_loans.csv", clean=False)
    sp = J.plan_bar(d, "loan_type", "amount", "mean")
    want = d.groupby("loan_type").amount.mean().sort_values(ascending=False)
    eq(sp["labels"], list(want.index), "order")
    for got, w in zip(sp["values"], want.values):
        near(got, w, 1e-6, "average amount")
    sp = J.plan_bar(d, "branch")
    eq(dict(zip(sp["labels"], [int(v) for v in sp["values"]])), d.branch.value_counts().to_dict(), "counts")
    sp = J.plan_bar(d, "branch", event=("status", "Defaulted"))
    want = ((d.status == "Defaulted").groupby(d.branch).mean() * 100).sort_values(ascending=False)
    eq(sp["labels"][0], "Kisumu", "highest default rate")
    near(sp["values"][0], want.iloc[0], 1e-6, "rate")
    sp = J.plan_time(d, "issue_date", None, "count")
    eq(int(sum(v for v in sp["values"] if v is not None)), len(d), "rows over time add up")
    assert len(sp["labels"]) <= J.MAX_POINTS, "too many time points to read"
    sp = J.plan_scatter(d, "amount", "repaid_to_date")
    near(sp["meta"]["r"], d.amount.corr(d.repaid_to_date), 1e-9, "correlation")


@test("charts: unreadable requests are made readable or refused with a reason")
def _():
    d = load("kenya_water_points.csv")
    sp = J.plan_bar(d, "status")                                       # 1,145 different spellings
    eq(len(sp["labels"]), J.MAX_BARS + 1, "top 10 plus Other")
    assert sp["labels"][-1].startswith("Other (") and any("distinct values" in n for n in sp["notes"])
    eq(int(sum(sp["values"])), int(d.status.notna().sum()), "Other keeps the total honest")
    sp = J.plan_time(d, "report_date")
    assert len(sp["labels"]) <= J.MAX_POINTS and "no overall trend" in sp["takeaway"], "do not compare two tiny edge years"
    sp = J.plan_map(d, "lat_deg", "lon_deg")
    eq(sp["meta"]["far"], 436, "points cut off from the main group")
    assert "ID" in chart_text("count by row_id") and "same value" in chart_text("count by country_name")
    assert "could not find a column" in chart_text("average nothing_here by status_id")
    assert "not a number" in chart_text("average water_source by status_id")
    d = load("sacco_loans.csv", clean=False)
    assert "could not find a column" in chart_text("average amount by flavour")
    assert "no latitude" in chart_text("map").lower(), "no map without coordinates"
    sp = J.plan_bar(d, "amount", "interest_rate", "mean")               # a continuous number used as a category
    assert any("bands" in n for n in sp["notes"]) and len(sp["labels"]) <= 8


@test("charts: plain-English requests are understood")
def _():
    P = J._parse_chart_request
    eq(P("average amount by branch")["kind"], "groups", "groups")
    p = P("total amount by branch top 5"); eq((p["agg"], p["top"], p["a"], p["b"]), ("sum", 5, "amount", "branch"), "agg and top")
    eq(P("amount over time")["kind"], "time", "time"); eq(P("rows by month")["grain"], "M", "grain")
    p = P("price vs rating"); eq((p["kind"], p["a"], p["b"]), ("scatter", "price", "rating"), "scatter")
    p = P("status = Defaulted by branch"); eq((p["kind"], p["a"], p["value"], p["b"]), ("rate", "status", "defaulted", "branch"), "rate")
    eq(P("count by status")["agg"], "count", "count")
    d = load("sacco_loans.csv", clean=False)
    out = chart_text("chart average amount by loan_type")              # a leading word 'chart' is ignored
    assert "Development" in out and "863,757" in out, out
    out = chart_text("status = Defaulted by branch"); assert "Kisumu" in out and "16.2%" in out, out


@test("charts: the key-metrics page and the pick-what-you-want page")
def _():
    d = load("kenya_water_points.csv")
    specs, inp = J._dashboard_specs(d)
    assert 1 <= len(specs) <= 6 and all(s["title"] for s in specs), "at most six charts, each with a title"
    _, out = quiet(J.dashboard, False)
    assert "KEY METRICS" in out and "Left out of the charts" in out
    assert os.path.getsize(os.path.join(J.OUT_DIR, "overview.png")) > 20000, "picture was not written"
    if J._plotly() is not None:
        page = os.path.join(J.OUT_DIR, "overview.html")
        html = open(page, encoding="utf-8").read()
        assert '<select id="type">' in html and "plotly.min.js" in html
        import itertools, re as _re
        for d_name in ["sacco_loans.csv", "clean_sales.xlsx", "coffee_ratings.csv"]:
            d = load(d_name, clean=d_name.startswith("coffee"))
            quiet(J.dashboard, False)
            html = open(page, encoding="utf-8").read()
            S_ = json.loads(_re.search(r"var SPECS = (.*?);\nvar UI", html, _re.S).group(1).replace("<\\/", "</"))
            U_ = json.loads(_re.search(r"var UI = (.*?);\nvar KPI", html, _re.S).group(1).replace("<\\/", "</"))
            for t in U_["_order"]:
                lists = [[o[0] for o in c["options"]] for c in U_[t]["controls"]]
                for combo in (itertools.product(*lists) if lists else [()]):
                    assert "|".join([t] + list(combo)) in S_, f"{d_name}: the page offers {t} {combo} but has no chart for it"
        node = shutil.which("node")
        if node:
            import subprocess
            r = subprocess.run([node, os.path.join(HERE, "page_test.js"), page], capture_output=True, text=True)
            res = json.loads(r.stdout)
            eq((res["error_count"], res["purged"]), (0, 0), "page script errors: " + str(res["errors"]))
        else:
            print("      (node is not installed: the page's JavaScript was not exercised)")


@test("charts: odd data never crashes (empty, one row, all empty, text only, 200 columns, huge values ...)")
def _():
    rng = np.random.default_rng(1)
    frames = {
        "empty": pd.DataFrame({"a": pd.Series([], dtype=float), "b": pd.Series([], dtype=object)}),
        "one row": pd.DataFrame({"a": [1.5], "b": ["x"], "d": pd.to_datetime(["2024-01-01"])}),
        "two rows": pd.DataFrame({"a": [1.5, 2.5], "b": ["x", "y"], "d": pd.to_datetime(["2024-01-01", "2024-02-01"])}),
        "all empty column": pd.DataFrame({"a": rng.normal(size=50), "b": [None] * 50, "c": rng.choice(list("xyz"), 50)}),
        "constants": pd.DataFrame({"a": [1] * 30, "b": ["k"] * 30}),
        "text only": pd.DataFrame({"name": [f"n{i % 7}" for i in range(80)], "city": rng.choice(["A", "B", "C"], 80)}),
        "dates only": pd.DataFrame({"d": pd.date_range("2024-01-01", periods=90, freq="D")}),
        "unique keys": pd.DataFrame({"k": [f"key{i}" for i in range(200)], "v": rng.normal(size=200)}),
        "200 columns": pd.DataFrame(rng.normal(size=(60, 200)), columns=[f"col{i}" for i in range(200)]),
        "long labels": pd.DataFrame({"cat": [("x" * 90 + str(i % 4)) for i in range(100)], "v": rng.normal(size=100)}),
        "huge values": pd.DataFrame({"g": rng.choice(list("ab"), 40), "v": [1e300] * 20 + [1.0] * 20}),
        "sparse dates": pd.DataFrame({"d": pd.to_datetime(["2020-01-05", None, "2023-07-01", "2023-07-02"] * 10), "v": rng.normal(size=40)}),
    }
    for name, df in frames.items():
        J.S.df = df.copy()
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                J.dashboard(False)
                J.chart("options")
                inp = J._chart_inputs(J.S.df)
                for r in J._example_requests(inp, 6) + ["map", "nothing_here", "count by a", "total v over time"]:
                    J.chart(r)
                J._explorer_specs(J.S.df, inp)
        except Exception as e:
            raise AssertionError(f"{name}: {type(e).__name__}: {e}")


@test("charts: if the new page ever fails, the old overview still appears")
def _():
    load("sacco_loans.csv", clean=False)
    real = J.dashboard
    J.dashboard = lambda show=True: (_ for _ in ()).throw(RuntimeError("boom"))
    try:
        _, out = quiet(J.overview, False)
    finally:
        J.dashboard = real
    assert "basic overview instead" in out and os.path.exists(os.path.join(J.OUT_DIR, "overview.png"))


# ======================================================================= RUN
def main():
    chosen = [t for t in TESTS if not (FAST and t[2])]
    print(f"Testing {os.path.abspath(JARVIS_PY)}")
    print(f"{len(chosen)} checks{' (fast mode: model-fitting checks skipped)' if FAST else ''}\n")
    passed, failed = 0, []
    t0 = time.time()
    for name, fn, _ in chosen:
        t1 = time.time()
        try:
            fn()
            passed += 1
            print(f"PASS  {name}  ({time.time() - t1:.1f}s)")
        except AssertionError as e:
            failed.append(name)
            print(f"FAIL  {name}\n      {e}")
        except Exception as e:
            failed.append(name)
            print(f"ERROR {name}\n      {type(e).__name__}: {e}")
            traceback.print_exc(limit=2)
        finally:
            J.chat = ORIGINAL_CHAT
    print(f"\n{passed} passed, {len(failed)} failed in {time.time() - t0:.0f}s")
    shutil.rmtree(HOME, ignore_errors=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
