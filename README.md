# Jarvis: an offline assistant for messy business data

Jarvis cleans messy CSV and Excel files and answers questions about them, entirely on your own
computer. It was built and used on an 8 GB laptop with no usable GPU, so it is careful with memory and
never needs the internet.

**Status: research prototype (v3.3).** It was developed as the base for a final-year data science
project. Read its cleaning log before trusting a result, and do not use it on a client's files until the
planned review step exists (see Roadmap).

## What it does

- **Cleans messy files and lists every change.** Junk lines above the header, repeated headers, footer and
  `TOTAL` rows, mixed date formats (day-first or month-first is decided from the data), numbers with units
  or currency (`KES 1,950`, `1950/=`, `42,5 km`, `14 pax`), placeholders (`-1`, `99`, `N/A`), spelling
  variants (`nairobi`, `NAIROBI`, `Nairobbi`), duplicates, two-row headers and stray subtotal rows.
  It refuses to guess when a guess would corrupt data: `2009/2010` and `A/5 21171` are not numbers, and
  `5 kg` next to `200 g` is left alone.
- **Answers plain-English questions and shows how.** Rules answer common patterns exactly (filters with
  and/or, group averages, rates, distinct counts, comparisons, and conditions such as `average amount for
  branches with at least 300 loans` or `... per branch where status is Paid`, which are applied first and
  listed with the groups left out). A rule that has not understood the whole sentence steps aside instead of
  quietly dropping words. A small local model through
  [Ollama](https://ollama.com) handles the rest and prints the code it ran. Impossible answers (a table
  of NaN, a negative count) are rejected and retried.
- **Finds unusual rows in context.** Each row is compared with the others in its own group: a 410,000
  laptop is odd, a 60,000 laptop among laptops is not. Every result says why.
- **Draws only charts a person can read.** A key-metrics page with one sentence per chart, and
  `chart ...` where you choose what to see inside guard rails (no IDs, no mostly-empty columns, at most
  10 bars and 40 time points).
- **Predicts, clusters and forecasts honestly.** Models are cross-validated against a blind guess, and a
  warning appears when a straight-line model fails where a flexible one succeeds (the XOR situation).
- **Handles files too big for memory.** A large CSV is sampled automatically and every answer is marked as
  sample-based. `fullsql` runs exact SQL on the whole file without loading it.

## Install

```
pip install .              # core
pip install ".[all]"       # plus interactive charts, SQL on the whole file, memory detection
```

For plain-English questions beyond the built-in rules, install Ollama and pull a model:

```
ollama pull qwen2.5-coder:3b
```

Everything else works without Ollama. Jarvis only reads and writes inside its working folder
(`--home FOLDER`, or the `JARVIS_HOME` variable; default `C:\Jarvis` on Windows, `~/Jarvis` elsewhere).

```
jarvis                      # start
jarvis sales.csv            # start and load a file from the working folder
jarvis --version
```

## A short session (real output)

```
Jarvis >> dclean messy_trips.csv
🧼 Cleaned: 730 rows in, 720 out, 14 columns.
   • Header found on row 4 (3 junk rows above it skipped)
   • Dropped 4 repeated header row(s) inside the data
   • Dropped 1 footer/note line(s) at the bottom (e.g. 'Prepared by: Fleet office')
   • Removed 1 'Total' summary row(s) that would double-count
   • 'distance_km': repaired 46 damaged number(s), e.g. '33.3 km' -> 33.3, '25,7 km' -> 25.7; unit words removed: km
   • 'fare_collected': repaired 9 damaged number(s), e.g. '1120/=' -> 1120, '4020/=' -> 4020
   • 'departure_time': standardised clock times to HH:MM (kept as times, not dates)
   • 'vehicle_type': merged '14 seater', '14 Seater', '14seater', '14-SEATER' -> '14-seater'

Jarvis >> anomaly 3
🚨 3 most unusual rows (of 1,800); judged on: quantity, unit_price, discount, revenue, delivery_days
   each row is compared with others in its own group: unit_price by product; discount by customer_segment
  #1 INV-01123  (unusualness 1.00)
      - unit_price = 1,650 is 9.1x the usual 182 for product = Rice (fewer than 0.1% of rows come close)
  #2 INV-00509  (unusualness 1.00)
      - discount = 0.55 is 11.0x the usual 0.05 for customer_segment = Retail (only 0.1% of rows come close)

Jarvis >> chart count by water_source top 5
Rows per water_source
  Protected Spring is the largest water_source: 22% of rows (2,501).
  note: 672 rows have no water_source and are left out.
```

## Commands

| Group | Commands |
|---|---|
| Load and clean | `load`, `dclean`, `autoclean`, `sheet`, `skip`, `undo`, `save` |
| Understand | `profile`, `quality`, `insights`, `report` |
| Models | `predict <column>`, `cluster [k]`, `anomaly [n]`, `forecast <num> by <date>` |
| Charts | `dashboard`, `chart options`, `chart <request>`, `explore`, `charts [interactive\|png\|both]` |
| Questions | plain English, `sql <query>` (loaded data), `fullsql <query>` (whole file on disk), `qlog` (how your questions were answered, and which failed) |
| Edit | `fill`, `dropna`, `drop`, `dropsubtotals`, `unpivot`, `apply` |

Type `help` inside Jarvis for the full list with examples.

## How it earns trust

- Every model-written answer prints the code that produced it, and answers are checked for impossible results.
- Generated code is screened (no imports, files or system calls) and runs in a restricted sandbox.
- Cleaning is rule-based and deterministic, never a model's guess, and every change is logged. `undo` restores the data.
- Nothing leaves the machine. The local model sees only column names and three sample rows.
- Errors are shown in plain language, with the technical details saved to `output/jarvis_errors.log`.
- Questions are logged locally (`output/question_log.jsonl`: the question, rule/model/failed, time) so failures can be studied;
  set `JARVIS_NO_LOG=1` to switch it off.

## Testing

```
python tests/run_tests.py           # about 2 minutes; --fast skips the slow model-fitting check
```

36 automated checks: synthetic messy files with answer keys, real public datasets (seven are included, among them a
Kenyan water-point file), negative controls (values that must *not* be merged, fused or flagged), group-aware
anomaly detection with eight planted oddities, big-file sampling, charts (every drop-down choice is
exercised in Node.js when it is installed) and the command line. The suite also confirms it fails on
older versions of the code that lack each feature.

## Measured limits

- **Memory:** loading peaks at about 16 times the file size. Above roughly 150 MB on an 8 GB machine a CSV is
  sampled; Excel and JSON files that large are refused with advice to save as CSV.
- **Speed:** roughly 60,000 to 130,000 cells per second to load and clean on a development machine (a
  100,000-row, 10-column file takes about 10 to 15 seconds); expect several times slower on a modest laptop.
- **The 3B model** is reliable on single-step questions. On multi-step ones (derived columns, rates per
  group) it failed until rules and a derived-column step were added, so unfamiliar question shapes can
  still go wrong. The printed code is how you catch it.
- **Cleaning cannot fix meaning.** Wrong-but-plausible values, mixed currencies and ambiguous dates need a person.
- **Not handled yet:** scanned PDFs and PDF tables, personal-data detection, free-text columns with
  hundreds of spellings, and files of millions of rows beyond the sample.

## Roadmap

1. A review step: propose risky fixes (spelling merges, outlier handling) and learn from approvals.
2. Normalise free-text columns through that review step.
3. Test the local model's answers on a benchmark of real files.
4. Personal-data detection and masking before export.
5. A single-file Windows executable.

## Data and licences

The real files used in testing come from public repositories (TidyTuesday, FiveThirtyEight and others);
check each project's licence before reuse. This project's own licence has not been chosen yet.
