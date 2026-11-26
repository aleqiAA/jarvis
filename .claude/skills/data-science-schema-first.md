---
name: data-science-schema-first
description: Inspect dataset schemas first and write vectorized, edge-case-safe pandas/DuckDB code.
---
# Data Science & Schema-First Rules
- Always inspect column names, dtypes, row count, and 3 sample rows before writing transformations.
- Prefer vectorized pandas/NumPy operations or DuckDB SQL over row-by-row Python loops.
- Guard against empty DataFrames, division by zero (`np.where`), missing values, and mixed date formats.
