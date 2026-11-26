---
name: windows-powershell-execution
description: Run commands using Windows-compatible PowerShell syntax and UTF-8 encoding.
---
# Windows PowerShell Execution
- Always set UTF-8 encoding with `$env:PYTHONIOENCODING = "utf-8"` (never bash `VAR=val cmd` syntax).
- Always quote Windows paths or use forward slashes (`C:/Jarvis/...`).
- Run Python unbuffered (`python -u`) so output appears immediately.
- When testing, run a single targeted test first before running the full `jarvis_tests/run_tests.py` suite.
