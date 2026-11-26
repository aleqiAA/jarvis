# Jarvis Project Instructions
- `jarvis.py` is a ~4,700-line offline local data-analyst CLI/engine targeting 8GB RAM Windows machines.
- Follow all skills in `.claude/skills/`:
  1. `targeted-code-navigation.md` — never read whole large files; read 80-120 line slices.
  2. `windows-powershell-execution.md` — use PowerShell syntax, `$env:PYTHONIOENCODING="utf-8"`, and quoted paths.
  3. `safe-refactoring-test-gate.md` — minimal edits, run `python -u jarvis_tests/run_tests.py`, check `git diff`.
  4. `data-science-schema-first.md` — inspect schema first, vectorize operations, guard zero/empty edge cases.
  5. `pyinstaller-offline-packaging.md` — use `pathlib`/`tempfile`, lean bundles, and strict offline data privacy.
