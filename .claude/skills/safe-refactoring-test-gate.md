---
name: safe-refactoring-test-gate
description: Enforce git checkpoints, minimal patches, and full test verification on every edit.
---
# Safe Refactoring & Test Gate
- Before editing `jarvis.py`, check `git status` and create a clean checkpoint if needed.
- Make minimal, surgical edits without altering unrelated functions.
- Run `python -u jarvis_tests/run_tests.py` after changes and verify all 23 tests pass.
- Inspect `git diff` before finishing to ensure zero unintended edits.
