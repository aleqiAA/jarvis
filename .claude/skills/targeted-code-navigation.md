---
name: targeted-code-navigation
description: Read large Python files in small slices to save tokens and prevent rate limits.
---
# Targeted Code Navigation
- Never read more than 150 lines of `jarvis.py` at once.
- Search for function or class definitions first (`rg -n "def |class " jarvis.py` or `Select-String`).
- Read only 80-120 lines around the target symbol before editing.
- Use `git diff` to verify changes instead of re-reading the entire file.
