---
name: pyinstaller-offline-packaging
description: Keep Jarvis cross-platform, lightweight, and safe for 8GB RAM / CPU-only Windows builds.
---
# PyInstaller & Offline Packaging
- Never hardcode Linux paths like `/tmp`; always use `tempfile` or `pathlib.Path`.
- Resolve bundled assets via `sys._MEIPASS` when frozen with PyInstaller.
- Keep `.exe` dependencies lean (avoid heavy packages like Streamlit or ydata-profiling unless explicitly requested).
- Respect the 8GB RAM / no-GPU target and preserve offline privacy (never send raw dataset rows to external APIs).
