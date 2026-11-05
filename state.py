"""Jarvis global state and config."""
import os
import pandas as pd
from dataclasses import dataclass, field
from typing import List, Optional

BASE_DIR = os.environ.get("JARVIS_HOME", "C:\\Jarvis")
EXTRA_ROOTS = [p for p in os.environ.get("JARVIS_EXTRA_ROOTS", "").split(os.pathsep) if p]
OUT_DIR = os.path.join(BASE_DIR, "output")
OLLAMA = "http://localhost:11434/api/chat"
CODE_MODEL = "qwen2.5-coder:3b"
TALK_MODEL = CODE_MODEL
TEXT_EXTS = (".md", ".txt", ".log")
ENCODINGS = ("utf-8-sig", "utf-8", "cp1252", "latin-1")


@dataclass
class JarvisState:
    """Everything Jarvis remembers between commands."""
    df: Optional[pd.DataFrame] = None
    last: Optional[pd.DataFrame] = None
    history: List[pd.DataFrame] = field(default_factory=list)
    skip_rows: Optional[int] = None
    sheet_name: Optional[str] = None
    chart_mode: str = "both"


S = JarvisState()
