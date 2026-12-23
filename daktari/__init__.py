"""Daktari: ICD-11 codes from clinic notes. Loads a local .env, if any, before anything reads it."""
import os
from pathlib import Path

_env = Path(__file__).resolve().parent.parent / ".env"
if _env.is_file():
    for _line in _env.read_text(encoding="utf-8").splitlines():
        _k, _eq, _v = _line.partition("=")
        if _eq and not _k.lstrip().startswith("#") and _v.strip():
            os.environ.setdefault(_k.strip(), _v.strip().strip("\"'"))
