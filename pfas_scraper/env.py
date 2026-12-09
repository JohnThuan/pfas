"""Small .env loader and credential preflight helpers.

The project should never print API keys. These helpers only report whether
required variables are present, and load local .env files that are gitignored.
"""
from __future__ import annotations

import os
from pathlib import Path


KEYS = (
    "ANTHROPIC_API_KEY",
    "ELSEVIER_API_KEY",
    "ELSEVIER_INSTTOKEN",
    "PFAS_CONTACT_EMAIL",
    "OPENALEX_API_KEY",
)


def load_dotenv(path: str | Path = ".env") -> list[str]:
    """Load KEY=VALUE lines from a local .env file without overriding the shell."""
    p = Path(path)
    if not p.exists():
        return []
    loaded: list[str] = []
    for raw in p.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value
            loaded.append(key)
    return loaded


def preflight_status() -> dict[str, bool]:
    return {key: bool(os.environ.get(key)) for key in KEYS}
