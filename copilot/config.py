"""Central configuration. Values come from environment variables so nothing personal is hard-coded."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ENV_FILE = ROOT / ".env"
LOADED_FROM_FILE: set[str] = set()


def load_env_file(path: Path, override: bool = True) -> set[str]:
    """Read KEY=VALUE lines from a .env file into the environment.

    Values in the file win over anything already set in the terminal (override=True), so a
    stale or mistyped `export` can't silently shadow the key you saved in the file.
    """
    loaded = set()
    if not path.exists():
        return loaded
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip().removeprefix("export ").strip()
        value = value.strip().strip('"').strip("'").strip()
        if not value or value.endswith("..."):  # skip blanks and the placeholders in .env.example
            continue
        if override or key not in os.environ:
            os.environ[key] = value
            loaded.add(key)
    return loaded


LOADED_FROM_FILE = load_env_file(ENV_FILE)

STORE_DIR = Path(os.getenv("COPILOT_STORE", str(ROOT / "store")))
CACHE_DIR = STORE_DIR / "cache"        # raw HTTP responses, keyed by URL hash
SNAPSHOT_DIR = STORE_DIR / "archive"   # frozen daily copies of endpoints that change
DB_PATH = STORE_DIR / "copilot.duckdb"

SEC_MAX_RPS = float(os.getenv("SEC_MAX_RPS", "8"))
EASTERN = "America/New_York"


def sec_user_agent() -> str:
    ua = os.getenv("SEC_USER_AGENT", "").strip().strip('"')
    if not ua or "@" not in ua:
        raise RuntimeError(
            "Set SEC_USER_AGENT to 'Your Name your.email@domain' in the .env file. "
            "The SEC blocks requests without a contact email."
        )
    return ua


def describe_key(name: str) -> str:
    """Safe description of a secret for error messages: source, length, prefix. Never the key."""
    v = os.getenv(name, "")
    source = ".env file" if name in LOADED_FROM_FILE else "terminal environment"
    return f"{name} from the {source}: {len(v)} characters, starts with {v[:10]!r}"
