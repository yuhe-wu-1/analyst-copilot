"""HTTP plumbing for SEC access: rate limiting, disk cache, daily snapshots, retries.

Two kinds of SEC resources behave differently:
  * Archive documents (filings, exhibits) never change once filed -> cache forever.
  * API endpoints (submissions, companyfacts) change as new filings arrive -> cache with a TTL,
    and optionally freeze a dated copy into archive/ so any past run can be reproduced exactly.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from copilot import config


class RateLimiter:
    """Spaces requests at least 1/max_per_second apart. Thread-safe."""

    def __init__(self, max_per_second: float):
        if max_per_second <= 0:
            raise ValueError("max_per_second must be positive")
        self.min_interval = 1.0 / max_per_second
        self._lock = threading.Lock()
        self._next_allowed = 0.0

    def wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            if now < self._next_allowed:
                time.sleep(self._next_allowed - now)
                now = time.monotonic()
            self._next_allowed = now + self.min_interval


class DiskCache:
    """Stores response bodies on disk keyed by a hash of the URL."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _paths(self, key: str) -> tuple[Path, Path]:
        h = hashlib.sha256(key.encode()).hexdigest()
        folder = self.root / h[:2]
        return folder / f"{h}.body", folder / f"{h}.meta.json"

    def get(self, key: str, ttl_seconds: float | None = None) -> bytes | None:
        body, meta = self._paths(key)
        if not (body.exists() and meta.exists()):
            return None
        if ttl_seconds is not None:
            fetched = datetime.fromisoformat(json.loads(meta.read_text())["fetched_at"])
            age = (datetime.now(timezone.utc) - fetched).total_seconds()
            if age > ttl_seconds:
                return None
        return body.read_bytes()

    def put(self, key: str, data: bytes) -> None:
        body, meta = self._paths(key)
        body.parent.mkdir(parents=True, exist_ok=True)
        tmp = body.with_suffix(".tmp")
        tmp.write_bytes(data)
        tmp.replace(body)  # atomic, so a crash never leaves a half-written body
        meta.write_text(json.dumps({
            "key": key,
            "fetched_at": datetime.now(timezone.utc).isoformat(),
            "bytes": len(data),
        }))


class SecClient:
    """Polite SEC client: descriptive User-Agent, rate limit, retries, cache, snapshots."""

    def __init__(
        self,
        user_agent: str | None = None,
        max_rps: float | None = None,
        cache: DiskCache | None = None,
        snapshot_dir: Path | None = None,
        session: requests.Session | None = None,
    ):
        self.limiter = RateLimiter(max_rps or config.SEC_MAX_RPS)
        self.cache = cache or DiskCache(config.CACHE_DIR)
        self.snapshot_dir = Path(snapshot_dir or config.SNAPSHOT_DIR)
        self.session = session or requests.Session()
        retry = Retry(
            total=5,
            backoff_factor=1.0,  # 1s, 2s, 4s, ...
            status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods=("GET",),
        )
        self.session.mount("https://", HTTPAdapter(max_retries=retry))
        self.session.headers.update({
            "User-Agent": user_agent or config.sec_user_agent(),
            "Accept-Encoding": "gzip, deflate",
        })

    def get_bytes(self, url: str, ttl_seconds: float | None = None, snapshot: bool = False) -> bytes:
        cached = self.cache.get(url, ttl_seconds)
        if cached is not None:
            return cached
        self.limiter.wait()
        resp = self.session.get(url, timeout=30)
        resp.raise_for_status()
        data = resp.content
        self.cache.put(url, data)
        if snapshot:
            self._snapshot(url, data)
        return data

    def get_json(self, url: str, ttl_seconds: float | None = None, snapshot: bool = False) -> dict:
        return json.loads(self.get_bytes(url, ttl_seconds=ttl_seconds, snapshot=snapshot))

    def get_text(self, url: str, ttl_seconds: float | None = None) -> str:
        return self.get_bytes(url, ttl_seconds=ttl_seconds).decode("utf-8", errors="replace")

    def _snapshot(self, url: str, data: bytes) -> None:
        """Freeze one copy per URL per UTC day. Never overwritten, so history is reproducible."""
        day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        folder = self.snapshot_dir / day
        folder.mkdir(parents=True, exist_ok=True)
        name = hashlib.sha256(url.encode()).hexdigest()[:20] + ".gz"
        path = folder / name
        if path.exists():
            return
        with gzip.open(path, "wb") as f:
            f.write(data)
        with open(folder / "index.jsonl", "a") as idx:
            idx.write(json.dumps({"url": url, "file": name, "bytes": len(data)}) + "\n")
