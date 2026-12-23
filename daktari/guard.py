"""Quotas for a public site with one shared, free AI key.

Counters live in Upstash Redis when its two variables are set, so every serverless instance
sees the same numbers. Without it they live in memory: each instance counts alone and a
restart forgets, so the limits are approximate. Either way the key itself sits on Groq's free
plan, where the worst case is a refusal, not a bill.
"""
from __future__ import annotations

import hashlib
import os
import secrets
import threading
import time

import httpx


def _env(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name) or default)
    except ValueError:
        return default


REQ_PER_MIN = _env("LIMIT_REQUESTS_PER_MINUTE", 20)   # any request, per visitor
AI_PER_MIN = _env("LIMIT_AI_PER_MINUTE", 2)           # AI notes, per visitor
AI_PER_DAY = _env("LIMIT_AI_PER_DAY", 10)             # AI notes, per visitor
AI_GLOBAL_DAY = _env("LIMIT_AI_GLOBAL_PER_DAY", 95)   # AI requests, everyone together


class Counter:
    def __init__(self):
        self.url = (os.environ.get("KV_REST_API_URL") or os.environ.get("UPSTASH_REDIS_REST_URL") or "").rstrip("/")
        self.token = os.environ.get("KV_REST_API_TOKEN") or os.environ.get("UPSTASH_REDIS_REST_TOKEN") or ""
        self.shared = bool(self.url and self.token)
        self._http = httpx.Client(timeout=2) if self.shared else None
        self._mem: dict[str, tuple[int, float]] = {}
        self._lock = threading.Lock()

    def hit(self, key: str, window_s: int) -> int:
        """Count one event and return the total in the current window."""
        k = f"daktari:{key}:{int(time.time() // window_s)}"
        if self.shared:
            try:
                r = self._http.post(f"{self.url}/pipeline", headers={"Authorization": f"Bearer {self.token}"},
                                    json=[["INCR", k], ["EXPIRE", k, window_s]])
                r.raise_for_status()
                return int(r.json()[0]["result"])
            except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError):
                pass  # count locally rather than fail open
        with self._lock:
            now = time.time()
            if len(self._mem) > 20_000:
                self._mem = {a: b for a, b in self._mem.items() if b[1] > now}
            n = self._mem.get(k, (0, 0))[0] + 1
            self._mem[k] = (n, now + window_s)
            return n


class Guard:
    def __init__(self, counter: Counter | None = None):
        self.c = counter or Counter()
        # Visitors are counted by a salted hash; the address itself is never stored.
        self.salt = os.environ.get("IP_SALT") or (self.c.token or secrets.token_hex(16))

    def visitor(self, ip: str) -> str:
        return hashlib.sha256(f"{self.salt}|{ip}".encode()).hexdigest()[:20]

    def request_ok(self, who: str) -> bool:
        return self.c.hit(f"req:{who}", 60) <= REQ_PER_MIN

    def ai_block(self, who: str) -> str | None:
        """Why this visitor cannot use the AI now, or None."""
        if self.c.hit(f"aim:{who}", 60) > AI_PER_MIN:
            return "You are using the AI quickly. Wait a minute for the next AI answer."
        if self.c.hit(f"aid:{who}", 86400) > AI_PER_DAY:
            return f"You have used your {AI_PER_DAY} AI notes for today."
        return None

    def ai_global_ok(self) -> bool:
        return self.c.hit("aig", 86400) <= AI_GLOBAL_DAY
