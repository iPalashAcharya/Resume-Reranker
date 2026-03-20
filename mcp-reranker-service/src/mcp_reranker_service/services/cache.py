from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from typing import Any


@dataclass
class InMemoryCache:
    _store: dict[str, tuple[float, Any]] = field(default_factory=dict)

    def get(self, key: str) -> Any | None:
        value = self._store.get(key)
        if not value:
            return None
        expires_at, payload = value
        if time.time() > expires_at:
            del self._store[key]
            return None
        return payload

    def put(self, key: str, payload: Any, ttl_seconds: int) -> None:
        self._store[key] = (time.time() + ttl_seconds, payload)


def hash_payload(payload: dict) -> str:
    raw = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()
