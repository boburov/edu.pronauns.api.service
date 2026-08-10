"""API key enforcement, tiering and usage accounting — the *data plane*.

The service itself decides whether a request may run. The admin panel
(`admin_server`, the *control plane*) only owns the facts: who holds which
key, on which tier, until when. This split matters:

  * every `/assess` would otherwise pay a network round-trip to the panel,
    which is more latency than the phoneme model spends on short clips;
  * if the panel goes down, a service that asked it per-request would go
    down with it.

So keys are fetched once per minute per key and cached. If the panel becomes
unreachable, cached keys keep working for `AUTH_STALE_GRACE` (30 min by
default) and are then refused — long enough to ride out a restart, short
enough that an expired subscription cannot run for free indefinitely.

What a tier actually buys
-------------------------
Inference cost is fixed: ~100 ms of CPU per word, and one box saturates at
~22 req/s. No amount of billing makes a single request faster. What a higher
tier buys is *throughput and position in the queue*:

    tier    slots  req/min  priority
    basic     1       60        3
    pro       2      120        2
    max       4      240        1

Under load a `max` key drains a burst roughly 4x faster than a `basic` one,
because it holds 4 of the box's parallel slots and is served first whenever
one frees up. On an idle box every tier answers in the same ~100 ms — that
is deliberate; throttling a paying customer for show wastes a slot that
someone else could use.

Disabled by default: without `CONTROL_PLANE_URL` and `API_GATEWAY_SECRET`
the whole module short-circuits and the service behaves exactly as it did
before keys existed (useful for local work and `bench_pipeline.py`).
"""

from __future__ import annotations

import asyncio
import heapq
import itertools
import logging
import os
import re
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional

logger = logging.getLogger("pronunciation.gateway")

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #

CONTROL_PLANE_URL = os.environ.get("CONTROL_PLANE_URL", "").rstrip("/")
GATEWAY_SECRET = os.environ.get("API_GATEWAY_SECRET", "")

# How long an authorization answer stays fresh. One minute is the delay an
# admin sees between changing a tier in the panel and it taking effect.
AUTH_CACHE_TTL = float(os.environ.get("AUTH_CACHE_TTL", 60))
# How long a *stale* answer may still be honoured while the control plane is
# unreachable. Past this, requests are refused with 503.
AUTH_STALE_GRACE = float(os.environ.get("AUTH_STALE_GRACE", 1800))
CONTROL_PLANE_TIMEOUT = float(os.environ.get("CONTROL_PLANE_TIMEOUT", 5))

# Usage is counted locally and shipped as deltas, not per-request writes.
USAGE_FLUSH_S = float(os.environ.get("USAGE_FLUSH_S", 15))
# Rows held when the control plane is down. Each row is one (subscription,
# day, endpoint) triple, so this only fills up during a very long outage.
USAGE_BUFFER_MAX = int(os.environ.get("USAGE_BUFFER_MAX", 5000))
# The control plane rejects batches larger than this.
USAGE_BATCH_MAX = 500

# Bounded so probing random keys cannot grow the process's memory.
KEY_CACHE_MAX = int(os.environ.get("KEY_CACHE_MAX", 5000))

API_KEY_HEADER = "x-api-key"
# Mirrors the control plane's key format. Checking it here means malformed
# keys — the bulk of any probe traffic — never reach the network.
KEY_RE = re.compile(r"^pk_[0-9a-f]{8}\.[A-Za-z0-9_-]{20,}$")

#: True when key checking is configured. Everything below no-ops otherwise.
ENFORCED = bool(CONTROL_PLANE_URL and GATEWAY_SECRET)

# Priority used when enforcement is off, so the gate still orders fairly.
_UNMETERED_PRIORITY = 5


# --------------------------------------------------------------------------- #
# Errors
# --------------------------------------------------------------------------- #

class GatewayError(Exception):
    """An authorization/limit refusal — becomes a clean JSON error response.

    Mirrors `AssessmentError` in app.py (message/status_code/code) and adds
    response headers, which `429` needs for `Retry-After`.
    """

    def __init__(
        self,
        message: str,
        status_code: int = 401,
        code: str = "error",
        headers: Optional[dict[str, str]] = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.code = code
        self.headers = headers or {}


# Control-plane refusal reason -> (HTTP status, client-facing message).
#
# 402 for an expired subscription is the one that matters: it separates
# "you have not paid" from "your key is wrong" (401) and from "we turned you
# off" (403), so a client can react correctly without parsing prose.
_DENY_RESPONSES: dict[str, tuple[int, str]] = {
    "invalid_api_key": (401, "Invalid API key."),
    "key_revoked": (401, "This API key has been revoked."),
    "service_disabled": (503, "This service is currently disabled."),
    "consumer_disabled": (403, "This account is disabled."),
    "subscription_suspended": (403, "Subscription suspended. Contact support."),
    "subscription_canceled": (402, "Subscription canceled."),
    "subscription_expired": (402, "Subscription expired. Renew to continue."),
}


# --------------------------------------------------------------------------- #
# Records
# --------------------------------------------------------------------------- #

@dataclass
class Tier:
    key: str = "unmetered"
    name: str = "Unmetered"
    concurrency: int = 1
    rate_limit_rpm: int = 60
    priority: int = _UNMETERED_PRIORITY
    monthly_quota: int = -1


@dataclass
class KeyRecord:
    """One cached authorization answer."""

    allowed: bool
    reason: Optional[str] = None
    subscription_id: Optional[str] = None
    consumer_label: Optional[str] = None
    tier: Tier = field(default_factory=Tier)
    #: Successful calls the control plane had already counted this period.
    quota_used: int = 0
    #: Successful calls counted here since this record was fetched. Resets
    #: naturally on refresh, because a refresh replaces the whole record.
    local_ok: int = 0
    expires_at: Optional[str] = None
    period_start: Optional[str] = None
    #: `time.monotonic()` — wall clock would break on an NTP step.
    fetched_at: float = 0.0

    @property
    def quota_total_used(self) -> int:
        return self.quota_used + self.local_ok

    @property
    def quota_remaining(self) -> Optional[int]:
        if self.tier.monthly_quota < 0:
            return None
        return max(0, self.tier.monthly_quota - self.quota_total_used)


#: Returned when enforcement is off — unlimited, never billed.
_OPEN_RECORD = KeyRecord(allowed=True, tier=Tier(), fetched_at=0.0)


# --------------------------------------------------------------------------- #
# Module state
# --------------------------------------------------------------------------- #

_client: Any = None  # httpx.AsyncClient, imported lazily
_cache: dict[str, KeyRecord] = {}
_inflight: dict[str, "asyncio.Future[KeyRecord]"] = {}
_last_control_ok: float = 0.0
_control_reachable: bool = False

_flush_task: Optional[asyncio.Task] = None
#: (subscription_id, day, endpoint) -> counters
_counters: dict[tuple[str, str, str], dict[str, int]] = {}

_gate: Optional["PriorityGate"] = None
#: subscription_id -> (concurrency, semaphore)
_slots: dict[str, tuple[int, asyncio.Semaphore]] = {}
#: subscription_id -> token bucket
_buckets: dict[str, "_Bucket"] = {}


# --------------------------------------------------------------------------- #
# Priority gate
# --------------------------------------------------------------------------- #

class PriorityGate:
    """A semaphore that hands the freed slot to the highest tier waiting.

    `asyncio.Semaphore` is strictly FIFO, so a $120 request would sit behind
    whatever arrived first — the tier would buy nothing under exactly the
    load it was sold for. Here waiters sit in a heap keyed by
    `(priority, arrival)`, so ties still resolve first-come-first-served and
    no tier can starve a lower one indefinitely on a mixed workload.
    """

    def __init__(self, limit: int) -> None:
        self._limit = max(1, limit)
        self._active = 0
        self._waiters: list[tuple[int, int, "asyncio.Future[None]"]] = []
        self._seq = itertools.count()

    @property
    def active(self) -> int:
        return self._active

    @property
    def waiting(self) -> int:
        return sum(1 for _, _, f in self._waiters if not f.done())

    async def acquire(self, priority: int) -> None:
        # Jump straight in only when nobody is queued — otherwise a stream of
        # high-priority arrivals could walk past waiters that already own a
        # place in line.
        if self._active < self._limit and not self._waiters:
            self._active += 1
            return

        fut: "asyncio.Future[None]" = asyncio.get_running_loop().create_future()
        heapq.heappush(self._waiters, (priority, next(self._seq), fut))
        try:
            await fut
        except asyncio.CancelledError:
            if fut.done() and not fut.cancelled():
                # The slot was handed to us in the same tick we were
                # cancelled — pass it on rather than leaking it.
                self.release()
            else:
                # Stays in the heap until popped; `done()` skips it there.
                fut.cancel()
            raise
        # Resolved => the releaser transferred its slot to us; `_active`
        # already accounts for it.

    def release(self) -> None:
        while self._waiters:
            _, _, fut = heapq.heappop(self._waiters)
            if not fut.done():
                fut.set_result(None)  # slot transferred, _active unchanged
                return
        self._active -= 1

    @asynccontextmanager
    async def slot(self, priority: int):
        await self.acquire(priority)
        try:
            yield
        finally:
            self.release()


# --------------------------------------------------------------------------- #
# Token bucket (per subscription)
# --------------------------------------------------------------------------- #

@dataclass
class _Bucket:
    rpm: int
    tokens: float
    updated: float

    def take(self, rpm: int) -> tuple[bool, float]:
        """Consume one token. Returns (allowed, retry_after_seconds).

        Capacity equals the per-minute allowance, so a client that has been
        idle may burst a full minute's worth at once and then settles to the
        steady rate — the shape real traffic actually has.
        """
        now = time.monotonic()
        if rpm != self.rpm:  # tier changed under us
            self.rpm = rpm
            self.tokens = min(self.tokens, float(rpm))
        rate = rpm / 60.0
        self.tokens = min(float(rpm), self.tokens + (now - self.updated) * rate)
        self.updated = now

        if self.tokens >= 1.0:
            self.tokens -= 1.0
            return True, 0.0
        return False, max(1.0, round((1.0 - self.tokens) / rate, 1))


# --------------------------------------------------------------------------- #
# Lifecycle
# --------------------------------------------------------------------------- #

async def startup(max_concurrency: int) -> None:
    """Create the HTTP client and the usage flusher. Safe to call when
    enforcement is off — the priority gate is still needed either way."""
    global _client, _gate, _flush_task

    _gate = PriorityGate(max_concurrency)

    if not ENFORCED:
        logger.warning(
            "API key enforcement is OFF (set CONTROL_PLANE_URL and "
            "API_GATEWAY_SECRET to turn it on) — /assess is open to anyone."
        )
        return

    import httpx  # local import: unused when enforcement is off

    _client = httpx.AsyncClient(
        timeout=CONTROL_PLANE_TIMEOUT,
        headers={"x-gateway-secret": GATEWAY_SECRET},
    )
    _flush_task = asyncio.create_task(_flush_loop(), name="usage-flush")
    logger.info(
        "API key enforcement ON: control_plane=%s, cache_ttl=%.0fs, "
        "stale_grace=%.0fs, usage_flush=%.0fs",
        CONTROL_PLANE_URL, AUTH_CACHE_TTL, AUTH_STALE_GRACE, USAGE_FLUSH_S,
    )


async def shutdown() -> None:
    """Flush whatever was counted, then close the client. Without the final
    flush the last few seconds of paid traffic would be lost on every deploy."""
    global _client, _flush_task

    if _flush_task:
        _flush_task.cancel()
        try:
            await _flush_task
        except (asyncio.CancelledError, Exception):  # noqa: BLE001
            pass
        _flush_task = None

    if _client is not None:
        try:
            await flush_usage()
        except Exception as exc:  # noqa: BLE001 - shutdown must not raise
            logger.warning("Final usage flush failed: %s", exc)
        await _client.aclose()
        _client = None


# --------------------------------------------------------------------------- #
# Authorization
# --------------------------------------------------------------------------- #

def extract_key(headers: Any) -> Optional[str]:
    """`X-API-Key: <key>` or `Authorization: Bearer <key>`."""
    key = headers.get(API_KEY_HEADER)
    if key:
        return key.strip()
    auth = headers.get("authorization") or ""
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return None


async def authorize(headers: Any, endpoint: str = "assess") -> KeyRecord:
    """Resolve the caller's key and apply every limit that gates admission.

    Raises `GatewayError` on refusal; refusals that belong to a real
    subscription are counted, so the panel shows a customer hitting limits.
    """
    if not ENFORCED:
        return _OPEN_RECORD

    raw = extract_key(headers)
    if not raw:
        raise GatewayError(
            "Missing API key. Send it as 'X-API-Key: <key>'.",
            401,
            "missing_api_key",
        )
    if not KEY_RE.match(raw):
        raise GatewayError("Invalid API key.", 401, "invalid_api_key")

    record = await _resolve(raw)

    if not record.allowed:
        status, message = _DENY_RESPONSES.get(
            record.reason or "", (401, "Invalid API key.")
        )
        # A refusal tied to a known subscription is worth showing the admin;
        # an unknown key belongs to nobody and is not counted.
        if record.subscription_id:
            note(record.subscription_id, "rejected", endpoint=endpoint)
        raise GatewayError(message, status, record.reason or "invalid_api_key")

    sub_id = record.subscription_id or "unknown"

    # --- monthly quota (checked before the rate limit: it is the harder no) ---
    quota = record.tier.monthly_quota
    if quota >= 0 and record.quota_total_used >= quota:
        note(sub_id, "rejected", endpoint=endpoint)
        raise GatewayError(
            f"Monthly quota of {quota} requests exhausted. "
            "Upgrade the plan or wait for the next period.",
            429,
            "quota_exceeded",
        )

    # --- rate limit ---
    bucket = _buckets.get(sub_id)
    if bucket is None:
        bucket = _Bucket(
            rpm=record.tier.rate_limit_rpm,
            tokens=float(record.tier.rate_limit_rpm),
            updated=time.monotonic(),
        )
        _buckets[sub_id] = bucket

    ok, retry_after = bucket.take(record.tier.rate_limit_rpm)
    if not ok:
        note(sub_id, "rejected", endpoint=endpoint)
        raise GatewayError(
            f"Rate limit of {record.tier.rate_limit_rpm} requests/minute "
            f"exceeded on the '{record.tier.key}' plan.",
            429,
            "rate_limited",
            headers={"Retry-After": str(int(retry_after))},
        )

    return record


async def inspect(headers: Any) -> KeyRecord:
    """Resolve a key *without* spending a rate-limit token or checking quota.

    `/me` uses this: a customer whose quota is exhausted or whose plan has
    expired is exactly the one who needs to read their own status, so the
    endpoint that explains the refusal must not itself refuse. Only a key
    that is missing, malformed or revoked is rejected here.
    """
    if not ENFORCED:
        return _OPEN_RECORD

    raw = extract_key(headers)
    if not raw:
        raise GatewayError(
            "Missing API key. Send it as 'X-API-Key: <key>'.",
            401,
            "missing_api_key",
        )
    if not KEY_RE.match(raw):
        raise GatewayError("Invalid API key.", 401, "invalid_api_key")

    record = await _resolve(raw)
    if not record.allowed and record.reason in {"invalid_api_key", "key_revoked"}:
        status, message = _DENY_RESPONSES[record.reason]
        raise GatewayError(message, status, record.reason)
    return record


async def _resolve(key: str) -> KeyRecord:
    """Cached, single-flight lookup against the control plane."""
    now = time.monotonic()
    cached = _cache.get(key)
    if cached is not None and now - cached.fetched_at < AUTH_CACHE_TTL:
        return cached

    # Single-flight: a burst of 100 requests on one key must not become 100
    # authorize calls. They all await the same fetch.
    task = _inflight.get(key)
    if task is None:
        task = asyncio.ensure_future(_fetch(key))
        _inflight[key] = task
        task.add_done_callback(lambda _t, k=key: _inflight.pop(k, None))

    try:
        # shield: if *this* request is cancelled, the shared fetch survives
        # for the other waiters.
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        raise
    except Exception as exc:  # noqa: BLE001 - control plane unreachable
        if cached is not None and now - cached.fetched_at < AUTH_STALE_GRACE:
            logger.warning(
                "Control plane unreachable (%s) — serving %s from cache, "
                "%.0fs stale (limit %.0fs)",
                exc, _mask(key), now - cached.fetched_at, AUTH_STALE_GRACE,
            )
            return cached
        logger.error("Control plane unreachable (%s) and no usable cache", exc)
        raise GatewayError(
            "Authorization service unavailable. Please retry shortly.",
            503,
            "authorization_unavailable",
        ) from exc


async def _fetch(key: str) -> KeyRecord:
    global _last_control_ok, _control_reachable

    resp = await _client.post(
        f"{CONTROL_PLANE_URL}/api-gateway/authorize", json={"key": key}
    )
    resp.raise_for_status()
    payload = resp.json()

    tier_raw = payload.get("tier") or {}
    record = KeyRecord(
        allowed=bool(payload.get("allowed")),
        reason=payload.get("reason"),
        subscription_id=payload.get("subscriptionId"),
        consumer_label=payload.get("consumerLabel"),
        tier=Tier(
            key=tier_raw.get("key", "unknown"),
            name=tier_raw.get("name", "Unknown"),
            concurrency=max(1, int(tier_raw.get("concurrency", 1))),
            rate_limit_rpm=max(1, int(tier_raw.get("rateLimitRpm", 60))),
            priority=int(tier_raw.get("priority", _UNMETERED_PRIORITY)),
            monthly_quota=int(tier_raw.get("monthlyQuota", -1)),
        ),
        quota_used=int(payload.get("quotaUsed") or 0),
        expires_at=payload.get("expiresAt"),
        period_start=payload.get("periodStart"),
        fetched_at=time.monotonic(),
    )

    _cache[key] = record
    _prune_cache()
    _last_control_ok = time.monotonic()
    _control_reachable = True
    return record


def _prune_cache() -> None:
    """Drop the oldest entries once the cache is over budget."""
    if len(_cache) <= KEY_CACHE_MAX:
        return
    excess = len(_cache) - KEY_CACHE_MAX
    for k, _ in sorted(_cache.items(), key=lambda kv: kv[1].fetched_at)[:excess]:
        _cache.pop(k, None)


def _mask(key: str) -> str:
    return key.split(".", 1)[0] if "." in key else "pk_????????"


def invalidate(key: str) -> None:
    """Forget one cached key (used by tests and manual intervention)."""
    _cache.pop(key, None)


# --------------------------------------------------------------------------- #
# Admission: per-subscription slots + the global priority gate
# --------------------------------------------------------------------------- #

@asynccontextmanager
async def admit(record: KeyRecord):
    """Hold both admission gates for the duration of one assessment.

    Two levels, in this order:
      1. the subscription's own slots — what the tier actually sells, so one
         customer cannot occupy the whole box;
      2. the global priority gate — the box's real capacity, handed out
         highest tier first.

    Subscription first: waiting for your own slot must not consume one of the
    box's, otherwise a single busy customer would still crowd everyone out.
    """
    assert _gate is not None, "gateway.startup() was not called"

    if not ENFORCED or not record.subscription_id:
        async with _gate.slot(_UNMETERED_PRIORITY):
            yield
        return

    sem = _slot_for(record.subscription_id, record.tier.concurrency)
    async with sem:
        async with _gate.slot(record.tier.priority):
            yield


def _slot_for(subscription_id: str, concurrency: int) -> asyncio.Semaphore:
    entry = _slots.get(subscription_id)
    if entry is None or entry[0] != concurrency:
        # A tier change replaces the semaphore. Requests already holding the
        # old one keep it until they finish, so the limit can briefly exceed
        # the new value — bounded, short-lived, and only ever on a change.
        if entry is not None:
            logger.info(
                "Subscription %s concurrency %d -> %d",
                subscription_id, entry[0], concurrency,
            )
        sem = asyncio.Semaphore(concurrency)
        _slots[subscription_id] = (concurrency, sem)
        return sem
    return entry[1]


# --------------------------------------------------------------------------- #
# Usage accounting
# --------------------------------------------------------------------------- #

def note(
    subscription_id: str,
    outcome: str,
    ms: int = 0,
    endpoint: str = "assess",
) -> None:
    """Count one request. `outcome` is 'ok', 'rejected' or 'failed'."""
    if not ENFORCED or not subscription_id:
        return

    day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    slot = _counters.get((subscription_id, day, endpoint))
    if slot is None:
        if len(_counters) >= USAGE_BUFFER_MAX:
            # Only reachable after a very long control-plane outage. Dropping
            # the oldest row loses accounting, so it is loud.
            oldest = next(iter(_counters))
            _counters.pop(oldest, None)
            logger.error(
                "Usage buffer full (%d rows) — dropped %s. Control plane has "
                "been unreachable for a long time.",
                USAGE_BUFFER_MAX, oldest,
            )
        slot = {"ok": 0, "rejected": 0, "failed": 0, "totalMs": 0}
        _counters[(subscription_id, day, endpoint)] = slot

    slot[outcome] = slot.get(outcome, 0) + 1
    slot["totalMs"] += max(0, int(ms))


def note_success(record: KeyRecord, ms: int, endpoint: str = "assess") -> None:
    """Count a successful call and advance the local quota counter."""
    if not ENFORCED or not record.subscription_id:
        return
    record.local_ok += 1
    note(record.subscription_id, "ok", ms, endpoint)


async def _flush_loop() -> None:
    while True:
        try:
            await asyncio.sleep(USAGE_FLUSH_S)
            await flush_usage()
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - the loop must never die
            logger.warning("Usage flush error: %s", exc)


async def flush_usage() -> None:
    """Ship counted deltas to the control plane.

    Counters are taken out of the buffer before the request and merged back
    on failure, so a failed flush costs nothing but a delay. A *succeeded*
    flush whose response is lost would be counted twice — accepted, because
    the alternative (holding rows until an acknowledgement that may never
    come) loses data instead, and losing billing data is the worse failure.
    """
    global _control_reachable

    if not ENFORCED or _client is None or not _counters:
        return

    batch = dict(_counters)
    _counters.clear()

    items = [
        {
            "subscriptionId": sub_id,
            "day": day,
            "endpoint": endpoint,
            "ok": c["ok"],
            "rejected": c["rejected"],
            "failed": c["failed"],
            "totalMs": c["totalMs"],
        }
        for (sub_id, day, endpoint), c in batch.items()
    ]

    try:
        for i in range(0, len(items), USAGE_BATCH_MAX):
            resp = await _client.post(
                f"{CONTROL_PLANE_URL}/api-gateway/usage",
                json={"items": items[i : i + USAGE_BATCH_MAX]},
            )
            resp.raise_for_status()
        _control_reachable = True
    except Exception as exc:  # noqa: BLE001
        _merge_back(batch)
        _control_reachable = False
        logger.warning("Usage flush failed (%d rows kept): %s", len(batch), exc)


def _merge_back(batch: dict[tuple[str, str, str], dict[str, int]]) -> None:
    for key, counts in batch.items():
        slot = _counters.get(key)
        if slot is None:
            _counters[key] = counts
        else:
            for field_name, value in counts.items():
                slot[field_name] = slot.get(field_name, 0) + value


# --------------------------------------------------------------------------- #
# Introspection
# --------------------------------------------------------------------------- #

def response_headers(record: KeyRecord) -> dict[str, str]:
    """Limit headers so a client can back off before it gets a 429."""
    if not ENFORCED or not record.subscription_id:
        return {}

    bucket = _buckets.get(record.subscription_id)
    headers = {
        "X-RateLimit-Limit": str(record.tier.rate_limit_rpm),
        "X-RateLimit-Remaining": str(int(bucket.tokens)) if bucket else "",
        "X-Plan": record.tier.key,
    }
    if record.tier.monthly_quota >= 0:
        headers["X-Quota-Limit"] = str(record.tier.monthly_quota)
        headers["X-Quota-Used"] = str(record.quota_total_used)
    if record.expires_at:
        headers["X-Subscription-Expires"] = record.expires_at
    return {k: v for k, v in headers.items() if v}


def describe(record: KeyRecord) -> dict[str, Any]:
    """Payload for `GET /me` — what the key holder is entitled to."""
    return {
        "enforced": ENFORCED,
        # False when the subscription is expired/suspended: the key is real,
        # but /assess will refuse it. `reason` says which.
        "active": record.allowed,
        "reason": record.reason,
        "consumer": record.consumer_label,
        "plan": {
            "key": record.tier.key,
            "name": record.tier.name,
            "concurrency": record.tier.concurrency,
            "rate_limit_rpm": record.tier.rate_limit_rpm,
            "priority": record.tier.priority,
            "monthly_quota": record.tier.monthly_quota,
        },
        "quota_used": record.quota_total_used,
        "quota_remaining": record.quota_remaining,
        "period_start": record.period_start,
        "expires_at": record.expires_at,
    }


def health() -> dict[str, Any]:
    """Control-plane status for `/health`.

    `last_ok_age_s` is the number to alert on: once it approaches
    `AUTH_STALE_GRACE`, cached keys are about to stop being honoured.
    """
    if not ENFORCED:
        return {"enforced": False}

    age = time.monotonic() - _last_control_ok if _last_control_ok else None
    return {
        "enforced": True,
        "reachable": _control_reachable,
        "last_ok_age_s": round(age, 1) if age is not None else None,
        "stale_grace_s": AUTH_STALE_GRACE,
        "cached_keys": len(_cache),
        "pending_usage_rows": len(_counters),
        "gate_active": _gate.active if _gate else 0,
        "gate_waiting": _gate.waiting if _gate else 0,
    }
