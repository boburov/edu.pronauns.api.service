"""gateway.py mantiqini soxta control plane bilan tekshirish.

Model ham, tarmoq ham kerak emas — control plane httpx.MockTransport bilan
almashtiriladi, shuning uchun test bir soniyada tugaydi:

    .venv/bin/python test_gateway.py

Tekshiriladigan asosiy da'vo: yuqori tarif navbatda haqiqatan oldinga o'tadi
(8-band) va bir mijoz o'z slotidan ortiq joy egallamaydi (9-band).
"""
import asyncio
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ["CONTROL_PLANE_URL"] = "http://fake/api"
os.environ["API_GATEWAY_SECRET"] = "s3cret"
os.environ["AUTH_CACHE_TTL"] = "60"
os.environ["USAGE_FLUSH_S"] = "3600"  # qo'lda flush qilamiz

import httpx
import gateway

KEY_BASIC = "pk_aaaaaaaa." + "A" * 43
KEY_PRO = "pk_bbbbbbbb." + "B" * 43
KEY_DEAD = "pk_cccccccc." + "C" * 43

authorize_calls = 0
usage_batches = []
fail_control_plane = False


def handler(request: httpx.Request) -> httpx.Response:
    global authorize_calls
    if fail_control_plane:
        raise httpx.ConnectError("nope")
    if request.url.path.endswith("/authorize"):
        authorize_calls += 1
        key = __import__("json").loads(request.content)["key"]
        if key == KEY_DEAD:
            return httpx.Response(200, json={"allowed": False, "reason": "subscription_expired",
                                             "subscriptionId": "sub_dead"})
        tier = ({"key": "basic", "name": "Basic", "concurrency": 1, "rateLimitRpm": 60,
                 "priority": 3, "monthlyQuota": 5}
                if key == KEY_BASIC else
                {"key": "max", "name": "Max", "concurrency": 4, "rateLimitRpm": 240,
                 "priority": 1, "monthlyQuota": -1})
        return httpx.Response(200, json={
            "allowed": True, "subscriptionId": "sub_" + tier["key"],
            "consumerLabel": "Test", "serviceKey": "edu-pronauns",
            "tier": tier, "quotaUsed": 0, "periodStart": "2026-08-01T00:00:00Z",
            "expiresAt": "2026-12-01T00:00:00Z"})
    if request.url.path.endswith("/usage"):
        usage_batches.append(__import__("json").loads(request.content)["items"])
        return httpx.Response(200, json={"accepted": 1})
    return httpx.Response(404)


def ok(label, cond):
    print(("  ✓ " if cond else "  ✗ FAIL ") + label)
    if not cond:
        raise SystemExit(1)


async def main():
    global fail_control_plane, authorize_calls

    await gateway.startup(max_concurrency=2)
    gateway._client = httpx.AsyncClient(transport=httpx.MockTransport(handler),
                                        headers={"x-gateway-secret": "s3cret"})

    print("1. Kalitsiz so'rov rad etiladi")
    try:
        await gateway.authorize({})
        ok("401 kutilgandi", False)
    except gateway.GatewayError as e:
        ok(f"{e.status_code} {e.code}", e.status_code == 401 and e.code == "missing_api_key")

    print("2. Buzuq kalit tarmoqqa chiqmaydi")
    before = authorize_calls
    try:
        await gateway.authorize({"x-api-key": "garbage"})
    except gateway.GatewayError as e:
        ok(f"{e.code}, control plane chaqirilmadi", e.code == "invalid_api_key"
           and authorize_calls == before)

    print("3. To'g'ri kalit o'tadi")
    rec = await gateway.authorize({"x-api-key": KEY_BASIC})
    ok(f"tier={rec.tier.key} slot={rec.tier.concurrency} rpm={rec.tier.rate_limit_rpm}",
       rec.allowed and rec.tier.key == "basic" and rec.tier.concurrency == 1)

    print("4. Single-flight: 50 parallel so'rov = 1 authorize")
    gateway._cache.clear()
    before = authorize_calls
    await asyncio.gather(*[gateway.authorize({"x-api-key": KEY_PRO}) for _ in range(50)])
    ok(f"authorize chaqiruvi: {authorize_calls - before}", authorize_calls - before == 1)

    print("5. Muddati tugagan obuna -> 402")
    try:
        await gateway.authorize({"x-api-key": KEY_DEAD})
        ok("402 kutilgandi", False)
    except gateway.GatewayError as e:
        ok(f"{e.status_code} {e.code}", e.status_code == 402
           and e.code == "subscription_expired")

    print("6. Rate limit (basic = 60 rpm, bucket to'la)")
    gateway._buckets.clear()
    passed = 0
    for _ in range(70):
        try:
            await gateway.authorize({"x-api-key": KEY_BASIC})
            passed += 1
        except gateway.GatewayError as e:
            ok(f"{passed} ta o'tdi, keyin {e.status_code} {e.code} "
               f"Retry-After={e.headers.get('Retry-After')}",
               passed == 60 and e.status_code == 429 and e.code == "rate_limited"
               and e.headers.get("Retry-After"))
            break
    else:
        ok("429 kutilgandi", False)

    print("7. Oylik kvota (basic = 5)")
    gateway._buckets.clear()
    gateway._cache.clear()
    rec = await gateway.authorize({"x-api-key": KEY_BASIC})
    for _ in range(5):
        gateway.note_success(rec, 100)
    try:
        await gateway.authorize({"x-api-key": KEY_BASIC})
        ok("429 quota_exceeded kutilgandi", False)
    except gateway.GatewayError as e:
        ok(f"{e.status_code} {e.code}", e.code == "quota_exceeded")

    print("8. Ustuvorlik: limit=1, navbat 3,3,1 -> 1 oldin o'tadi")
    gate = gateway.PriorityGate(1)
    order = []

    async def work(name, prio, delay):
        await asyncio.sleep(delay)
        async with gate.slot(prio):
            order.append(name)
            await asyncio.sleep(0.02)

    await asyncio.gather(
        work("basic-1", 3, 0.000),   # birinchi kirib oladi
        work("basic-2", 3, 0.005),   # navbatga
        work("max", 1, 0.010),       # navbatga, lekin ustuvor
    )
    ok(f"tartib: {order}", order == ["basic-1", "max", "basic-2"])

    print("9. Slotlar obuna bo'yicha ajratiladi (basic=1 parallel)")
    gateway._slots.clear()
    rec_basic = gateway.KeyRecord(allowed=True, subscription_id="sub_basic",
                                  tier=gateway.Tier("basic", "B", 1, 60, 3, -1),
                                  fetched_at=time.monotonic())
    peak = {"now": 0, "max": 0}

    async def held():
        async with gateway.admit(rec_basic):
            peak["now"] += 1
            peak["max"] = max(peak["max"], peak["now"])
            await asyncio.sleep(0.02)
            peak["now"] -= 1

    await asyncio.gather(*[held() for _ in range(5)])
    ok(f"eng ko'p parallel: {peak['max']}", peak["max"] == 1)

    print("10. Uzilish: kesh eskirsa ham ishlaydi")
    gateway._cache.clear()
    await gateway.authorize({"x-api-key": KEY_PRO})       # keshga tushdi
    fail_control_plane = True
    gateway._cache[KEY_PRO].fetched_at = time.monotonic() - 300  # 5 daqiqa eski
    rec = await gateway.authorize({"x-api-key": KEY_PRO})
    ok("eskirgan kesh bilan o'tdi", rec.allowed)

    print("11. Uzilish 30 daqiqadan uzoq -> 503")
    gateway._cache[KEY_PRO].fetched_at = time.monotonic() - 2000
    try:
        await gateway.authorize({"x-api-key": KEY_PRO})
        ok("503 kutilgandi", False)
    except gateway.GatewayError as e:
        ok(f"{e.status_code} {e.code}", e.status_code == 503
           and e.code == "authorization_unavailable")

    print("12. Usage flush: uzilishda buferda qoladi, tiklanganda yuboriladi")
    gateway._counters.clear()
    usage_batches.clear()
    gateway.note("sub_pro", "ok", 120)
    gateway.note("sub_pro", "ok", 80)
    gateway.note("sub_pro", "rejected", 0)
    await gateway.flush_usage()
    ok(f"uzilishda yuborilmadi, bufer={len(gateway._counters)}",
       not usage_batches and len(gateway._counters) == 1)

    fail_control_plane = False
    await gateway.flush_usage()
    item = usage_batches[0][0]
    ok(f"yuborildi: ok={item['ok']} rejected={item['rejected']} totalMs={item['totalMs']}",
       item["ok"] == 2 and item["rejected"] == 1 and item["totalMs"] == 200
       and not gateway._counters)

    await gateway._client.aclose()
    print("\nHammasi o'tdi ✅")


asyncio.run(main())
