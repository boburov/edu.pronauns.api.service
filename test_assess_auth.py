"""/assess endpointini to'liq (HTTP darajasida) tekshirish.

Model o'rniga stub — 1 GB yuklab olmaydi. Control plane soxta.
"""
import asyncio, json, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ["CONTROL_PLANE_URL"] = "http://fake/api"
os.environ["API_GATEWAY_SECRET"] = "s3cret"

import httpx
import gateway
import app as appmod

KEY = "pk_dddddddd." + "D" * 43
usage_items = []


def control_plane(request: httpx.Request) -> httpx.Response:
    if request.url.path.endswith("/authorize"):
        return httpx.Response(200, json={
            "allowed": True, "subscriptionId": "sub_1", "consumerLabel": "Test",
            "serviceKey": "edu-pronauns",
            "tier": {"key": "basic", "name": "Basic", "concurrency": 1,
                     "rateLimitRpm": 3, "priority": 3, "monthlyQuota": -1},
            "quotaUsed": 7, "periodStart": "2026-08-01T00:00:00Z",
            "expiresAt": "2026-12-01T00:00:00Z"})
    usage_items.extend(json.loads(request.content)["items"])
    return httpx.Response(200, json={"accepted": 1})


def ok(label, cond):
    print(("  ✓ " if cond else "  ✗ FAIL ") + label)
    if not cond:
        raise SystemExit(1)


async def main():
    # Model o'rniga stub
    appmod.state.loaded = True
    appmod._assess_sync = lambda raw, word, code, lang: (91.5, "h ə l oʊ", "h ə l oʊ")

    await gateway.startup(max_concurrency=2)
    gateway._client = httpx.AsyncClient(transport=httpx.MockTransport(control_plane))

    files = {"audio": ("a.wav", b"\x00" * 100, "audio/wav")}
    data = {"word": "hello", "language": "en-us"}
    tr = httpx.ASGITransport(app=appmod.app)

    async with httpx.AsyncClient(transport=tr, base_url="http://t") as c:
        print("1. Kalitsiz -> 401")
        r = await c.post("/assess", files=files, data=data)
        ok(f"{r.status_code} {r.json()['code']}",
           r.status_code == 401 and r.json()["code"] == "missing_api_key")

        print("2. Kalit bilan -> 200 + limit header'lari")
        r = await c.post("/assess", files=files, data=data, headers={"X-API-Key": KEY})
        body = r.json()
        ok(f"{r.status_code} accuracy={body.get('accuracy')} "
           f"X-Plan={r.headers.get('x-plan')} "
           f"Remaining={r.headers.get('x-ratelimit-remaining')}",
           r.status_code == 200 and body["accuracy"] == 91.5
           and r.headers.get("x-plan") == "basic"
           and r.headers.get("x-ratelimit-limit") == "3")

        print("3. Rate limit (3 rpm) -> 429 + Retry-After")
        codes = []
        for _ in range(4):
            rr = await c.post("/assess", files=files, data=data,
                              headers={"X-API-Key": KEY})
            codes.append(rr.status_code)
        ok(f"statuslar: {codes}, Retry-After={rr.headers.get('retry-after')}",
           429 in codes and rr.headers.get("retry-after"))

        print("4. Bearer sxemasi ham ishlaydi")
        gateway._buckets.clear()
        r = await c.post("/assess", files=files, data=data,
                         headers={"Authorization": f"Bearer {KEY}"})
        ok(f"{r.status_code}", r.status_code == 200)

        print("5. /me tarifni qaytaradi")
        r = await c.get("/me", headers={"X-API-Key": KEY})
        me = r.json()
        ok(f"plan={me['plan']['key']} quota_used={me['quota_used']} active={me['active']}",
           me["plan"]["key"] == "basic" and me["active"] is True
           and me["quota_used"] >= 7)

        print("6. /health control_plane holatini ko'rsatadi")
        r = await c.get("/health")
        cp = r.json()["control_plane"]
        ok(f"enforced={cp['enforced']} reachable={cp['reachable']} "
           f"cached_keys={cp['cached_keys']}",
           cp["enforced"] and cp["reachable"] and cp["cached_keys"] == 1)

        print("7. Hisob paneliga uzatiladi")
        await gateway.flush_usage()
        total_ok = sum(i["ok"] for i in usage_items)
        total_rej = sum(i["rejected"] for i in usage_items)
        ok(f"ok={total_ok} rejected={total_rej} (2 muvaffaqiyat + qolgani)",
           total_ok >= 2 and total_rej >= 1)

    await gateway._client.aclose()
    print("\nUchdan-uchga o'tdi ✅")


asyncio.run(main())
