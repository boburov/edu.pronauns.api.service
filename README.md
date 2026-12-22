# 🎙️ Pronunciation Assessment Service

An offline, fully open-source pronunciation scorer. Record a single word in the
browser, and the API compares what you *said* against how the word *should*
sound, returning an accuracy score from 0–100.

## How it works

```
audio (webm/ogg/wav)                target word + language
        │                                     │
   ffmpeg → 16kHz mono                  phonemizer / espeak-ng
        │                                     │
   wav2vec2 phoneme model            reference phoneme sequence
  (facebook/wav2vec2-lv-60-espeak-cv-ft)      │
        └──────────────┬──────────────────────┘
                       ▼
        token-level Levenshtein ratio → accuracy %
```

Both the predicted and reference phonemes live in the same espeak IPA space, so
they are directly comparable.

## Supported languages

English (`en-us`), Russian (`ru`), Turkish (`tr`), Spanish (`es`),
French (`fr-fr`), German (`de`), Arabic (`ar`), Korean (`ko`).

Add more by extending `SUPPORTED_LANGUAGES` in `app.py` (map a code to an
espeak-ng voice). If the new language has accent variants that espeak spells
differently from how learners actually speak, add them to `_LANG_EQUIVALENTS`
in `phonetics.py` — that is what keeps Spanish *seseo* or the single Korean
liquid ㄹ from being scored as mistakes.

> Accuracy is highest for the languages with plenty of Common Voice data
> (English, Russian, German, French, Spanish, Arabic). Korean has little, so
> the phoneme model runs closer to zero-shot there and scores are noisier.

## Install

### 1. System dependencies (required)

`espeak-ng` powers phonemization and `ffmpeg` decodes browser audio.

```bash
# Debian / Ubuntu
sudo apt update && sudo apt install -y espeak-ng ffmpeg

# macOS (Homebrew)
brew install espeak ffmpeg
```

### 2. Python dependencies

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

> The first request (or startup) downloads the wav2vec2 model (~1 GB) from the
> Hugging Face Hub and caches it locally. Subsequent runs are fully offline.

## Run

```bash
uvicorn app:app --reload
```

Then open **http://127.0.0.1:8000** in a browser, pick a language, type a word,
and tap the record button.

### Docker

```bash
docker build -t pronunciation .
docker run -d --name pronunciation -p 127.0.0.1:8000:8000 \
  --env-file .env -e HF_HOME=/cache/huggingface -v hfcache:/cache pronunciation
```

The phoneme model (~1.2 GB) is downloaded into the `hfcache` volume on the first
start; `/health` says `"ready":true` when it is loaded. `constraints.txt` pins the
package versions: phonemes and scores can shift with them.

## API

### `POST /assess`
multipart/form-data: `audio` (file), `word` (str), `language` (code)

```json
{
  "word": "hello",
  "language": "en-us",
  "accuracy": 87.5,
  "predicted_phonemes": "h ə l oʊ",
  "reference_phonemes": "h ə l oʊ",
  "verdict": "excellent"
}
```

Verdict thresholds: `≥85 excellent`, `≥70 good`, `≥50 fair`, else `poor`.

### `GET /languages`
Lists supported languages.

### `GET /me`
Requires a key. Reports what that key is entitled to — plan, limits, quota
used, expiry. Answers even when the subscription is expired or out of quota
(`"active": false` plus a `reason`), because that is exactly when a customer
needs to look.

```json
{
  "enforced": true,
  "active": true,
  "reason": null,
  "consumer": "SevenEdu (o'zimiz)",
  "plan": { "key": "basic", "name": "Basic", "concurrency": 1,
            "rate_limit_rpm": 60, "priority": 3, "monthly_quota": -1 },
  "quota_used": 1284,
  "quota_remaining": null,
  "expires_at": "2027-08-09T12:00:00.000Z"
}
```

### `GET /health`
Reports whether the service is ready to serve, plus live load info.

```json
{
  "status": "ok",
  "model_loaded": true,
  "espeak_voices_ready": 8,
  "espeak_voices_total": 8,
  "ready": true,
  "pending": 0
}
```

`ready` is true only once the model **and** every espeak voice are built. Gate
deploys and load-balancer health checks on `ready`, not on `model_loaded`.

## cURL example

```bash
curl -X POST http://127.0.0.1:8000/assess \
  -H "X-API-Key: pk_a1b2c3d4.…" \
  -F "audio=@hello.wav" \
  -F "word=hello" \
  -F "language=en-us"
```

## Authentication & plans

`/assess` and `/me` require an API key — `X-API-Key: <key>` or
`Authorization: Bearer <key>`. Keys, plans and expiry dates live in the admin
panel (`lc-total/admin_server`, the **control plane**); this service caches
them and does the enforcing itself (`gateway.py`).

### What a plan buys

Inference cost is fixed — ~100 ms of CPU per word, ~22 req/s per box. No plan
makes a single request faster. What a higher plan buys is **throughput and
position in the queue**:

| Plan | Price | Parallel slots | req/min | Queue priority |
|------|-------|----------------|---------|----------------|
| `basic` | $40/mo | 1 | 60 | 3 |
| `pro` | $80/mo | 2 | 120 | 2 |
| `max` | $120/mo | 4 | 240 | 1 (served first) |

A 100-request burst drains in ~100 s on `basic`, ~50 s on `pro`, ~25 s on
`max`. On an idle box every plan answers in the same ~100 ms — deliberately:
slowing a paying customer down for appearances wastes a slot someone else
could use.

Two gates enforce this, in order: the subscription's own slots (so one
customer cannot occupy the whole box), then the box's `MAX_CONCURRENCY`,
handed to the highest-priority waiter each time a slot frees.

### Configuration

| Env var | Default | Meaning |
|---------|---------|---------|
| `CONTROL_PLANE_URL` | — | e.g. `https://admin.example.com/api`. **Unset = no key checking at all** |
| `API_GATEWAY_SECRET` | — | shared secret; must match the admin server's |
| `AUTH_CACHE_TTL` | `60` | how long an authorization answer stays fresh (= the delay before a panel change takes effect) |
| `AUTH_STALE_GRACE` | `1800` | how long cached keys keep working while the control plane is unreachable |
| `USAGE_FLUSH_S` | `15` | how often counted usage is shipped to the panel |
| `CONTROL_PLANE_TIMEOUT` | `5` | per-call timeout, seconds |

Leaving `CONTROL_PLANE_URL` unset keeps the service exactly as it was before
keys existed — useful locally and for `bench_pipeline.py`. It logs a warning
at startup so an unprotected production box is not a silent surprise.

### Error codes

| Status | `code` | Meaning |
|--------|--------|---------|
| 401 | `missing_api_key` | no key sent |
| 401 | `invalid_api_key` | unknown or malformed key |
| 401 | `key_revoked` | key was revoked in the panel |
| 402 | `subscription_expired` | plan ran out — renew. No grace period |
| 402 | `subscription_canceled` | customer canceled |
| 403 | `subscription_suspended` | suspended by an admin |
| 429 | `rate_limited` | over req/min; honour `Retry-After` |
| 429 | `quota_exceeded` | monthly quota spent |
| 503 | `authorization_unavailable` | control plane down longer than `AUTH_STALE_GRACE` |

Successful responses carry `X-RateLimit-Limit`, `X-RateLimit-Remaining`,
`X-Plan`, and — when a monthly quota applies — `X-Quota-Limit` /
`X-Quota-Used`. Back off on those rather than waiting for the 429.

### Usage accounting

Requests are counted in memory and shipped as deltas every 15 s, not written
per request. A flush that fails is merged back and retried, so a control-plane
restart costs a delay, not data. The counters also survive a deploy: shutdown
flushes before the process exits.

Check the wiring with `python test_gateway.py` — it fakes the control plane,
needs neither the model nor the network, and covers the claims above
(priority ordering, per-subscription slots, rate limit, quota, stale-cache
behaviour, flush retry).

## Concurrency & scaling (CPU, bursty traffic)

The heavy pipeline (ffmpeg + wav2vec2 inference) is fully blocking, so it runs
in a worker thread — **never on the event loop**. This keeps the API responsive
(`/health`, `/languages`, static files answer in milliseconds) even while many
assessments are in flight.

Load is bounded by these knobs (env vars):

| Env var | Default | Meaning |
|---------|---------|---------|
| `MAX_CONCURRENCY` | `cores / 2` | Assessments running the heavy pipeline at once |
| `MAX_QUEUE` | `MAX_CONCURRENCY * 40` | Accepted-but-waiting requests before shedding load |
| `TORCH_THREADS` | `cores / MAX_CONCURRENCY`, ≤ 4 | Intra-op threads per inference |
| `MAX_UPLOAD_BYTES` | `5 MB` | Reject larger uploads with `413` |
| `QUANTIZE_INT8` | `0` | int8-quantize the Linear layers (see below) |
| `TRIM_SILENCE` | `0` | Cut the silence around the word before inference (see below) |
| `TRIM_FLOOR_DB` | `50` | How far below the loudest frame still counts as speech |

Per-key limits (plan slots, req/min, queue priority) sit on top of these —
see [Authentication & plans](#authentication--plans). `MAX_CONCURRENCY` is
still the box's real ceiling; a plan only decides who gets those slots first.

When the queue is full, extra requests get a clean **`503`** ("Server is at
capacity, retry shortly") instead of piling up and exhausting memory.

### Where the time goes

Per-stage cost of one request, measured on a 10-core CPU, single thread, with a
2.84 s clip:

| Stage | Cost | Notes |
|-------|------|-------|
| ffmpeg decode | ~20 ms | subprocess, releases the GIL |
| reference phonemes | ~0.2 ms | espeak, backend reused; ~0 ms on an `lru_cache` hit |
| wav2vec2 conv extractor | ~50 ms | linear in clip length — this is what `TRIM_SILENCE` cuts |
| wav2vec2 transformer (24 layers) | ~127 ms | `TORCH_THREADS=2` takes the pair to ~148 ms total |

Inference dominates once espeak is fixed, and it scales poorly with threads:
1 → 2 threads buys ~20%, 2 → 4 another ~9%, 4 → 8 nothing. Don't expect much
from thread tuning; `MAX_CONCURRENCY` for throughput and a shorter clip for
latency are the levers that actually move.

**The espeak backend must be reused.** `phonemizer.phonemize()` builds a fresh
`EspeakBackend` on every call, and that constructor costs **~2.2 s** — it dlopens
libespeak-ng and re-scans the voice data. It used to dominate every request for a
word not yet in the cache, i.e. essentially every request in a learning app:

| | before (backend per call) | after (backend reused) |
|--|--|--|
| cold word, end-to-end | 2233–3127 ms | **102–123 ms** |
| repeated word | 116 ms | 102 ms |
| first word in a new language | ~2400 ms | ~106 ms |

Scores are unchanged — byte-identical phonemes across all eight languages.

The voices are built in a background thread at startup (~2 s each), so
**wait for `"ready":true` on `/health` before sending traffic**; the first
request in a language whose voice isn't built yet still pays for it once.

### Optional accelerations

Both are off by default and both need measuring on your own hardware —
`python bench_pipeline.py` reports the per-stage breakdown and a recommendation:

- **`QUANTIZE_INT8=1`** — int8-quantizes the Linear layers. Cuts the fp32
  weights from ~1.3 GB to ~330 MB, which decides whether the process fits in
  4 GB RAM or swaps. Speed depends on the CPU backend: typically faster with
  fbgemm (Linux x86-64), measurably **slower** with qnnpack (Apple Silicon —
  0.3–0.5x here). Phoneme output was identical in testing.
- **`TRIM_SILENCE=1`** — cuts the dead air around the word. Inference cost is
  linear in clip length, so a 5 s recording of a 0.6 s word wastes ~4x the CPU;
  trimming gave **2.2–3.8x** on long clips. Caveat: the feature extractor
  normalises over the whole clip, so removing silence shifts the input
  statistics — most words scored identically, some moved by one phoneme.
  Re-check your verdict thresholds against real recordings before enabling.

**Measured on a 10-core CPU (single process):**

| Concurrent requests | Throughput | `/health` latency during burst |
|--------------------|-----------|-------------------------------|
| 1                  | —         | — |
| 50 (warm)          | ~22 req/s | median 6 ms, max 20 ms |
| 100 (warm)         | ~22 req/s | median 13 ms, max 34 ms |

Throughput is flat from ~9 concurrent onward: **the CPU is saturated at ~22 req/s**,
which is this machine's ceiling. A single word takes ~0.1 s warm.

### Memory: run exactly one worker per box

The fp32 model needs ~1.3 GB of weights and peaks around **1.7 GB RSS**. On a
4 GB server that fits once and only once — a second uvicorn/gunicorn worker
loads its own full copy, pushes the box into swap, and turns 0.1 s requests into
multi-second ones. Keep `--workers 1` (the default) and scale with more boxes,
not more processes; `QUANTIZE_INT8=1` is the way to buy headroom on one box.

**Handling a 1000-request burst:**

- One 10-core box drains ~22 req/s → a 1000 burst takes ~45 s. Raise `MAX_QUEUE`
  (e.g. `2000`) to accept them all and let clients wait, or keep the `503` +
  client-side retry with backoff.
- To drain a 1000 burst in a few seconds you need more throughput than one CPU
  box gives. Next levers (in order):
  1. **Horizontal scale** — run N replicas behind a load balancer (~22 req/s
     each). Nine boxes ≈ 200 req/s ≈ 1000 in ~5 s.
  2. **GPU + dynamic batching** — one GPU batching many clips per forward pass
     reaches 100–300 req/s alone.
  3. **Decouple with a queue** (Redis/RabbitMQ) + a worker pool, returning
     results via WebSocket/polling — smooths bursts against fixed capacity.
  4. **Model optimization** — ONNX Runtime / int8 quantization for faster CPU
     inference, and a distilled/smaller model.

> Note: adding more worker *processes* on the **same** box won't raise
> throughput here — the cores are already saturated. Add processes only when
> adding machines/cores.

## Error handling

All expected failures return clean 4xx JSON (`{"detail": "..."}`), never a
stack trace:

- Unsupported language → 400
- Empty / corrupt / unreadable audio → 400
- Audio longer than 10 seconds → 400
- Model still loading → 503
