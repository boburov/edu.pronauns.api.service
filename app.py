"""Pronunciation Assessment Service.

Listens to a user's recorded audio of a single word, compares it against the
correct pronunciation of that word, and returns an accuracy score (0-100).

Fully open source and offline:
  * wav2vec2 phoneme model (facebook/wav2vec2-lv-60-espeak-cv-ft) predicts the
    phonemes the user actually produced.
  * phonemizer (espeak-ng backend) produces the reference phoneme sequence for
    the target word.
  * A token-level Levenshtein ratio between the two sequences becomes the score.
"""

from __future__ import annotations

import asyncio
import io
import logging
import os
import subprocess
import threading
import time
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
from typing import Optional


def _locate_espeak_library() -> None:
    """Help phonemizer find libespeak-ng on systems where it isn't auto-detected.

    On macOS (Homebrew) the library lives under /opt/homebrew or /usr/local and
    phonemizer's dlopen probe often misses it. If PHONEMIZER_ESPEAK_LIBRARY is
    already set we respect it; otherwise we probe common locations.
    """
    if os.environ.get("PHONEMIZER_ESPEAK_LIBRARY"):
        return
    candidates = [
        "/opt/homebrew/lib/libespeak-ng.dylib",   # macOS arm64 (Homebrew)
        "/usr/local/lib/libespeak-ng.dylib",       # macOS x86_64 (Homebrew)
        "/usr/lib/x86_64-linux-gnu/libespeak-ng.so.1",  # Debian/Ubuntu
        "/usr/lib/libespeak-ng.so.1",
    ]
    for path in candidates:
        if Path(path).exists():
            os.environ["PHONEMIZER_ESPEAK_LIBRARY"] = path
            return


_locate_espeak_library()

import numpy as np
import soundfile as sf
import torch
from fastapi import FastAPI, File, Form, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.requests import Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

# Normalisation + scoring live in `phonetics.py` — pure functions over IPA
# symbols, driven by articulatory features, shared by every supported language.
from phonetics import alignment_score, normalize_phonemes

# API key checking, tiering and usage counting. Fully inert unless
# CONTROL_PLANE_URL and API_GATEWAY_SECRET are set — see gateway.py.
import gateway

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("pronunciation")

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #

MODEL_ID = "facebook/wav2vec2-lv-60-espeak-cv-ft"
TARGET_SR = 16_000          # wav2vec2 expects 16 kHz mono
MAX_DURATION_S = 10.0       # reject anything longer than this
MAX_UPLOAD_BYTES = int(os.environ.get("MAX_UPLOAD_BYTES", 5 * 1024 * 1024))  # 5 MB

# --- Audio conditioning ----------------------------------------------------- #
# Recorders (phone and browser alike) start the stream at the exact moment the
# user taps, so the very first consonant is often half-swallowed. wav2vec2 also
# needs a little context before the first sound. Padding both ends with silence
# measurably recovers word-initial consonants (/h/, /b/ ...).
PAD_S = float(os.environ.get("PAD_SECONDS", 0.30))
# Phone microphones record quietly; normalising the peak gives the model a
# consistent input level regardless of device or how far the user held it.
TARGET_PEAK = 0.95
# --- "Is this actually speech?" thresholds (measured, see check_is_speech) --- #
# Below this RMS the clip is silence.
SILENCE_RMS = 0.004
# Frame-to-frame spectral movement. Speech scored 0.31-0.47 across all seven
# languages; a stationary tone (emulator's fake mic) 0.03; silence 0.00.
MIN_SPEECH_FLUX = float(os.environ.get("MIN_SPEECH_FLUX", 0.15))
# Spectral flatness ~1.0 means white noise. Speech topped out at 0.58.
MAX_NOISE_FLATNESS = float(os.environ.get("MAX_NOISE_FLATNESS", 0.75))

# --- Concurrency / backpressure (tuned for CPU-only, bursty traffic) --------- #
# CPU inference is the bottleneck. We run a bounded number of assessments in
# parallel (a threadpool via asyncio.to_thread) and reject the overflow with a
# clean 503 instead of letting 1000 simultaneous requests exhaust memory.
CPU_COUNT = os.cpu_count() or 4
# How many assessments may run the heavy pipeline at the same instant. Half the
# cores, so each running inference still gets more than one thread — a single
# request finishing fast matters more here than peak throughput. On a 2-core box
# this is 1 (one request, both cores).
# Clamped to >=1: a 0 here would divide by zero below and deadlock the semaphore.
MAX_CONCURRENCY = max(1, int(os.environ.get("MAX_CONCURRENCY", max(1, CPU_COUNT // 2))))
# How many requests may be waiting for a slot before we shed load with a 503.
MAX_QUEUE = int(os.environ.get("MAX_QUEUE", MAX_CONCURRENCY * 40))
# Per-inference intra-op threads: divide the cores among the parallel slots, so
# the cores are used but never oversubscribed. Capped at 4 because wav2vec2 CPU
# inference stops scaling past that (measured 1->2 threads -20%, 2->4 -9%,
# 4->8 nothing).
TORCH_THREADS = int(
    os.environ.get("TORCH_THREADS", max(1, min(4, CPU_COUNT // MAX_CONCURRENCY)))
)

# --- Optional accelerations (opt-in: measure on your own box first) ---------- #
# int8 dynamic quantization of the Linear layers. Cuts the fp32 weights from
# ~1.3 GB to ~330 MB, which is the difference between fitting and swapping on a
# 4 GB server. Speed depends entirely on the CPU backend: fast with fbgemm
# (Linux x86-64 with AVX2/AVX512), *slower* with qnnpack (Apple Silicon), so it
# stays off until you have measured it — see `bench_pipeline.py`.
QUANTIZE_INT8 = os.environ.get("QUANTIZE_INT8", "0").lower() in {"1", "true", "yes"}
# Cut the silence surrounding the word before inference. Inference cost is
# linear in clip length, so a 5 s recording of a 0.6 s word wastes ~4x the CPU.
# Off by default because it also changes the score slightly: the feature
# extractor normalises over the whole clip, so removing silence shifts the
# input statistics (measured 2.2-3.8x faster; most words score identically,
# some shift by one phoneme). Turn on, then re-check your score thresholds.
TRIM_SILENCE = os.environ.get("TRIM_SILENCE", "0").lower() in {"1", "true", "yes"}
# How far below the clip's loudest frame still counts as speech worth keeping.
# -50 dB is deliberately conservative: quiet word-initial consonants (/h/, /f/)
# must survive the cut.
TRIM_FLOOR_DB = float(os.environ.get("TRIM_FLOOR_DB", 50.0))

# The MAX_CONCURRENCY gate lives in gateway.PriorityGate, created inside the
# running event loop (see lifespan). It is a semaphore that hands each freed
# slot to the highest-priority waiter, so a paid tier is actually served
# first under load — a plain asyncio.Semaphore is strictly FIFO and would
# make the tier meaningless exactly when it matters.
_pending: int = 0  # requests currently accepted (queued + running)

# Supported languages -> espeak-ng voice code used by phonemizer.
# Extend this dict to add more languages (key = public code, value = espeak voice).
SUPPORTED_LANGUAGES: dict[str, dict[str, str]] = {
    "en-us": {"name": "English (US)", "espeak": "en-us"},
    "ru":    {"name": "Russian",      "espeak": "ru"},
    "tr":    {"name": "Turkish",      "espeak": "tr"},
    "es":    {"name": "Spanish",      "espeak": "es"},
    "fr-fr": {"name": "French",       "espeak": "fr-fr"},
    "de":    {"name": "German",       "espeak": "de"},
    "ar":    {"name": "Arabic",       "espeak": "ar"},
    "ko":    {"name": "Korean",       "espeak": "ko"},
}


# --------------------------------------------------------------------------- #
# Errors
# --------------------------------------------------------------------------- #

class AssessmentError(Exception):
    """Raised for expected, user-facing failures -> becomes a clean 4xx JSON.

    `code` is a stable machine-readable tag so clients can localise the message
    (the API itself stays English).
    """

    def __init__(
        self, message: str, status_code: int = 400, code: str = "error"
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.code = code


# --------------------------------------------------------------------------- #
# Model state (loaded once at startup)
# --------------------------------------------------------------------------- #

class ModelState:
    processor = None
    model = None
    loaded: bool = False
    error: Optional[str] = None


state = ModelState()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the wav2vec2 model exactly once, when the server starts."""
    # Bound how many CPU inferences run at once, and cap intra-op threads so
    # parallel requests don't oversubscribe the cores. The gate also opens the
    # API key checker and the usage flusher (both no-ops when unconfigured).
    await gateway.startup(MAX_CONCURRENCY)
    torch.set_num_threads(TORCH_THREADS)
    logger.info(
        "Concurrency limits: max_parallel=%d, max_queue=%d, torch_threads=%d (cores=%d)",
        MAX_CONCURRENCY, MAX_QUEUE, TORCH_THREADS, CPU_COUNT,
    )
    logger.info(
        "Accelerations: quantize_int8=%s, trim_silence=%s (floor=-%.0f dB)",
        QUANTIZE_INT8, TRIM_SILENCE, TRIM_FLOOR_DB,
    )

    # Nothing here ever trains, so drop autograd bookkeeping process-wide.
    torch.set_grad_enabled(False)

    logger.info("Loading phoneme model '%s' (first run downloads ~1 GB)...", MODEL_ID)
    try:
        from transformers import AutoModelForCTC, AutoProcessor

        state.processor = AutoProcessor.from_pretrained(MODEL_ID)
        model = AutoModelForCTC.from_pretrained(MODEL_ID)
        model.eval()
        # Regularisation that only applies while training, but the config turns
        # both on — make sure neither can perturb an inference pass.
        model.config.apply_spec_augment = False
        model.config.layerdrop = 0.0

        if QUANTIZE_INT8:
            import torch.nn as nn

            engines = [e for e in torch.backends.quantized.supported_engines if e != "none"]
            if engines:
                torch.backends.quantized.engine = engines[-1]
            logger.info(
                "Applying int8 dynamic quantization (engine=%s)...",
                torch.backends.quantized.engine,
            )
            model = torch.quantization.quantize_dynamic(
                model, {nn.Linear}, dtype=torch.qint8
            )
            model.eval()

        state.model = model
        state.loaded = True
        logger.info("Model loaded successfully.")

        # First inference in a fresh process is several times slower than the
        # rest (lazy kernel selection, allocator warm-up). Pay it here instead
        # of making the first real user wait for it.
        # Faint noise rather than pure silence, so the feature extractor's
        # variance normalisation sees a realistic input.
        warm = (
            np.random.default_rng(0)
            .standard_normal(int(TARGET_SR * 1.0))
            .astype(np.float32)
            * 0.01
        )
        started = time.perf_counter()
        inputs = state.processor(warm, sampling_rate=TARGET_SR, return_tensors="pt")
        with torch.inference_mode():
            state.model(inputs.input_values)
        logger.info("Model warm-up pass: %.0f ms", (time.perf_counter() - started) * 1000)
    except Exception as exc:  # noqa: BLE001 - surface any load failure via /health
        state.error = str(exc)
        state.loaded = False
        logger.exception("Failed to load model: %s", exc)

    # Building the eight espeak backends takes ~2.2 s each, so do it off the
    # startup path: the server begins serving immediately and the voices land a
    # few seconds later. Anything that arrives first builds its own voice.
    threading.Thread(target=prewarm_espeak, name="espeak-prewarm", daemon=True).start()

    yield

    # Ship the last few seconds of counted usage before the process goes away,
    # otherwise every deploy quietly loses that traffic from the invoice.
    await gateway.shutdown()


app = FastAPI(title="Pronunciation Assessment API", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(AssessmentError)
async def assessment_error_handler(_: Request, exc: AssessmentError) -> JSONResponse:
    return JSONResponse(
        status_code=exc.status_code,
        content={"detail": exc.message, "code": exc.code},
    )


@app.exception_handler(gateway.GatewayError)
async def gateway_error_handler(
    _: Request, exc: gateway.GatewayError
) -> JSONResponse:
    """Same shape as AssessmentError, plus headers — a 429 must carry
    `Retry-After` or clients can only guess when to come back."""
    return JSONResponse(
        status_code=exc.status_code,
        content={"detail": exc.message, "code": exc.code},
        headers=exc.headers or None,
    )


# --------------------------------------------------------------------------- #
# Audio handling
# --------------------------------------------------------------------------- #

def decode_audio(raw: bytes) -> np.ndarray:
    """Decode arbitrary audio bytes (webm/ogg/wav/mp3...) to 16 kHz mono float32.

    Uses ffmpeg via a subprocess pipe, which handles every container the browser
    might send (MediaRecorder typically produces webm/opus or ogg/opus).
    """
    if not raw:
        raise AssessmentError("Empty audio upload.", 400)

    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel", "error",
        "-i", "pipe:0",       # read from stdin
        "-ac", "1",           # mono
        "-ar", str(TARGET_SR),  # 16 kHz
        "-f", "wav",
        "pipe:1",             # write to stdout
    ]
    try:
        proc = subprocess.run(
            cmd,
            input=raw,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=30,
        )
    except FileNotFoundError as exc:
        raise AssessmentError(
            "ffmpeg is not installed on the server. Run: apt install ffmpeg",
            500,
        ) from exc
    except subprocess.TimeoutExpired as exc:
        raise AssessmentError("Audio decoding timed out.", 400) from exc

    if proc.returncode != 0 or not proc.stdout:
        detail = proc.stderr.decode("utf-8", "ignore").strip()[:200]
        raise AssessmentError(f"Could not decode audio (corrupt or unsupported): {detail}", 400)

    try:
        data, sr = sf.read(io.BytesIO(proc.stdout), dtype="float32")
    except Exception as exc:  # noqa: BLE001
        raise AssessmentError("Decoded audio could not be read.", 400) from exc

    if data.ndim > 1:  # safety: collapse to mono if ffmpeg ever returns stereo
        data = data.mean(axis=1)

    if data.size == 0:
        raise AssessmentError("Audio contains no samples.", 400)

    duration = data.shape[0] / float(sr or TARGET_SR)
    if duration > MAX_DURATION_S:
        raise AssessmentError(
            f"Audio too long ({duration:.1f}s). Maximum is {MAX_DURATION_S:.0f}s.",
            400,
        )
    if duration < 0.1:
        raise AssessmentError("Audio too short — please record the whole word.", 400)

    return condition_audio(data.astype(np.float32))


def spectral_flux(data: np.ndarray) -> float:
    """Average frame-to-frame change of the (normalised) spectrum.

    Speech is never stationary — the spectrum moves with every phoneme. A
    constant tone (an Android emulator's fake microphone, a hum, a beep) or
    silence barely moves at all. Measured: speech 0.31-0.47 in every supported
    language, emulator test tone 0.03, digital silence 0.00.
    """
    frame, hop = 400, 160  # 25 ms window, 10 ms hop at 16 kHz
    if data.size < frame * 3:
        return 1.0  # too short to judge — let the model decide
    frames = np.lib.stride_tricks.sliding_window_view(data, frame)[::hop]
    spectra = np.abs(np.fft.rfft(frames * np.hanning(frame), axis=1))
    spectra /= spectra.sum(axis=1, keepdims=True) + 1e-12
    return float(np.abs(np.diff(spectra, axis=0)).sum(axis=1).mean())


def spectral_flatness(data: np.ndarray) -> float:
    """Geometric/arithmetic mean of the spectrum: ~1.0 for white noise."""
    spectrum = np.abs(np.fft.rfft(data * np.hanning(data.size))) + 1e-9
    return float(np.exp(np.log(spectrum).mean()) / spectrum.mean())


def check_is_speech(data: np.ndarray) -> None:
    """Reject recordings that contain no speech, with an actionable message.

    Without this the pipeline happily returns "0%" for a broken microphone,
    which reads to the learner as "your pronunciation is terrible" instead of
    "your microphone is not working".
    """
    rms = float(np.sqrt(np.mean(data**2))) if data.size else 0.0
    if rms < SILENCE_RMS:
        raise AssessmentError(
            "The recording is silent — check the microphone permission and "
            "speak closer to the device.",
            400,
            code="too_quiet",
        )

    if spectral_flux(data) < MIN_SPEECH_FLUX:
        raise AssessmentError(
            "No speech in the recording — the microphone captured a constant "
            "tone or silence. On an Android emulator, enable Extended Controls "
            "> Microphone > 'Virtual microphone uses host audio input', or test "
            "on a real device.",
            400,
            code="not_speech",
        )

    if spectral_flatness(data) > MAX_NOISE_FLATNESS:
        raise AssessmentError(
            "The recording is mostly noise — move somewhere quieter and try "
            "again.",
            400,
            code="too_noisy",
        )


def trim_silence(data: np.ndarray) -> np.ndarray:
    """Drop the silence before and after the spoken word.

    The user holds the record button for as long as they like, but the model's
    cost is linear in clip length — a 5 s recording of a 0.6 s word spends ~4x
    the CPU on nothing. We keep every frame within `TRIM_FLOOR_DB` of the
    loudest one, plus a frame of slack so a quiet word-initial consonant is not
    cut mid-sound. The caller still pads with `PAD_S` of silence afterwards,
    which is what actually gives the model its run-up into the first phoneme.
    """
    frame, hop = 400, 160  # 25 ms window, 10 ms hop at 16 kHz
    if data.size < frame * 2:
        return data

    frames = np.lib.stride_tricks.sliding_window_view(data, frame)[::hop]
    rms = np.sqrt(np.mean(frames.astype(np.float32) ** 2, axis=1))
    if not rms.size or rms.max() <= 0.0:
        return data

    loud = np.flatnonzero(rms >= rms.max() * (10.0 ** (-TRIM_FLOOR_DB / 20.0)))
    if loud.size == 0:
        return data

    start = max(0, loud[0] * hop - frame)
    end = min(data.size, loud[-1] * hop + 2 * frame)
    return data[start:end]


def condition_audio(data: np.ndarray) -> np.ndarray:
    """Level-normalise and pad the clip so the model hears the whole word.

    Two cheap fixes that together buy a lot of accuracy:
      * peak normalisation — quiet phone recordings reach the level the model
        was trained on;
      * silence padding — the first phoneme is no longer clipped by the
        recorder starting late (measured: word-initial /h/, /b/ come back).
    """
    check_is_speech(data)

    peak = float(np.max(np.abs(data)))
    data = data * (TARGET_PEAK / peak)

    if TRIM_SILENCE:
        # Drop the dead air the user recorded around the word, then pad below as
        # usual — the padding is what the model needs, and PAD_S of it is far
        # cheaper than the seconds of silence a phone recorder captures.
        data = trim_silence(data)

    pad = np.zeros(int(TARGET_SR * PAD_S), dtype=np.float32)
    return np.concatenate([pad, data, pad])


# --------------------------------------------------------------------------- #
# Phoneme extraction & comparison
# --------------------------------------------------------------------------- #

def predict_phonemes(audio: np.ndarray) -> str:
    """Run the wav2vec2 model and return space-separated phonemes."""
    if not state.loaded or state.model is None or state.processor is None:
        raise AssessmentError("Model is not loaded yet. Try again shortly.", 503)

    inputs = state.processor(
        audio, sampling_rate=TARGET_SR, return_tensors="pt", padding=True
    )
    with torch.inference_mode():
        logits = state.model(inputs.input_values).logits
    predicted_ids = torch.argmax(logits, dim=-1)
    decoded = state.processor.batch_decode(predicted_ids)[0]
    phonemes = normalize_phonemes(decoded)

    # The model produced nothing recognisable. Returning "0%" here would tell
    # the learner their pronunciation is hopeless when in reality the audio
    # never contained intelligible speech — say so instead.
    if not phonemes:
        raise AssessmentError(
            "Could not make out any speech — record again, a little louder and "
            "closer to the microphone.",
            400,
            code="unrecognized",
        )
    return phonemes


# --- espeak backends ------------------------------------------------------- #
# phonemizer's top-level `phonemize()` helper constructs a brand-new
# EspeakBackend on *every* call, and that constructor costs ~2.2 s (measured):
# it dlopens libespeak-ng and re-scans the voice data. That single line was the
# dominant cost of a cold request — far more than the neural network itself.
#
# So we build one backend per language and keep it. Reusing it drops the same
# work to ~0.2 ms (measured: 2196 ms -> 0.16 ms per word, byte-identical
# phonemes across all eight supported languages).
#
# libespeak-ng is a process-wide singleton and is NOT thread-safe, while we
# phonemize from a threadpool — every entry into espeak therefore takes one
# global lock. It only costs a fraction of a millisecond, and only on an
# lru_cache miss, so contention is irrelevant.
_ESPEAK_LOCK = threading.Lock()
_espeak_backends: dict[str, object] = {}
_espeak_separator = None


def _espeak_backend(espeak_code: str):
    """Return the cached EspeakBackend for `espeak_code`, building it on demand.

    Callers must already hold `_ESPEAK_LOCK`.
    """
    backend = _espeak_backends.get(espeak_code)
    if backend is None:
        from phonemizer.backend import EspeakBackend

        # These kwargs mirror phonemizer.phonemize()'s defaults, so the phoneme
        # strings are exactly what the previous implementation produced —
        # verified byte-identical over all eight languages. Everything else is
        # left at its default on purpose (notably punctuation_marks, whose
        # accepted type has varied between phonemizer releases).
        backend = EspeakBackend(
            espeak_code,
            preserve_punctuation=False,
            with_stress=False,
            language_switch="keep-flags",
            words_mismatch="ignore",
        )
        _espeak_backends[espeak_code] = backend
    return backend


def prewarm_espeak() -> None:
    """Build every language's backend up front so no request pays the ~2.2 s.

    Runs in a background thread at startup; a request for a language that isn't
    ready yet simply builds it itself (same lock, same cache).
    """
    for code, info in SUPPORTED_LANGUAGES.items():
        started = time.perf_counter()
        try:
            with _ESPEAK_LOCK:
                _espeak_backend(info["espeak"])
        except Exception as exc:  # noqa: BLE001 - a missing voice must not kill startup
            logger.warning("Could not prewarm espeak voice '%s': %s", code, exc)
            continue
        logger.info(
            "espeak voice '%s' ready (%.0f ms)", code, (time.perf_counter() - started) * 1000
        )


@lru_cache(maxsize=8192)
def reference_phonemes(word: str, espeak_code: str) -> str:
    """Get the canonical phoneme sequence for `word` via phonemizer/espeak-ng.

    Reference phonemes are deterministic for a given (word, language), so we
    cache them. Under bursty load most requests target the same handful of
    practice words, making this a large win — espeak is only invoked on a miss.
    (lru_cache is thread-safe, which matters because we call this from threads.)
    """
    global _espeak_separator
    try:
        with _ESPEAK_LOCK:
            if _espeak_separator is None:
                from phonemizer.separator import Separator

                _espeak_separator = Separator(phone=" ", word="", syllable="")
            backend = _espeak_backend(espeak_code)
            out = backend.phonemize([word], separator=_espeak_separator, strip=True)[0]
    except RuntimeError as exc:
        # espeak-ng missing, or voice not installed
        raise AssessmentError(
            "espeak-ng backend unavailable for this language. "
            "Install it with: apt install espeak-ng",
            500,
        ) from exc

    phonemes = normalize_phonemes(out)
    if not phonemes:
        raise AssessmentError(f"Could not phonemize the word '{word}'.", 400)
    return phonemes




def verdict_for(accuracy: float) -> str:
    if accuracy >= 85:
        return "excellent"
    if accuracy >= 70:
        return "good"
    if accuracy >= 50:
        return "fair"
    return "poor"


# --------------------------------------------------------------------------- #
# Response models
# --------------------------------------------------------------------------- #

class AssessResponse(BaseModel):
    word: str
    language: str
    accuracy: float = Field(..., ge=0, le=100)
    predicted_phonemes: str
    reference_phonemes: str
    verdict: str


class LanguageInfo(BaseModel):
    code: str
    name: str


class LanguagesResponse(BaseModel):
    languages: list[LanguageInfo]


class HealthResponse(BaseModel):
    status: str
    model_id: str
    model_loaded: bool
    error: Optional[str] = None
    # Live load info — handy for monitoring / autoscaling triggers.
    pending: int = 0
    max_concurrency: int = MAX_CONCURRENCY
    max_queue: int = MAX_QUEUE
    # Building an espeak voice takes ~2 s and happens in the background after
    # startup. Until a voice is ready, the first request in that language pays
    # for it — so a deploy should wait for `ready` before sending traffic.
    espeak_voices_ready: int = 0
    espeak_voices_total: int = len(SUPPORTED_LANGUAGES)
    ready: bool = False
    # API key checking status. `enforced:false` means /assess is open.
    # Alert on `last_ok_age_s` approaching `stale_grace_s`: past it, cached
    # keys stop being honoured and every request gets a 503.
    control_plane: dict = Field(default_factory=dict)


# --------------------------------------------------------------------------- #
# Endpoints
# --------------------------------------------------------------------------- #

def _assess_sync(
    raw: bytes, word: str, espeak_code: str, lang: str
) -> tuple[float, str, str]:
    """The heavy, fully-blocking pipeline. Runs in a worker thread, never on the
    event loop. Returns (accuracy, predicted_phonemes, reference_phonemes)."""
    samples = decode_audio(raw)               # ffmpeg subprocess (releases GIL)
    ref = reference_phonemes(word, espeak_code)  # cached; espeak on miss
    pred = predict_phonemes(samples)          # torch inference (releases GIL)
    # `lang` enables that language's accent equivalences when scoring.
    accuracy = round(alignment_score(pred, ref, lang) * 100.0, 1)
    return accuracy, pred, ref


@app.post("/assess", response_model=AssessResponse)
async def assess(
    request: Request,
    response: Response,
    audio: UploadFile = File(...),
    word: str = Form(...),
    language: str = Form(...),
) -> AssessResponse:
    global _pending

    # Key, subscription, quota and rate limit — before any CPU is spent, so a
    # refused request costs us nothing. Raises GatewayError (401/402/403/429).
    record = await gateway.authorize(request.headers)

    lang = language.strip().lower()
    if lang not in SUPPORTED_LANGUAGES:
        raise AssessmentError(
            f"Unsupported language '{language}'. "
            f"Supported: {', '.join(SUPPORTED_LANGUAGES)}.",
            400,
        )

    word = word.strip()
    if not word:
        raise AssessmentError("Field 'word' must not be empty.", 400)

    if not state.loaded:
        raise AssessmentError("Model is not loaded yet. Try again shortly.", 503)

    # Backpressure: if the queue is already saturated, shed load immediately with
    # a clean 503 rather than accepting work we can't process (protects memory
    # and keeps latency bounded for the requests we *do* accept).
    if _pending >= MAX_QUEUE:
        raise AssessmentError(
            "Server is at capacity. Please retry in a few seconds.", 503
        )

    # Read the upload with a hard size cap (avoids buffering huge payloads).
    raw = await audio.read()
    if len(raw) > MAX_UPLOAD_BYTES:
        raise AssessmentError(
            f"Audio file too large (> {MAX_UPLOAD_BYTES // (1024 * 1024)} MB).", 413
        )

    espeak_code = SUPPORTED_LANGUAGES[lang]["espeak"]

    _pending += 1
    started = time.perf_counter()
    try:
        # Two gates: the subscription's own slots (what the tier sells) and
        # then the box's MAX_CONCURRENCY, handed out highest tier first. The
        # heavy work runs in a thread so the event loop stays free to accept
        # new connections and serve /health, /static.
        async with gateway.admit(record):
            accuracy, pred, ref = await asyncio.to_thread(
                _assess_sync, raw, word, espeak_code, lang
            )
    except AssessmentError:
        # A rejected clip (silence, noise, unreadable audio) is the caller's
        # problem, not a service failure — count it as rejected, not failed.
        gateway.note(
            record.subscription_id or "", "rejected",
            int((time.perf_counter() - started) * 1000),
        )
        raise
    except Exception:
        gateway.note(
            record.subscription_id or "", "failed",
            int((time.perf_counter() - started) * 1000),
        )
        raise
    finally:
        _pending -= 1

    gateway.note_success(record, int((time.perf_counter() - started) * 1000))
    # Limit headers let a client back off before it earns a 429.
    for header, value in gateway.response_headers(record).items():
        response.headers[header] = value

    return AssessResponse(
        word=word,
        language=lang,
        accuracy=accuracy,
        predicted_phonemes=pred,
        reference_phonemes=ref,
        verdict=verdict_for(accuracy),
    )


@app.get("/languages", response_model=LanguagesResponse)
async def languages() -> LanguagesResponse:
    return LanguagesResponse(
        languages=[
            LanguageInfo(code=code, name=info["name"])
            for code, info in SUPPORTED_LANGUAGES.items()
        ]
    )


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    voices = len(_espeak_backends)
    fully_ready = state.loaded and voices >= len(SUPPORTED_LANGUAGES)
    return HealthResponse(
        status="ok" if fully_ready else "loading",
        model_id=MODEL_ID,
        model_loaded=state.loaded,
        error=state.error,
        pending=_pending,
        max_concurrency=MAX_CONCURRENCY,
        max_queue=MAX_QUEUE,
        espeak_voices_ready=voices,
        espeak_voices_total=len(SUPPORTED_LANGUAGES),
        ready=fully_ready,
        control_plane=gateway.health(),
    )


@app.get("/me")
async def me(request: Request) -> dict:
    """What the caller's key is entitled to: plan, limits, quota, expiry.

    Lets a customer see their own state without an admin — and lets them
    check whether a renewal has landed yet (the service caches keys for a
    minute, so a panel change is not instant here).
    """
    record = await gateway.inspect(request.headers)
    return gateway.describe(record)


# --------------------------------------------------------------------------- #
# Static demo UI
# --------------------------------------------------------------------------- #

app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
async def index() -> FileResponse:
    return FileResponse("static/index.html")
