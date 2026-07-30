"""Measure each stage of /assess on *this* machine and say what to turn on.

Run it on the server the service actually runs on — the right settings depend on
the CPU, and numbers from a laptop do not transfer:

    .venv/bin/python bench_pipeline.py                        # synthetic clip
    .venv/bin/python bench_pipeline.py rec.wav hello en-us    # a real recording

Pass a real recording whenever you can. Timings are the same either way, but the
"phonemes agree" checks are only meaningful on real speech: the synthetic
fallback clip comes from espeak-ng, a formant synthesizer, and wav2vec2 scores
it poorly no matter what the settings are.
"""

from __future__ import annotations

import logging
import os
import subprocess
import sys
import time

import numpy as np

# The hub client and its HTTP layer are chatty on import; we want the table.
for noisy in ("httpx", "huggingface_hub", "urllib3", "filelock"):
    logging.getLogger(noisy).setLevel(logging.WARNING)

# Import the service itself, so we benchmark the code that actually runs.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import app  # noqa: E402  (sets up espeak discovery on import)
import torch  # noqa: E402
from phonetics import alignment_score, normalize_phonemes  # noqa: E402

SR = app.TARGET_SR


def synthetic_wav(word: str) -> bytes:
    """Fallback test clip. espeak-ng is already a dependency of the service."""
    path = f"/tmp/bench_{word}.wav"
    subprocess.run(
        ["espeak-ng", "-v", "en-us", "-w", path, word],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    with open(path, "rb") as fh:
        return fh.read()


def _once(fn) -> float:
    started = time.perf_counter()
    fn()
    return time.perf_counter() - started


def best_of(fn, n: int = 5) -> float:
    """Best-of-n wall time in ms (best, not mean: it is the least noisy)."""
    fn()
    return min(_once(fn) for _ in range(n)) * 1000.0


def main() -> None:
    audio_path = sys.argv[1] if len(sys.argv) > 1 else None
    word = sys.argv[2] if len(sys.argv) > 2 else "hello"
    lang = sys.argv[3] if len(sys.argv) > 3 else "en-us"
    espeak_code = app.SUPPORTED_LANGUAGES[lang]["espeak"]

    if audio_path:
        with open(audio_path, "rb") as fh:
            raw = fh.read()
        source = audio_path
    else:
        raw = synthetic_wav(word)
        source = "synthetic espeak-ng clip (pass a real .wav for meaningful "
        source += "phoneme comparisons)"

    print(f"cores={app.CPU_COUNT}  torch={torch.__version__}  "
          f"quantized_engines={list(torch.backends.quantized.supported_engines)}")
    print(f"settings: MAX_CONCURRENCY={app.MAX_CONCURRENCY} "
          f"TORCH_THREADS={app.TORCH_THREADS} "
          f"QUANTIZE_INT8={app.QUANTIZE_INT8} TRIM_SILENCE={app.TRIM_SILENCE}")
    print(f"audio: {source}\nword: {word!r} ({lang})\n")

    torch.set_grad_enabled(False)
    torch.set_num_threads(app.TORCH_THREADS)

    # ── stage 1: ffmpeg decode ───────────────────────────────────────────── #
    t_decode = best_of(lambda: app.decode_audio(raw))
    audio = app.decode_audio(raw)
    print(f"1. ffmpeg decode + condition   {t_decode:8.1f} ms   "
          f"({len(audio) / SR:.2f}s of audio reaches the model)")

    # ── stage 2: reference phonemes ──────────────────────────────────────── #
    # The service builds every voice at startup (prewarm_espeak, in a background
    # thread), so do that here too — otherwise we would be timing the one-off
    # backend construction instead of what a request actually pays.
    t_build = _once(lambda: app.prewarm_espeak()) * 1000
    app.reference_phonemes.cache_clear()
    t_new = _once(lambda: app.reference_phonemes(word, espeak_code)) * 1000
    t_cached = best_of(lambda: app.reference_phonemes(word, espeak_code))
    print(f"2. espeak voices, all {len(app.SUPPORTED_LANGUAGES)}      "
          f"{t_build:8.1f} ms   startup only, in the background")
    print(f"   reference phonemes, new word{t_new:8.1f} ms")
    print(f"   reference phonemes, cached  {t_cached:8.1f} ms")
    if t_new > 500:
        print("   !! a new word should cost ~0 ms once the voices are built — "
              "check that prewarm_espeak() ran (it is logged at startup).")

    # ── stage 3: model load + inference ──────────────────────────────────── #
    from transformers import AutoModelForCTC, AutoProcessor

    started = time.perf_counter()
    processor = AutoProcessor.from_pretrained(app.MODEL_ID)
    fp32 = AutoModelForCTC.from_pretrained(app.MODEL_ID)
    fp32.eval()
    fp32.config.apply_spec_augment = False
    fp32.config.layerdrop = 0.0
    print(f"\n   (model load, startup only:  {time.perf_counter() - started:.1f} s)")

    def predict(model, data):
        inputs = processor(data, sampling_rate=SR, return_tensors="pt", padding=True)
        with torch.inference_mode():
            logits = model(inputs.input_values).logits
        return normalize_phonemes(processor.batch_decode(torch.argmax(logits, -1))[0])

    out_fp32 = predict(fp32, audio)
    t_fp32 = best_of(lambda: predict(fp32, audio), n=3)
    print(f"3. wav2vec2 inference (fp32)   {t_fp32:8.1f} ms   -> {out_fp32}")

    for threads in sorted({1, 2, 4, app.CPU_COUNT}):
        if threads > app.CPU_COUNT:
            continue
        torch.set_num_threads(threads)
        t = best_of(lambda: predict(fp32, audio), n=3)
        mark = "  <- current" if threads == app.TORCH_THREADS else ""
        print(f"     TORCH_THREADS={threads:<3d}          {t:8.1f} ms{mark}")
    torch.set_num_threads(app.TORCH_THREADS)

    print(f"\n   a warm request costs        {t_decode + t_cached + t_fp32:8.1f} ms")

    # ── recommendation: int8 ─────────────────────────────────────────────── #
    print("\n── QUANTIZE_INT8 ──")
    try:
        import torch.nn as nn

        engines = [e for e in torch.backends.quantized.supported_engines if e != "none"]
        if engines:
            torch.backends.quantized.engine = engines[-1]
        int8 = torch.quantization.quantize_dynamic(fp32, {nn.Linear}, dtype=torch.qint8)
        int8.eval()
        out_int8 = predict(int8, audio)
        t_int8 = best_of(lambda: predict(int8, audio), n=3)
        agreement = alignment_score(out_int8, out_fp32, lang) * 100
        print(f"   fp32 {t_fp32:7.1f} ms  ->  int8 {t_int8:7.1f} ms "
              f"({t_fp32 / t_int8:.2f}x), phonemes {agreement:.0f}% same")
        if t_int8 < t_fp32 * 0.95:
            print(f"   => ENABLE it: {t_fp32 - t_int8:.0f} ms faster per request, "
                  f"and ~1 GB less RAM.")
        else:
            print("   => leave it OFF for speed on this CPU. Enable it anyway if the "
                  "box is short on RAM (fp32 weights ~1.3 GB vs int8 ~0.33 GB) — "
                  "swapping costs far more than these milliseconds.")
    except Exception as exc:  # noqa: BLE001
        print(f"   unavailable here ({type(exc).__name__}: {exc}) — leave it OFF.")

    # ── recommendation: trim ─────────────────────────────────────────────── #
    print("\n── TRIM_SILENCE ──")
    # `audio` already went through condition_audio, so strip the PAD_S it added
    # back off before simulating a user who held the button far too long.
    pad = int(SR * app.PAD_S)
    speech = audio[pad:len(audio) - pad] if len(audio) > 2 * pad else audio
    long_clip = np.concatenate([
        np.zeros(int(SR * 0.7), dtype=np.float32), speech,
        np.zeros(int(SR * 1.8), dtype=np.float32)]).astype(np.float32)
    padded = np.concatenate([
        np.zeros(pad, dtype=np.float32), long_clip,
        np.zeros(pad, dtype=np.float32)]).astype(np.float32)
    trimmed = np.concatenate([
        np.zeros(pad, dtype=np.float32), app.trim_silence(long_clip),
        np.zeros(pad, dtype=np.float32)]).astype(np.float32)

    out_pad, out_trim = predict(fp32, padded), predict(fp32, trimmed)
    t_pad = best_of(lambda: predict(fp32, padded), n=3)
    t_trim = best_of(lambda: predict(fp32, trimmed), n=3)
    agreement = alignment_score(out_trim, out_pad, lang) * 100
    print(f"   {len(padded) / SR:.2f}s {t_pad:7.1f} ms  ->  "
          f"{len(trimmed) / SR:.2f}s {t_trim:7.1f} ms ({t_pad / t_trim:.2f}x)")
    print(f"   phonemes: {out_pad!r}  ->  {out_trim!r}  ({agreement:.0f}% same)")
    print("   => worth enabling if your users record clips much longer than the "
          "word.\n      Trimming changes the feature-normalisation window, so "
          "re-check your\n      verdict thresholds against real recordings first.")


if __name__ == "__main__":
    main()
