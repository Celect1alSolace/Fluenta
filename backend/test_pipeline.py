"""Benchmark both stage languages with cached speech or a rehearsal recording.

.venv/bin/python -m backend.test_pipeline
.venv/bin/python -m backend.test_pipeline --sample /path/to/rehearsal.webm
"""

import argparse
import base64
import io
import os
import statistics
import subprocess
import sys
from pathlib import Path

import av
import numpy as np

from .ai_service import FastPipeline, Pipeline, decode_pcm
from .config import DEMO_CACHE, SAMPLE_RATE
from .schemas import FastPhraseOptions, PhraseOptions


def browser_audio(pcm: np.ndarray, container_format: str) -> bytes:
    """Encode test speech with the codecs Chrome uses for these containers."""
    output = io.BytesIO()
    codec = "libopus" if container_format == "webm" else "aac"
    with av.open(output, "w", format=container_format) as container:
        stream = container.add_stream(codec, rate=SAMPLE_RATE)
        stream.layout = "mono"
        frame = av.AudioFrame.from_ndarray(pcm.reshape(1, -1), format="s16", layout="mono")
        frame.sample_rate = SAMPLE_RATE
        for packet in stream.encode(frame):
            container.mux(packet)
        for packet in stream.encode(None):
            container.mux(packet)
    return output.getvalue()


def benchmark(target: str, args: argparse.Namespace) -> int:
    pcm = decode_pcm(args.sample.read_bytes())
    clip = browser_audio(pcm, "webm")
    mode = "Mode 1 EN" if target == "fast" else f"Mode 2 EN → {target.upper()}"
    print(f"\n{mode} with {len(pcm) / SAMPLE_RATE:.2f}s of WebM/Opus speech", flush=True)
    pipeline = Pipeline()
    fast = FastPipeline(pipeline) if target == "fast" else None
    if fast:
        fast_options = FastPhraseOptions(voice_assist=True, slide_context=args.slide_context)
    else:
        options = PhraseOptions(voice_assist=True, target_language=target, slide_context=args.slide_context)
    measurements = []
    for _ in range(args.warm_runs + 1):
        result = fast.process(clip, fast_options) if fast else pipeline.process(clip, options)
        playable = False
        if result.audio_base64 and result.audio_mime == "audio/mpeg":
            decoded = decode_pcm(base64.b64decode(result.audio_base64, validate=True))
            playable = bool(np.any(decoded))
        measurements.append((result, playable))

    cold, cold_playable = measurements[0]
    warm = measurements[1:]
    engine = fast.tts.status["engine"] if fast else "OmniVoice"
    print(f"Whisper {pipeline.whisper_repo}, TTS {engine}")
    if fast and fast.tts.voices:
        print(f"Verified Kokoro voices: {fast.tts.voices}")
    print(f"Confidence {cold.confidence}, source language {cold.detected_language}")
    print(f"Transcript: {cold.raw_transcript}")
    print(f"Output: {cold.translated_text}")
    print(f"Cold MP3 playable: {cold_playable}")
    print(f"Warm MP3s playable: {sum(playable for _, playable in warm)}/{len(warm)}")
    print("Metric     Cold ms   Warm median ms    Warm range ms")
    for key in ("asr" if fast else "ai", "tts", "total"):
        cold_ms = getattr(cold.latency_ms, key)
        runs = [getattr(result.latency_ms, key) for result, _ in warm]
        print(f"{key.upper():<8} {cold_ms:>9} {statistics.median(runs):>16} {min(runs):>8}–{max(runs)}")

    success = all(result.confidence != "low" and playable for result, playable in measurements)
    if target == "uz" and args.uzbek_sample:
        uzbek_clip = browser_audio(decode_pcm(args.uzbek_sample.read_bytes()), "mp4")
        result = pipeline.process(uzbek_clip, PhraseOptions(target_language="uz", source_language="auto"))
        print(f"Uzbek MP4 input smoke check: language={result.detected_language}, confidence={result.confidence}")
        print(f"Uzbek transcript: {result.raw_transcript}")
        success &= result.detected_language == "uz" and result.confidence != "low"
    return 0 if success else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", type=Path, default=DEMO_CACHE / "act-2.mp3")
    parser.add_argument("--uzbek-sample", type=Path, help="Also check automatic detection of a separate Uzbek input sample")
    parser.add_argument("--slide-context", default="ClearStage, studio voice, slide summary")
    parser.add_argument("--warm-runs", type=int, default=5)
    parser.add_argument("--target", choices=("fast", "en", "uz"), help="Run just one target in this process")
    args = parser.parse_args()
    if args.warm_runs < 1:
        parser.error("--warm-runs must be at least 1")
    for sample in (args.sample, args.uzbek_sample):
        if sample is not None and not sample.is_file():
            parser.error(f"No audio sample at {sample}. Build the demo cache or supply a sample path.")

    if args.target:
        return benchmark(args.target, args)

    statuses = []
    for target in ("fast", "en", "uz"):
        command = [
            sys.executable, "-m", "backend.test_pipeline", "--target", target,
            "--sample", str(args.sample),
            "--warm-runs", str(args.warm_runs), "--slide-context", args.slide_context,
        ]
        if target == "uz" and args.uzbek_sample:
            command.extend(("--uzbek-sample", str(args.uzbek_sample)))
        statuses.append(subprocess.run(command, check=False).returncode)
    return int(any(statuses))


if __name__ == "__main__":
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    raise SystemExit(main())
