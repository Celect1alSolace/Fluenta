"""English-only Kokoro synthesis with offline alternatives for Mode 1."""

import logging
from collections.abc import Callable
from importlib.util import find_spec
from pathlib import Path

import numpy as np

from .config import KOKORO, OMNIVOICE, require_model
from .schemas import FastVoicePreset
from .tts_service import SpeechSynthesizer, encode_mp3

LOG = logging.getLogger(__name__)
VOICES = {
    "keynote_male": ("am_michael",),
    "warm_female": ("af_heart",),
    "british_studio": ("bm_george",),
    "clear_narrator": ("am_fenrir", "am_adam"),
}


def kokoro_generator(path: str) -> tuple[set[str], Callable[[str, str], np.ndarray]]:
    from kokoro_mlx import KokoroTTS

    tts = KokoroTTS.from_pretrained(path)
    return set(tts.list_voices()), lambda text, voice: tts.generate(text, voice=voice, sample_rate=24_000).audio


def mlx_audio_generator(path: str) -> tuple[set[str], Callable[[str, str], np.ndarray]]:
    from mlx_audio.tts.utils import load_model

    model = load_model(path)
    voices = {file.stem for file in (Path(path) / "voices").glob("*.safetensors")}

    def synthesize(text: str, voice: str) -> np.ndarray:
        return np.concatenate([
            np.asarray(result.audio, dtype=np.float32)
            for result in model.generate(text, voice=voice, lang_code=voice[0])
        ])

    return voices, synthesize


class FastSpeechSynthesizer:
    def __init__(self, fallback: SpeechSynthesizer) -> None:
        self.fallback = fallback
        self.status = {"status": "pending", "checkpoint": KOKORO, "engine": None}
        self.voices: dict[str, str] = {}
        self.generate: Callable[[str, str], np.ndarray] | None = None

    def _load_and_speak(self, text: str, preset: FastVoicePreset) -> bytes:
        if find_spec("en_core_web_sm") is None:
            LOG.warning("Kokoro's English pronunciation data is missing. Run ./start.sh --setup to install it.")
            return self._offline_fallback(text, preset)
        for engine, load in (("kokoro-mlx", kokoro_generator), ("mlx-audio", mlx_audio_generator)):
            try:
                voices, generate = load(require_model(KOKORO))
                mapping = {
                    key: next(voice for voice in candidates if voice in voices)
                    for key, candidates in VOICES.items()
                }
                audio = encode_mp3(generate(text, mapping[preset]), 24_000)
            except Exception:
                LOG.info("Could not initialize %s for Mode 1", engine, exc_info=True)
                continue
            self.voices = mapping
            self.generate = generate
            self.status = {"status": "ready", "checkpoint": KOKORO, "engine": engine}
            return audio
        return self._offline_fallback(text, preset)

    def _offline_fallback(self, text: str, preset: FastVoicePreset) -> bytes:
        self.generate = None
        self.status = {"status": "fallback", "checkpoint": OMNIVOICE, "engine": "omnivoice"}
        try:
            return self.fallback.local_mp3(text, "en", "local_auto" if preset == "clear_narrator" else preset)
        except Exception:
            self.status = {"status": "error", "checkpoint": OMNIVOICE, "engine": "omnivoice"}
            raise

    def speak(self, text: str, preset: FastVoicePreset) -> bytes:
        if self.generate is not None:
            return encode_mp3(self.generate(text, self.voices[preset]), 24_000)
        if self.status["engine"] == "omnivoice":
            return self._offline_fallback(text, preset)
        self.status = {"status": "loading", "checkpoint": KOKORO, "engine": None}
        return self._load_and_speak(text, preset)
