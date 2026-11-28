"""Offline OmniVoice and explicitly selected Edge synthesis."""

import asyncio
from contextlib import aclosing
from importlib.metadata import version

import lameenc
import numpy as np

from .config import OMNIVOICE, require_model
from .schemas import Language, PhraseOptions, VoicePreset

EDGE_TTS_VERSION = version("edge-tts")
EDGE_VOICES = {
    "en": {
        "keynote_male": ("en-US-AndrewMultilingualNeural", "en-US-GuyNeural"),
        "warm_female": ("en-US-AvaMultilingualNeural", "en-US-JennyNeural"),
        "british_studio": ("en-GB-RyanNeural", "en-US-AndrewMultilingualNeural", "en-US-GuyNeural"),
        "local_auto": ("en-US-GuyNeural", "en-US-AndrewMultilingualNeural"),
    },
    "ru": {
        "keynote_male": ("ru-RU-DmitryNeural", "ru-RU-SvetlanaNeural"),
        "warm_female": ("ru-RU-SvetlanaNeural", "ru-RU-DmitryNeural"),
        "british_studio": ("ru-RU-DmitryNeural", "ru-RU-SvetlanaNeural"),
        "local_auto": ("ru-RU-DmitryNeural", "ru-RU-SvetlanaNeural"),
    },
    "uz": {
        "keynote_male": ("uz-UZ-SardorNeural", "uz-UZ-MadinaNeural"),
        "warm_female": ("uz-UZ-MadinaNeural", "uz-UZ-SardorNeural"),
        "british_studio": ("uz-UZ-SardorNeural", "uz-UZ-MadinaNeural"),
        "local_auto": ("uz-UZ-SardorNeural", "uz-UZ-MadinaNeural"),
    },
}
VOICE_DESIGNS = {
    "keynote_male": "male, middle-aged, low pitch",
    "warm_female": "female, young adult, moderate pitch",
    "british_studio": "male, young adult, low pitch",
    "local_auto": None,
}


def encode_mp3(samples: np.ndarray, sample_rate: int) -> bytes:
    if samples.ndim != 1 or samples.size == 0 or not np.isfinite(samples).all():
        raise ValueError("TTS returned invalid samples")
    pcm = np.round(np.clip(samples, -1, 1) * 32767).astype("<i2")
    encoder = lameenc.Encoder()
    encoder.set_in_sample_rate(sample_rate)
    encoder.set_channels(1)
    encoder.set_bit_rate(64)
    encoder.set_quality(3)
    return encoder.encode(pcm.tobytes()) + encoder.flush()


class SpeechSynthesizer:
    def __init__(self) -> None:
        self.model = None
        self.edge_catalogue: set[str] | None = None

    def load_local(self) -> None:
        if self.model is None:
            from omnivoice.mlx import OmniVoiceMLX

            self.model = OmniVoiceMLX.from_pretrained(require_model(OMNIVOICE))

    def local_mp3(self, text: str, language: Language, preset: VoicePreset) -> bytes:
        self.load_local()
        instruct = VOICE_DESIGNS[preset]
        if language == "en" and preset == "british_studio":
            instruct += ", british accent"
        samples = self.model.generate(text=text, language=language, instruct=instruct, num_step=16)[0]
        return encode_mp3(samples, self.model.sampling_rate)

    async def edge_mp3(self, text: str, language: Language, preset: VoicePreset) -> bytes:
        import edge_tts
        from edge_tts.exceptions import NoAudioReceived

        async with asyncio.timeout(8):
            if self.edge_catalogue is None:
                self.edge_catalogue = {voice["ShortName"] for voice in await edge_tts.list_voices()}
            for name in EDGE_VOICES[language][preset]:
                if name not in self.edge_catalogue:
                    continue
                try:
                    stream = edge_tts.Communicate(text, name).stream()
                    async with aclosing(stream):
                        mp3 = b"".join([chunk["data"] async for chunk in stream if chunk["type"] == "audio"])
                except NoAudioReceived:
                    continue
                if mp3:
                    return mp3
        raise RuntimeError(f"No Edge TTS audio available for {language}")

    def synthesize(self, text: str, options: PhraseOptions) -> bytes:
        if options.tts_engine == "edge":
            return asyncio.run(self.edge_mp3(text, options.target_language, options.voice_preset))
        return self.local_mp3(text, options.target_language, options.voice_preset)
