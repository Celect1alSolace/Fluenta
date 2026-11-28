"""Static metadata and offline playback for the three scripted acts."""

import base64
import json
from dataclasses import dataclass

from .config import DEMO_CACHE
from .schemas import Language, PhraseResult, VoicePreset


@dataclass(frozen=True)
class DemoPreset:
    id: str
    title: str
    target_language: Language
    voice_assist: bool
    voice_preset: VoicePreset = "keynote_male"


PRESETS = (
    DemoPreset("act-1", "Silent Summary", "en", False),
    DemoPreset("act-2", "Clarified English", "en", True),
    DemoPreset("act-3", "Live Translation to Uzbek", "uz", True),
)


def play_demo(preset: DemoPreset) -> PhraseResult:
    with (DEMO_CACHE / f"{preset.id}.json").open(encoding="utf-8") as file:
        payload = json.load(file)
    if preset.voice_assist:
        mp3 = (DEMO_CACHE / f"{preset.id}.mp3").read_bytes()
        if not mp3:
            raise ValueError("Demo audio is empty")
        payload["audio_base64"] = base64.b64encode(mp3).decode("ascii")
        payload["audio_mime"] = "audio/mpeg"
    else:
        payload["audio_base64"] = None
        payload["audio_mime"] = None
    return PhraseResult.model_validate(payload)
