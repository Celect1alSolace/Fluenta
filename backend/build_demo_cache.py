"""Fetch studio voices for the fixed demo script, then bundle them locally.

Run from the workspace root with .venv/bin/python -m backend.build_demo_cache.
"""

import argparse
import asyncio
import base64
from pathlib import Path
from tempfile import NamedTemporaryFile

from .config import DEMO_CACHE
from .demo import PRESETS, play_demo
from .schemas import ModelPhrase, PhraseResult, Timings
from .tts_service import SpeechSynthesizer

ENGLISH_TTS = "ClearStage reads my words aloud in a studio voice."
UZBEK_SOURCE = "The audience can follow the talk in Uzbek."
SCRIPT = (
    (
        "ClearStage, uh, turns short phrases into slide summaries.",
        ModelPhrase(
            clarified_text="ClearStage turns short phrases into slide summaries.",
            translated_text="ClearStage turns short phrases into slide summaries.",
            summary_bullet="Short phrases become slide summaries.",
            detected_language="en",
            confidence="high",
        ),
    ),
    (
        "ClearStage reads my, um, words out loud in a studio voice.",
        ModelPhrase(
            clarified_text=ENGLISH_TTS,
            translated_text=ENGLISH_TTS,
            summary_bullet="Studio speech reads the clarified phrase aloud.",
            detected_language="en",
            confidence="high",
        ),
    ),
    (
        "The audience can, uh, follow the talk in Uzbek.",
        ModelPhrase(
            clarified_text=UZBEK_SOURCE,
            translated_text="Tomoshabinlar taqdimotni o‘zbek tilida kuzatishi mumkin.",
            summary_bullet="Taqdimotni o‘zbek tilida kuzatish mumkin.",
            detected_language="en",
            confidence="high",
        ),
    ),
)


def replace_file(path: Path, content: bytes) -> None:
    with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        temporary_path = Path(temp.name)
        try:
            temp.write(content)
            temp.close()
            temporary_path.chmod(0o644)
            temporary_path.replace(path)
        finally:
            temporary_path.unlink(missing_ok=True)


async def build() -> None:
    tts = SpeechSynthesizer()
    assets = {}
    for preset, (raw, phrase) in zip(PRESETS, SCRIPT, strict=True):
        if preset.voice_assist:
            assets[f"{preset.id}.mp3"] = await tts.edge_mp3(
                phrase.translated_text, preset.target_language, preset.voice_preset
            )
        result = PhraseResult(
            **phrase.model_dump(),
            raw_transcript=raw,
            audio_base64=None,
            audio_mime=None,
            latency_ms=Timings(ai=0, tts=0, total=0),
        )
        payload = result.model_dump_json(exclude={"audio_base64", "audio_mime"}, indent=2)
        assets[f"{preset.id}.json"] = (payload + "\n").encode("utf-8")

    DEMO_CACHE.mkdir(parents=True, exist_ok=True)
    for name, content in assets.items():
        replace_file(DEMO_CACHE / name, content)
        print(f"Wrote {name} ({len(content):,} bytes)")


def verify() -> None:
    from .ai_service import decode_pcm

    for preset, (_, script) in zip(PRESETS, SCRIPT, strict=True):
        result = play_demo(preset)
        if result.confidence == "low" or result.translated_text != script.translated_text:
            raise ValueError(f"{preset.id} does not match its demo script")
        if preset.voice_assist:
            if not result.audio_base64 or not decode_pcm(base64.b64decode(result.audio_base64, validate=True)).any():
                raise ValueError(f"{preset.id} has no playable audio")
        print(f"Verified {preset.id} ({'MP3' if preset.voice_assist else 'silent'})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Verify the bundled acts without network access")
    if parser.parse_args().verify:
        verify()
    else:
        asyncio.run(build())
