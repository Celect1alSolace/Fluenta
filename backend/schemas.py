"""The audio API and the audience-facing stage snapshot."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

Language = Literal["en", "ru", "uz"]
SourceLanguage = Literal["en", "ru", "uz", "auto"]
VoicePreset = Literal["keynote_male", "warm_female", "british_studio", "local_auto"]
FastVoicePreset = Literal["keynote_male", "warm_female", "british_studio", "clear_narrator"]
Tone = Literal["natural", "keynote", "simple"]
Engine = Literal["omnivoice", "edge"]
Confidence = Literal["high", "medium", "low"]
Bullet = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=220)]
Sentence = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=600)]
LanguageCode = Annotated[str, StringConstraints(pattern=r"^[a-z]{2,3}$")]


class SpeakerProfile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    preset: Literal["braces", "fast_mumbled", "heavy_accent", "custom"] = "braces"
    notes: str = Field(default="", max_length=400)


class PhraseOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")

    voice_assist: bool = False
    target_language: Language = "en"
    source_language: SourceLanguage | None = None
    voice_preset: VoicePreset = "keynote_male"
    tone: Tone = "natural"
    tts_engine: Engine = "omnivoice"
    slide_context: str = Field(default="", max_length=600)
    speaker_profile: SpeakerProfile = Field(default_factory=SpeakerProfile)
    recent_bullets: list[Bullet] = Field(default_factory=list, max_length=5)
    recent_spoken_texts: list[Sentence] = Field(default_factory=list, max_length=2)


class ModelPhrase(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    clarified_text: Sentence | None
    translated_text: Sentence | None
    summary_bullet: Bullet | None
    confidence: Confidence
    detected_language: LanguageCode

    @model_validator(mode="after")
    def require_accepted_text(self) -> "ModelPhrase":
        if self.confidence != "low" and self.clarified_text is None:
            raise ValueError("Accepted phrases need clarified text")
        return self


class Timings(BaseModel):
    ai: int = Field(ge=0)
    tts: int = Field(ge=0)
    total: int = Field(ge=0)


class PhraseResult(ModelPhrase):
    raw_transcript: str
    echo_filtered: bool = False
    audio_base64: str | None
    audio_mime: Literal["audio/mpeg"] | None
    latency_ms: Timings


class FastPhraseOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")

    voice_assist: bool = False
    voice_preset: FastVoicePreset = "keynote_male"
    slide_context: str = Field(default="", max_length=600)
    recent_bullets: list[Bullet] = Field(default_factory=list, max_length=5)
    recent_spoken_texts: list[Sentence] = Field(default_factory=list, max_length=2)


class FastTimings(BaseModel):
    asr: int = Field(ge=0)
    tts: int = Field(ge=0)
    total: int = Field(ge=0)


class FastPhraseResult(ModelPhrase):
    raw_transcript: str
    echo_filtered: bool = False
    detected_language: Literal["en"] = "en"
    summary_bullet: None = None
    audio_base64: str | None
    audio_mime: Literal["audio/mpeg"] | None
    latency_ms: FastTimings


class RepairStrip(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    raw: Sentence
    clarified: Sentence


class HudVisibility(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    hud_visible: bool


class StageSnapshot(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    latest_sentence: Sentence | None = None
    bullets: list[Bullet] = Field(default_factory=list, max_length=5)
    speaking: bool = False
    repair: RepairStrip | None = None
    opacity: float = Field(default=0.85, ge=0.25, le=1)
    compact: bool = False
    hud_visible: bool = True


class FastStageUpdate(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    fast_stage: StageSnapshot
    demo_bullet: Bullet | None = None
    clear_bullets: bool = False
