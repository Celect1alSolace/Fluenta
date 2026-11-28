"""Backend contracts exercised without a GPU or network."""

import base64
import json
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from fastapi.testclient import TestClient
from pydantic import ValidationError

from .ai_service import Pipeline, Transcript, decode_pcm, parse_model_phrase, verbatim_text
from .config import DEMO_CACHE, MAX_UPLOAD_BYTES, ORIGIN, SAMPLE_RATE, WHISPER_FULL, WHISPER_QUANTIZED
from .main import app
from .schemas import PhraseOptions
from .test_pipeline import browser_audio

ENGLISH_SAMPLE = DEMO_CACHE / "act-2.mp3"
VALID_PHRASE = json.dumps(
    {
        "clarified_text": "ClearStage reads my words aloud.",
        "translated_text": "ClearStage so‘zlarimni ovoz chiqarib o‘qiydi.",
        "summary_bullet": "ClearStage reads the speaker’s words aloud.",
        "confidence": "high",
        "detected_language": "en",
    },
    ensure_ascii=False,
)


class ModelTests(unittest.TestCase):
    def test_verbatim_cleanup_keeps_words_and_only_repairs_slide_terms(self):
        self.assertEqual(
            verbatim_text("Uh, we we showed Clear Stage to 17 people.", "We showed ClearStage to 17 people.", "ClearStage"),
            "We showed ClearStage to 17 people.",
        )
        self.assertEqual(
            verbatim_text("Эм, мы показали это 17 гостям.", "Мы представили это 20 гостям.", "20"),
            "мы показали это 17 гостям.",
        )
        self.assertEqual(verbatim_text("Um, we we did it.", "Our team finished it.", ""), "we did it.")
        self.assertEqual(verbatim_text("I had had enough.", "I had enough.", ""), "I had had enough.")
        self.assertEqual(verbatim_text("Um, uh.", "Good morning.", ""), "")

    def test_fenced_json_and_strict_fields(self):
        self.assertEqual(parse_model_phrase("<think>scratch</think>\n" + VALID_PHRASE).confidence, "high")
        self.assertEqual(parse_model_phrase("```json\n" + VALID_PHRASE + "\n```").confidence, "high")
        self.assertEqual(parse_model_phrase("```\n" + VALID_PHRASE + "\n```").confidence, "high")
        for invalid in (
            "Here is your JSON: " + VALID_PHRASE,
            VALID_PHRASE.replace('"high"', "true"),
            VALID_PHRASE.replace('"ClearStage reads the speaker’s words aloud."', "[]"),
            "{}",
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValidationError):
                parse_model_phrase(invalid)

    def test_whisper_fallback_is_retained_and_full_can_be_forced(self):
        transcribe = Mock(side_effect=[KeyError("weight key"), Mock(), Mock()])
        pcm = np.zeros(SAMPLE_RATE, dtype=np.int16)
        with (
            patch.dict("os.environ", {"WHISPER_VARIANT": "auto"}),
            patch("backend.ai_service.whisper_decode", transcribe),
            self.assertLogs("backend.ai_service", level="WARNING"),
        ):
            pipeline = Pipeline()
            pipeline.transcribe(pcm, "")
            pipeline.transcribe(pcm, "")
        self.assertEqual(pipeline.whisper_repo, WHISPER_FULL)
        self.assertEqual(
            [call.args[0] for call in transcribe.call_args_list],
            [WHISPER_QUANTIZED, WHISPER_FULL, WHISPER_FULL],
        )
        transcribe.reset_mock(side_effect=True)
        with (
            patch.dict("os.environ", {"WHISPER_VARIANT": "full"}),
            patch("backend.ai_service.whisper_decode", transcribe),
        ):
            Pipeline().transcribe(pcm, "")
        self.assertEqual(transcribe.call_args.args[0], WHISPER_FULL)

    def test_whisper_defaults_to_english_and_accepts_source_overrides(self):
        pcm = np.zeros(SAMPLE_RATE, dtype=np.int16)
        with patch.dict("os.environ", clear=True), patch("backend.ai_service.whisper_decode") as decode:
            pipeline = Pipeline()
            pipeline.transcribe(pcm, "")
            pipeline.transcribe(pcm, "", "ru")
            pipeline.transcribe(pcm, "", "auto")
        self.assertEqual([call.args[3] for call in decode.call_args_list], ["en", "ru", None])

    def test_silence_and_a_clap_do_not_reach_whisper(self):
        silence = np.zeros(SAMPLE_RATE, dtype=np.int16)
        clap = silence.copy()
        pulse = np.random.default_rng(0).integers(-30_000, 30_000, 800, dtype=np.int16)
        clap[3000:3800] = (pulse * np.linspace(1, 0, len(pulse))).astype(np.int16)
        pipeline = Pipeline()
        with patch.object(pipeline, "transcribe") as transcribe:
            for pcm in (silence, clap):
                result = pipeline.process(browser_audio(pcm, "webm"), PhraseOptions(voice_assist=True))
                self.assertEqual(result.confidence, "low")
                self.assertIsNone(result.summary_bullet)
                self.assertIsNone(result.audio_base64)
        transcribe.assert_not_called()

    def test_invalid_model_json_and_duplicate_bullets(self):
        pipeline = Pipeline()
        tokenizer = Mock()
        pipeline.qwen = (object(), tokenizer)
        options = PhraseOptions(recent_bullets=["One.", "Two.", "Three.", "Four.", "ClearStage reads the speaker's words aloud"])
        generate = Mock(side_effect=["incomplete JSON", VALID_PHRASE])
        with patch.dict(sys.modules, {"mlx_lm": SimpleNamespace(generate=generate, load=Mock())}):
            self.assertEqual(pipeline.clarify("Some speech", "en", options).confidence, "low")
            self.assertIsNone(pipeline.clarify("Some speech", "en", options).summary_bullet)
        messages = tokenizer.apply_chat_template.call_args.args[0]
        self.assertEqual(json.loads(messages[1]["content"])["recent_bullets"], options.recent_bullets[-3:])

    def test_same_language_rejects_rewrites_and_cross_language_requires_translation(self):
        pipeline = Pipeline()
        pipeline.qwen = (object(), Mock())
        payload = json.loads(VALID_PHRASE)
        payload["translated_text"] = None
        russian = {**payload, "clarified_text": "Мы используем три микрофона.", "translated_text": "We use three microphones."}
        revised = {**payload, "clarified_text": "Our team is using 12 microphones.", "summary_bullet": "Microphone usage."}
        generate = Mock(side_effect=list(map(json.dumps, (revised, russian, payload))))
        tokenizer = pipeline.qwen[1]
        with patch.dict(sys.modules, {"mlx_lm": SimpleNamespace(generate=generate, load=Mock())}):
            same_language = pipeline.clarify("Um, we're using 12 microphones.", "en", PhraseOptions(tone="keynote"))
            translated_to_english = pipeline.clarify("Мы используем три микрофона.", "ru", PhraseOptions())
            missing_translation = pipeline.clarify(payload["clarified_text"], "en", PhraseOptions(target_language="uz"))
        self.assertEqual(same_language.translated_text, "we're using 12 microphones.")
        self.assertIsNone(same_language.summary_bullet)
        self.assertEqual(translated_to_english.translated_text, "We use three microphones.")
        self.assertEqual(translated_to_english.clarified_text, russian["clarified_text"])
        first_call = tokenizer.apply_chat_template.call_args_list[0]
        self.assertFalse(first_call.kwargs["enable_thinking"])
        self.assertNotIn("translation_tone", json.loads(first_call.args[0][1]["content"]))
        self.assertEqual(missing_translation.confidence, "low")


class APITests(unittest.TestCase):
    def setUp(self):
        patcher = patch.object(Pipeline, "warm_up")
        patcher.start()
        self.addCleanup(patcher.stop)
        self.client = self.enterContext(TestClient(app))
        self.client.portal.call(self.wait_for_warmup)

    @staticmethod
    async def wait_for_warmup():
        await app.state.warmup

    def test_browser_uploads_and_tts_failure(self):
        audio = decode_pcm(ENGLISH_SAMPLE.read_bytes())
        transcribed = Transcript("ClearStage reads my words aloud.", "en", 0.01, -0.15)
        with (
            patch.object(Pipeline, "transcribe", return_value=transcribed) as transcribe,
            patch.object(Pipeline, "clarify", return_value=parse_model_phrase(VALID_PHRASE)),
            patch.object(Pipeline, "synthesize", side_effect=RuntimeError("simulated TTS error")),
            self.assertLogs("backend.ai_service", level="ERROR"),
        ):
            for container in ("webm", "mp4"):
                response = self.client.post(
                    "/api/process-audio",
                    files={"audio": (f"phrase.{container}", browser_audio(audio, container), f"audio/{container}")},
                    data={
                        "voice_assist": "true", "target_language": "uz", "source_language": "ru",
                        "recent_bullets": '["First bullet"]', "slide_context": "ClearStage", "tone": "natural",
                        "speaker_profile": '{"preset":"braces"}', "tts_engine": "omnivoice", "voice_preset": "keynote_male",
                    },
                )
                self.assertEqual(response.status_code, 200, response.text)
                parsed = response.json()
                self.assertEqual(parsed["confidence"], "high")
                self.assertEqual(parsed["summary_bullet"], "ClearStage reads the speaker’s words aloud.")
                self.assertIsNone(parsed["audio_base64"])
                self.assertIsNone(parsed["audio_mime"])
                self.assertEqual(transcribe.call_args.args[2], "ru")

    def test_invalid_uploads(self):
        path = "/api/process-audio"
        for expected, contents, mime, data in (
            (415, b"audio", "audio/mpeg", {}),
            (413, b"\0" * MAX_UPLOAD_BYTES, "audio/webm", {}),
            (422, b"audio", "audio/webm", {"recent_bullets": '["1","2","3","4","5","6"]'}),
            (422, b"audio", "audio/webm", {"speaker_profile": "invalid JSON"}),
        ):
            with self.subTest(expected=expected, data=data):
                response = self.client.post(path, files={"audio": ("phrase", contents, mime)}, data=data)
                self.assertEqual(response.status_code, expected, response.text)

    def test_offline_cache_with_models_unloaded(self):
        status = self.client.get("/api/health").json()
        self.assertEqual(status["active_provider"], "local")
        self.assertEqual(status["models_loaded"]["whisper"]["status"], "pending")
        presets = self.client.get("/api/demo-presets").json()
        self.assertEqual([preset["id"] for preset in presets], ["act-1", "act-2", "act-3"])
        for index, preset in enumerate(presets):
            response = self.client.post(f"/api/demo-presets/play/{preset['id']}")
            self.assertEqual(response.status_code, 200, response.text)
            audio = response.json()["audio_base64"]
            if index == 0:
                self.assertIsNone(audio)
            else:
                self.assertTrue(np.any(decode_pcm(base64.b64decode(audio, validate=True))))

    def test_stage_snapshot_replay_and_playback_reset(self):
        headers = {"Origin": ORIGIN}
        with self.client.websocket_connect("/ws/stage", headers=headers) as viewer:
            self.assertIsNone(viewer.receive_json()["latest_sentence"])
            with self.client.websocket_connect("/ws/stage?role=presenter", headers=headers) as presenter:
                presenter.receive_json()
                presenter.send_json({"latest_sentence": "ClearStage is local.", "speaking": True})
                snapshot = viewer.receive_json()
                self.assertEqual(snapshot["latest_sentence"], "ClearStage is local.")
                with self.client.websocket_connect("/ws/stage", headers=headers) as joined:
                    self.assertEqual(joined.receive_json(), snapshot)
            self.assertFalse(viewer.receive_json()["speaking"])

    def test_visibility_sync_is_independent_of_clearing_the_session(self):
        headers = {"Origin": ORIGIN}
        with (
            self.client.websocket_connect("/ws/stage?role=presenter", headers=headers) as presenter,
            self.client.websocket_connect("/ws/stage?role=overlay", headers=headers) as overlay,
        ):
            presenter.receive_json()
            overlay.receive_json()
            presenter.send_json({"latest_sentence": "ClearStage is local.", "bullets": ["ClearStage runs locally."]})
            self.assertEqual(overlay.receive_json()["latest_sentence"], "ClearStage is local.")
            presenter.send_json({"hud_visible": False})
            self.assertFalse(presenter.receive_json()["hud_visible"])
            self.assertFalse(overlay.receive_json()["hud_visible"])
            presenter.send_json({"latest_sentence": None, "bullets": [], "hud_visible": True})
            cleared = overlay.receive_json()
            self.assertIsNone(cleared["latest_sentence"])
            self.assertEqual(cleared["bullets"], [])
            self.assertFalse(cleared["hud_visible"])
            overlay.send_json({"hud_visible": True})
            self.assertTrue(overlay.receive_json()["hud_visible"])
            self.assertTrue(presenter.receive_json()["hud_visible"])


if __name__ == "__main__":
    unittest.main()
