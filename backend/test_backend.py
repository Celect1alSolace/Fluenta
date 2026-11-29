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

from .ai_service import FastPipeline, Pipeline, Transcript, decode_pcm, matches_speaker_echo, parse_model_phrase, reliable_transcript, verbatim_text
from .config import DEMO_CACHE, MAX_UPLOAD_BYTES, ORIGIN, SAMPLE_RATE, WHISPER_FULL, WHISPER_QUANTIZED
from .main import app
from .schemas import FastPhraseOptions, PhraseOptions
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
    def test_generic_whisper_signoffs_need_clear_speech(self):
        quiet = np.full(SAMPLE_RATE, 120, dtype=np.int16)
        loud = np.full(SAMPLE_RATE, 600, dtype=np.int16)
        for text in ("Stories.", "Thank you!", "Thanks for watching.", "Bye.", "You."):
            with self.subTest(text=text):
                self.assertFalse(reliable_transcript(Transcript(text, "en", 0.05, -0.3), quiet))
                self.assertFalse(reliable_transcript(Transcript(text, "en", 0.66, -0.3), loud))
                self.assertFalse(reliable_transcript(Transcript(text, "en", 0.05, -1.1), loud))
                self.assertTrue(reliable_transcript(Transcript(text, "en", 0.05, -0.3), loud))
        self.assertTrue(reliable_transcript(Transcript("Budget.", "en", 0.05, -0.3), quiet))

    def test_quiet_hallucinations_skip_generation_in_both_pipelines(self):
        pipeline = Pipeline()
        fast = FastPipeline(pipeline)
        quiet = np.full(SAMPLE_RATE, 120, dtype=np.int16)
        with (
            patch("backend.ai_service.decode_pcm", return_value=quiet),
            patch("backend.ai_service.contains_speech", return_value=True),
            patch.object(pipeline, "transcribe", return_value=Transcript("Stories.", "en", 0.1, -0.3)),
            patch.object(pipeline, "clarify") as clarify,
            patch.object(pipeline, "synthesize") as synthesize,
            patch.object(fast.tts, "speak") as speak,
        ):
            for outcome in (
                pipeline.process(b"quiet", PhraseOptions(voice_assist=True)),
                fast.process(b"quiet", FastPhraseOptions(voice_assist=True)),
            ):
                self.assertEqual(outcome.confidence, "low")
                self.assertIsNone(outcome.clarified_text)
                self.assertIsNone(outcome.translated_text)
                self.assertIsNone(outcome.summary_bullet)
                self.assertIsNone(outcome.audio_base64)
        for generation in (clarify, synthesize, speak):
            generation.assert_not_called()

    def test_echo_overlap_counts_normalized_words_at_the_threshold(self):
        spoken = ["ONE two three four five six seven", "eight nine ten eleven twelve thirteen"]
        transcript = "one two three four five six seven eight nine ten eleven twelve thirteen a b c d e f g"
        self.assertTrue(matches_speaker_echo(transcript, spoken))
        self.assertFalse(matches_speaker_echo(transcript + " h", spoken))
        self.assertTrue(matches_speaker_echo("O‘ZBEKCHA, so‘zlar.", ["o'zbekcha so'zlar"]))
        self.assertFalse(matches_speaker_echo("one one one two two two", ["one two"]))
        self.assertFalse(matches_speaker_echo("", spoken))

    def test_fast_foreground_cleans_speech_without_calling_qwen(self):
        pipeline = Pipeline()
        fast = FastPipeline(pipeline)
        clip = browser_audio(decode_pcm(ENGLISH_SAMPLE.read_bytes()), "webm")
        with (
            patch.object(pipeline, "transcribe", return_value=Transcript("um we we brought 17 kits", "en", 0.05, -0.3)) as transcribe,
            patch.object(pipeline, "clarify") as clarify,
            patch.object(fast.tts, "speak", return_value=b"fake mp3") as speak,
        ):
            result = fast.process(clip, FastPhraseOptions(voice_assist=True, slide_context="17 kits"))
        self.assertEqual(transcribe.call_args.args[1:], ("17 kits", "en"))
        clarify.assert_not_called()
        speak.assert_called_once_with("We brought 17 kits", "keynote_male")
        self.assertEqual(result.clarified_text, result.translated_text)
        self.assertIsNone(result.summary_bullet)
        self.assertEqual(set(result.latency_ms.model_dump()), {"asr", "tts", "total"})

    def test_fast_low_confidence_has_no_audio(self):
        pipeline = Pipeline()
        fast = FastPipeline(pipeline)
        clip = browser_audio(decode_pcm(ENGLISH_SAMPLE.read_bytes()), "webm")
        with (
            patch.object(pipeline, "transcribe", return_value=Transcript("uncertain words", "en", 0.8, -1.5)),
            patch.object(fast.tts, "speak") as speak,
        ):
            result = fast.process(clip, FastPhraseOptions(voice_assist=True))
        self.assertEqual(result.confidence, "low")
        self.assertIsNone(result.audio_base64)
        speak.assert_not_called()

    def test_fast_summary_enforces_token_limit_and_filters_non_bullets(self):
        pipeline = Pipeline()
        tokenizer = Mock()
        fast = FastPipeline(pipeline)
        fast.summary_model = (object(), tokenizer)
        bullet = "The team brought seventeen kits to Tashkent."
        generate = Mock(side_effect=[json.dumps({"bullet": value}) for value in (
            None, bullet, bullet, "too short", "Our team trained eleven volunteers in May across all three pilot regions.",
            "User is discussing new workshop plans.", "THE SPEAKER IS sharing next quarter's forecast.",
        )])
        recent = [bullet, "A", "B", "C", "D", "E"]
        with patch.dict(sys.modules, {"mlx_lm": SimpleNamespace(generate=generate, load=Mock())}):
            self.assertIsNone(fast.summarize("Thanks. Moving on.", recent))
            self.assertIsNone(fast.summarize("We brought the kits.", recent))
            self.assertEqual(fast.summarize("We brought 17 kits.", []), bullet)
            self.assertIsNone(fast.summarize("We brought 17 kits.", []))
            for _ in range(3):
                self.assertIsNone(fast.summarize("We brought 17 kits.", []))
        self.assertTrue(all(call.kwargs["max_tokens"] == 48 for call in generate.call_args_list))
        context = json.loads(tokenizer.apply_chat_template.call_args_list[0].args[0][1]["content"])
        self.assertEqual(context["session_bullets"], recent)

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
        self.enterContext(patch.object(FastPipeline, "warm_up"))
        self.client = self.enterContext(TestClient(app))
        self.client.portal.call(self.wait_for_warmup)

    @staticmethod
    async def wait_for_warmup():
        await app.state.warmup

    def test_fast_warmup_is_opt_in_and_reused(self):
        self.assertIsNone(app.state.fast_warmup)
        self.assertEqual(self.client.post("/api/fast-warmup").status_code, 202)
        first = app.state.fast_warmup
        self.assertIsNotNone(first)
        self.assertEqual(self.client.post("/api/fast-warmup").status_code, 202)
        self.assertIs(app.state.fast_warmup, first)

    def test_fast_summary_sync_preserves_bullets_on_new_snapshots_and_clear(self):
        headers = {"Origin": ORIGIN}
        bullet = "The team brought seventeen kits to Tashkent."
        phrases = [
            "We brought 17 kits.", "We shared them in Tashkent.", "This stays in the buffer.",
            "Now we have a fresh start.", "Here is the next point.",
        ]
        clip = browser_audio(decode_pcm(ENGLISH_SAMPLE.read_bytes()), "webm")
        with (
            self.client.websocket_connect("/ws/stage?role=presenter", headers=headers) as presenter,
            self.client.websocket_connect("/ws/stage", headers=headers) as viewer,
            patch.object(Pipeline, "transcribe", side_effect=[Transcript(text, "en", 0.1, -0.2) for text in phrases]),
            patch.object(FastPipeline, "summarize", return_value=bullet) as summarize,
        ):
            initial = presenter.receive_json()
            viewer.receive_json()

            def post_phrase():
                response = self.client.post(
                    "/api/fast-revoice", files={"audio": ("clip.webm", clip, "audio/webm")},
                    data={"recent_bullets": "[]", "voice_assist": "false"},
                )
                self.assertEqual(response.status_code, 200)
                self.assertIsNone(response.json()["summary_bullet"])
                return response.headers["X-ClearStage-Request-Id"]

            request_id = post_phrase()
            summarize.assert_not_called()
            self.assertEqual(presenter.receive_json(), {
                "type": "fast_summary", "request_id": request_id, "bullet": None, "bullets": [],
            })
            request_id = post_phrase()
            summarize.assert_called_once_with("\n".join(phrases[:2]), [])
            event = {"type": "fast_summary", "request_id": request_id, "bullet": bullet, "bullets": [bullet]}
            self.assertEqual(presenter.receive_json(), event)
            self.assertEqual(viewer.receive_json(), event)
            presenter.send_json({"fast_stage": {**initial, "latest_sentence": "We brought 17 kits."}})
            self.assertEqual(viewer.receive_json()["bullets"], [bullet])
            request_id = post_phrase()
            self.assertEqual(presenter.receive_json()["request_id"], request_id)
            presenter.send_json({"fast_stage": initial, "clear_bullets": True})
            self.assertEqual(viewer.receive_json()["bullets"], [])
            self.client.portal.call(app.state.stage.finish_summary, 0, request_id, bullet)
            with self.client.websocket_connect("/ws/stage", headers=headers) as reconnected:
                self.assertEqual(reconnected.receive_json()["bullets"], [])
            request_id = post_phrase()
            self.assertEqual(presenter.receive_json()["request_id"], request_id)
            self.assertEqual(summarize.call_count, 1)
            request_id = post_phrase()
            self.assertEqual(presenter.receive_json()["request_id"], request_id)
            self.assertEqual(summarize.call_args.args, ("\n".join(phrases[3:]), []))

    def test_fast_summary_passes_full_history_and_rejects_a_duplicate_off_stage(self):
        first = "Seventeen kits helped train our newest volunteers."
        bullets = [
            first, "The team opened two workshops in April.", "The team trained six volunteers in June.",
            "A second team tested the revised guide.", "Weekly training starts next month.",
            "Registration opens on the first of May.",
        ]
        words = (
            "The first group trained in the morning and taught the participants how to assemble each kit "
            "while another volunteer recorded every question for future workshops"
        )
        first_chunk, second_chunk = words.rsplit(" ", 1)
        second_chunk = second_chunk.capitalize()
        clip = browser_audio(decode_pcm(ENGLISH_SAMPLE.read_bytes()), "webm")
        with (
            self.client.websocket_connect("/ws/stage?role=presenter", headers={"Origin": ORIGIN}) as presenter,
            self.client.websocket_connect("/ws/stage", headers={"Origin": ORIGIN}) as viewer,
            patch.object(Pipeline, "transcribe", side_effect=[
                Transcript(text, "en", 0.1, -0.2) for text in (first_chunk, second_chunk)
            ]),
            patch.object(FastPipeline, "summarize", return_value=first.upper()) as summarize,
        ):
            initial = presenter.receive_json()
            viewer.receive_json()
            for bullet in bullets:
                presenter.send_json({"fast_stage": initial, "demo_bullet": bullet})
                snapshot = viewer.receive_json()
            self.assertEqual(snapshot["bullets"], bullets[-5:])
            for expected_calls in (0, 1):
                response = self.client.post("/api/fast-revoice", files={"audio": ("clip.webm", clip, "audio/webm")})
                self.assertEqual(response.status_code, 200)
                self.assertEqual(presenter.receive_json(), {
                    "type": "fast_summary", "request_id": response.headers["X-ClearStage-Request-Id"],
                    "bullet": None, "bullets": bullets[-5:],
                })
                self.assertEqual(summarize.call_count, expected_calls)
            summarize.assert_called_once_with(f"{first_chunk}\n{second_chunk}", bullets)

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
                        "recent_spoken_texts": '["Previous slide"]',
                        "speaker_profile": '{"preset":"braces"}', "tts_engine": "omnivoice", "voice_preset": "keynote_male",
                    },
                )
                self.assertEqual(response.status_code, 200, response.text)
                parsed = response.json()
                self.assertEqual(parsed["confidence"], "high")
                self.assertFalse(parsed["echo_filtered"])
                self.assertEqual(parsed["summary_bullet"], "ClearStage reads the speaker’s words aloud.")
                self.assertIsNone(parsed["audio_base64"])
                self.assertIsNone(parsed["audio_mime"])
                self.assertEqual(transcribe.call_args.args[2], "ru")

    def test_both_endpoints_drop_echo_before_generation(self):
        clip = browser_audio(decode_pcm(ENGLISH_SAMPLE.read_bytes()), "webm")
        transcript = Transcript("ClearStage reads my words aloud.", "en", 0.01, -0.15)
        with (
            patch.object(Pipeline, "transcribe", return_value=transcript),
            patch.object(Pipeline, "clarify") as clarify,
            patch.object(Pipeline, "synthesize") as synthesize,
            patch.object(app.state.fast.tts, "speak") as fast_speak,
            patch.object(FastPipeline, "summarize") as summarize,
        ):
            for endpoint in ("process-audio", "fast-revoice"):
                with self.subTest(endpoint=endpoint):
                    response = self.client.post(
                        f"/api/{endpoint}",
                        files={"audio": ("clip.webm", clip, "audio/webm")},
                        data={"voice_assist": "true", "recent_spoken_texts": json.dumps([transcript.text])},
                    )
                    self.assertEqual(response.status_code, 200, response.text)
                    result = response.json()
                    self.assertEqual(result["confidence"], "low")
                    self.assertTrue(result["echo_filtered"])
                    for field in ("clarified_text", "translated_text", "summary_bullet", "audio_base64"):
                        self.assertIsNone(result[field])
                    self.assertNotIn("X-ClearStage-Request-Id", response.headers)
            for generation in (clarify, synthesize, fast_speak, summarize):
                generation.assert_not_called()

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
