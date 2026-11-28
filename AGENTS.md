# ClearStage

ClearStage is a local Apple Silicon speech assistant for a presenter and an HDMI audience. Phase 2 ends at the frontend build and WebSocket check for live microphone rehearsal.

## Project map

- `backend/main.py` serves FastAPI on localhost port 8000, including the stage WebSocket.
- `backend/ai_service.py` owns decoding, Whisper, Qwen, and confidence gating.
- `backend/tts_service.py` provides offline OmniVoice and explicitly selected online Edge TTS.
- `backend/demo_cache/` holds three prerecorded acts. Rebuild them with `.venv/bin/python -m backend.build_demo_cache`.
- `frontend/` contains the React Presenter at `/` and audience HUD at `/stage`. Vite proxies the local API and WebSocket.
- Phase 3 adds the Electron overlay.

## Run and verify

- `./start.sh --setup --backend-only` installs dependencies and downloads both Whisper checkpoints, Qwen, and OmniVoice.
- `./start.sh --backend-only` launches the local API and warms the models. Set `WHISPER_VARIANT=full` to force standard Whisper for comparisons. When the presenter speaks a known language, set `WHISPER_SOURCE_LANGUAGE=en`, `ru`, or `uz` to bypass automatic source-language detection.
- `npm --prefix frontend ci` installs the locked frontend dependencies. Run `npm --prefix frontend run dev` to serve localhost port 5173 or `npm --prefix frontend run build` to type-check and build.
- `.venv/bin/python -m unittest backend.test_backend` checks backend contracts without loading models.
- `.venv/bin/python -m backend.test_pipeline` benchmarks both target languages. Use `--sample` and `--uzbek-sample` to measure recordings from rehearsal.

Keep live audio, transcripts, and stage state in memory. Preserve the typed API contracts. Low-confidence phrases carry no bullet or audio and never change the audience HUD. Local models load from the setup cache. Only explicitly selected Edge TTS sends text over the network.
