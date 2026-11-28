# ClearStage

ClearStage is a local Apple Silicon speech assistant for a presenter and an HDMI audience.

## Project map

- `backend/main.py` serves FastAPI on localhost port 8000, including the stage WebSocket.
- `backend/ai_service.py` owns decoding, Whisper, Qwen, and confidence gating.
- `backend/tts_service.py` provides offline OmniVoice and explicitly selected online Edge TTS.
- `backend/demo_cache/` holds three prerecorded acts. Verify them offline with `.venv/bin/python -m backend.build_demo_cache --verify` or rebuild them online without `--verify`.
- `frontend/` contains the React Presenter at `/` and audience HUD at `/stage`. Vite proxies the local API and WebSocket.
- `overlay/` runs Stage in a non-activating macOS Electron panel. Use Cmd+Option+Shift+H to move it and Cmd+Option+Shift+X to show or hide it. The menu-bar icon also provides size, display, and visibility controls.

## Run and verify

- `./start.sh --setup` installs dependencies, downloads local checkpoints, and verifies the bundled demo.
- `./start.sh` starts the backend, Presenter on localhost port 5173, and the overlay. Use `--no-overlay` for browser-only rehearsal or `--backend-only` for API work. Ctrl+C stops the launched processes.
- Whisper defaults to English. Use **Setup → Spoken language** for Russian or automatic detection, or set `WHISPER_SOURCE_LANGUAGE` to change the server default. Use `WHISPER_VARIANT=full` for standard Whisper comparisons.
- Qwen3-8B 4-bit is the default and is downloaded by setup. Set `LOCAL_LLM_MODEL=mlx-community/Qwen3-4B-Instruct-2507-4bit` to use the earlier checkpoint.
- `npm --prefix frontend run build` type-checks and builds the frontend.
- `.venv/bin/python -m unittest backend.test_backend` checks backend contracts without loading models.
- `.venv/bin/python -m backend.test_pipeline` benchmarks English speech with English and Uzbek output. Use `--sample` for a rehearsal recording and `--uzbek-sample` to opt into an Uzbek input check.

Keep live audio, transcripts, and stage state in memory. Preserve the typed API contracts. Low-confidence phrases carry no bullet or audio and never change the audience HUD. Local models load from the setup cache. Only explicitly selected Edge TTS sends text over the network.
