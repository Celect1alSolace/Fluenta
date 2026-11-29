"""The loopback API used by ClearStage's Presenter and Stage."""

import asyncio
import json
import logging
import re
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import asdict
from uuid import UUID, uuid4

import anyio
from fastapi import BackgroundTasks, FastAPI, HTTPException, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import ValidationError
from starlette.datastructures import UploadFile
from starlette.formparsers import MultiPartException, MultiPartParser
from starlette.responses import JSONResponse

from .ai_service import AIUnavailable, AudioTooLong, FastPipeline, Pipeline, normalized_bullet, speech_words
from .config import DEMO_CACHE, MAX_UPLOAD_BYTES, ORIGIN
from .demo import PRESETS, play_demo
from .schemas import FastPhraseOptions, FastPhraseResult, FastStageUpdate, HudVisibility, PhraseOptions, PhraseResult, StageSnapshot
from .tts_service import EDGE_TTS_VERSION

LOG = logging.getLogger(__name__)
REQUEST_ID_HEADER = "X-ClearStage-Request-Id"
SENTENCE_END = re.compile(r"""[.!?]+["'”’)\]]*(?=\s|$)""")


class UploadTooLarge(MultiPartException):
    pass


class StageHub:
    def __init__(self) -> None:
        self.snapshot = StageSnapshot()
        self.viewers: set[WebSocket] = set()
        self.presenter: WebSocket | None = None
        self.summary_revision = 0
        self.summary_buffer: list[str] = []
        self.summary_bullets: dict[str, str] = {}
        self.summary_lock = asyncio.Lock()
        self.lock = asyncio.Lock()

    async def send_snapshot(self, socket: WebSocket, payload: str | None = None) -> bool:
        try:
            await asyncio.wait_for(socket.send_text(payload or self.snapshot.model_dump_json()), timeout=1)
        except (RuntimeError, OSError, WebSocketDisconnect, TimeoutError):
            return False
        return True

    async def broadcast(self, include_presenter: bool = False, payload: str | None = None) -> None:
        viewers = tuple(self.viewers)
        if include_presenter and self.presenter is not None:
            viewers += (self.presenter,)
        delivered = await asyncio.gather(*(self.send_snapshot(viewer, payload) for viewer in viewers))
        self.viewers.difference_update(viewer for viewer, sent in zip(viewers, delivered, strict=True) if not sent)

    async def connect(self, socket: WebSocket, presenter: bool) -> bool:
        async with self.lock:
            if presenter and self.presenter is not None:
                await socket.close(code=1008)
                return False
            await socket.accept()
            if not await self.send_snapshot(socket):
                return False
            if presenter:
                self.presenter = socket
            else:
                self.viewers.add(socket)
            return True

    async def publish(self, snapshot: StageSnapshot) -> None:
        async with self.lock:
            self.snapshot = snapshot.model_copy(update={"hud_visible": self.snapshot.hud_visible})
            await self.broadcast()

    async def set_visibility(self, visible: bool) -> None:
        async with self.lock:
            self.snapshot = self.snapshot.model_copy(update={"hud_visible": visible})
            await self.broadcast(include_presenter=True)

    async def publish_fast(self, update: FastStageUpdate) -> None:
        async with self.lock:
            bullets = self.snapshot.bullets
            if update.clear_bullets:
                self.summary_revision += 1
                self.summary_buffer.clear()
                self.summary_bullets.clear()
                bullets = []
            if update.demo_bullet:
                self.summary_bullets.setdefault(normalized_bullet(update.demo_bullet), update.demo_bullet)
                bullets = [*bullets, update.demo_bullet][-5:]
            # Foreground snapshots cannot roll back a summary finished by the worker.
            self.snapshot = update.fast_stage.model_copy(update={"bullets": bullets, "hud_visible": self.snapshot.hud_visible})
            await self.broadcast()

    def buffer_summary(self, revision: int, phrase: str) -> str | None:
        if revision != self.summary_revision:
            return None
        self.summary_buffer.append(phrase)
        text = "\n".join(self.summary_buffer)
        if len(speech_words(text)) < 25 and len(SENTENCE_END.findall(text)) < 2:
            return None
        self.summary_buffer.clear()
        return text

    def summary_history(self) -> list[str]:
        for bullet in self.snapshot.bullets:
            self.summary_bullets.setdefault(normalized_bullet(bullet), bullet)
        return list(self.summary_bullets.values())

    async def finish_summary(self, revision: int, request_id: str, bullet: str | None) -> None:
        async with self.lock:
            if revision != self.summary_revision:
                return
            if bullet:
                self.summary_history()
                key = normalized_bullet(bullet)
                if key in self.summary_bullets:
                    bullet = None
                else:
                    self.summary_bullets[key] = bullet
                    self.snapshot = self.snapshot.model_copy(update={"bullets": [*self.snapshot.bullets, bullet][-5:]})
            payload = json.dumps({
                "type": "fast_summary", "request_id": request_id, "bullet": bullet, "bullets": self.snapshot.bullets,
            })
            if bullet:
                await self.broadcast(include_presenter=True, payload=payload)
            elif self.presenter is not None:
                await self.send_snapshot(self.presenter, payload)

    async def disconnect(self, socket: WebSocket) -> None:
        async with self.lock:
            self.viewers.discard(socket)
            if self.presenter is socket:
                self.presenter = None
                self.summary_revision += 1
                self.summary_buffer.clear()
                if self.snapshot.speaking:
                    self.snapshot = self.snapshot.model_copy(update={"speaking": False})
                    await self.broadcast()


@asynccontextmanager
async def lifespan(app: FastAPI):
    pipeline = Pipeline()
    worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="clearstage-mlx")
    app.state.pipeline = pipeline
    app.state.fast = FastPipeline(pipeline)
    app.state.worker = worker
    app.state.busy = asyncio.Lock()
    app.state.stage = StageHub()
    sample_path = DEMO_CACHE / "act-2.mp3"
    warm_sample = sample_path.read_bytes() if sample_path.is_file() else None
    app.state.warmup = asyncio.get_running_loop().run_in_executor(worker, pipeline.warm_up, warm_sample)
    app.state.fast_warmup = None
    try:
        yield
    finally:
        worker.shutdown(wait=False, cancel_futures=True)


app = FastAPI(title="ClearStage", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware, allow_origins=[ORIGIN], allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", REQUEST_ID_HEADER], expose_headers=[REQUEST_ID_HEADER],
)


@app.middleware("http")
async def require_presenter_origin(request: Request, call_next):
    origin = request.headers.get("origin")
    if request.method == "POST" and origin not in (None, ORIGIN, "http://localhost:8000"):
        return JSONResponse({"detail": "Unsupported origin"}, status_code=403)
    return await call_next(request)


@app.get("/api/health")
async def health(request: Request):
    state = request.app.state
    models = dict(state.pipeline.models)
    if not state.warmup.done():
        status = "warming"
    else:
        status = "ok" if all(model["status"] == "ready" for model in models.values()) else "degraded"
    models["kokoro"] = state.fast.tts.status
    return {
        "status": status,
        "active_provider": "local",
        "gemini_configured": False,
        "groq_configured": False,
        "edge_tts_version": EDGE_TTS_VERSION,
        "models_loaded": models,
    }


def decode_json_fields(fields: dict, *keys: str) -> None:
    for key in keys:
        if key in fields:
            fields[key] = json.loads(fields[key])


def phrase_options(fields: dict) -> PhraseOptions:
    decode_json_fields(fields, "speaker_profile", "recent_bullets", "recent_spoken_texts")
    return PhraseOptions.model_validate(fields)


async def read_audio_form(request: Request) -> tuple[bytes, dict]:
    if request.headers.get("content-type", "").partition(";")[0].lower() != "multipart/form-data":
        raise HTTPException(status_code=415, detail="Expected multipart/form-data")

    async def bounded_stream():
        size = 0
        async for chunk in request.stream():
            size += len(chunk)
            if size > MAX_UPLOAD_BYTES:
                raise UploadTooLarge("Audio request is too large")
            yield chunk

    parser = MultiPartParser(request.headers, bounded_stream(), max_files=1, max_fields=10, max_part_size=16 * 1024)
    try:
        form = await parser.parse()
    except UploadTooLarge as exc:
        raise HTTPException(status_code=413, detail=exc.message) from exc
    except MultiPartException as exc:
        raise HTTPException(status_code=422, detail="Invalid multipart form") from exc
    try:
        fields = dict(form)
        if len(fields) != len(form.multi_items()):
            raise HTTPException(status_code=422, detail="Each phrase field must appear once")
        audio = fields.pop("audio", None)
        if not isinstance(audio, UploadFile):
            raise HTTPException(status_code=422, detail="Missing audio upload")
        mime = (audio.content_type or "").partition(";")[0].lower()
        if mime not in ("audio/webm", "audio/mp4", "audio/wav"):
            raise HTTPException(status_code=415, detail="Expected audio/webm, audio/mp4, or audio/wav")
        return await audio.read(), fields
    finally:
        await form.close()


async def read_phrase(request: Request) -> tuple[bytes, PhraseOptions]:
    audio, fields = await read_audio_form(request)
    try:
        return audio, phrase_options(fields)
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=422, detail="Invalid phrase options") from exc


@app.post("/api/process-audio", response_model=PhraseResult)
async def process_audio(request: Request):
    state = request.app.state
    if not state.warmup.done():
        raise HTTPException(status_code=503, detail="Local models are warming up")
    if state.busy.locked():
        raise HTTPException(status_code=409, detail="A phrase is already being processed")
    async with state.busy:
        upload, options = await read_phrase(request)
        try:
            return await asyncio.get_running_loop().run_in_executor(state.worker, state.pipeline.process, upload, options)
        except AudioTooLong as exc:
            raise HTTPException(status_code=413, detail=str(exc)) from exc
        except AIUnavailable as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc


async def summarize_in_background(state, revision: int, request_id: str, text: str | None) -> None:
    hub = state.stage
    if text is None:
        # The Presenter expects one acknowledgement per accepted clip, including buffered ones.
        await hub.finish_summary(revision, request_id, None)
        return
    async with hub.summary_lock:
        if revision != hub.summary_revision:
            return
        try:
            bullet = await asyncio.get_running_loop().run_in_executor(
                state.worker, state.fast.summarize, text, hub.summary_history(),
            )
        except Exception:
            LOG.exception("Mode 1 background summary failed")
            bullet = None
        await hub.finish_summary(revision, request_id, bullet)


@app.post("/api/fast-warmup", status_code=202)
async def fast_warmup(request: Request):
    state = request.app.state
    if state.fast_warmup is None:
        state.fast_warmup = asyncio.get_running_loop().run_in_executor(state.worker, state.fast.warm_up)
    return {"accepted": True}


@app.post("/api/fast-revoice", response_model=FastPhraseResult)
async def fast_revoice(request: Request, response: Response, background: BackgroundTasks):
    state = request.app.state
    if not state.warmup.done() or (state.fast_warmup is not None and not state.fast_warmup.done()):
        raise HTTPException(status_code=503, detail="Fast voice models are warming up")
    if state.busy.locked():
        raise HTTPException(status_code=409, detail="A phrase is already being processed")
    async with state.busy:
        revision = state.stage.summary_revision
        upload, fields = await read_audio_form(request)
        try:
            supplied_id = request.headers.get(REQUEST_ID_HEADER)
            request_id = str(UUID(supplied_id)) if supplied_id else str(uuid4())
            decode_json_fields(fields, "recent_bullets", "recent_spoken_texts")
            options = FastPhraseOptions.model_validate(fields)
        except (ValueError, TypeError) as exc:
            raise HTTPException(status_code=422, detail="Invalid fast phrase options") from exc
        try:
            result = await asyncio.get_running_loop().run_in_executor(state.worker, state.fast.process, upload, options)
        except AudioTooLong as exc:
            raise HTTPException(status_code=413, detail=str(exc)) from exc
        except AIUnavailable as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        if result.confidence != "low" and result.clarified_text:
            text = state.stage.buffer_summary(revision, result.clarified_text)
            response.headers[REQUEST_ID_HEADER] = request_id
            background.add_task(summarize_in_background, state, revision, request_id, text)
    return result


@app.get("/api/demo-presets")
async def demo_presets():
    return [asdict(preset) for preset in PRESETS]


@app.post("/api/demo-presets/play/{preset_id}", response_model=PhraseResult)
async def demo_play(preset_id: str):
    preset = next((preset for preset in PRESETS if preset.id == preset_id), None)
    if preset is None:
        raise HTTPException(status_code=404, detail="Unknown demo preset")
    try:
        return await asyncio.to_thread(play_demo, preset)
    except (OSError, ValueError) as exc:
        LOG.error("Unavailable demo preset %s: %s", preset_id, exc)
        raise HTTPException(status_code=503, detail="Demo cache is unavailable") from exc


@app.websocket("/ws/stage")
async def stage_socket(socket: WebSocket):
    role = socket.query_params.get("role", "stage")
    origin = socket.headers.get("origin")
    if role not in ("presenter", "stage", "overlay") or (origin is not None and origin != ORIGIN):
        await socket.close(code=1008)
        return

    hub: StageHub = socket.app.state.stage
    presenter = role == "presenter"
    if not await hub.connect(socket, presenter):
        return
    try:
        while True:
            message = await socket.receive()
            if message["type"] == "websocket.disconnect":
                break
            payload = message.get("text")
            if role == "stage" or payload is None or len(payload) > 8192:
                await socket.close(code=1008)
                break
            try:
                visibility = HudVisibility.model_validate_json(payload)
            except ValidationError:
                if not presenter:
                    await socket.close(code=1007)
                    break
                try:
                    snapshot = StageSnapshot.model_validate_json(payload)
                except ValidationError:
                    try:
                        fast_update = FastStageUpdate.model_validate_json(payload)
                    except ValidationError:
                        await socket.close(code=1007)
                        break
                    await hub.publish_fast(fast_update)
                else:
                    await hub.publish(snapshot)
            else:
                await hub.set_visibility(visibility.hud_visible)
    except WebSocketDisconnect:
        pass
    finally:
        with anyio.CancelScope(shield=True):
            await hub.disconnect(socket)
