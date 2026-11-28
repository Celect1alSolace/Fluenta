"""The loopback API used by ClearStage's Presenter and Stage."""

import asyncio
import json
import logging
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import asdict

import anyio
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import ValidationError
from starlette.datastructures import UploadFile
from starlette.formparsers import MultiPartException, MultiPartParser
from starlette.responses import JSONResponse

from .ai_service import AIUnavailable, AudioTooLong, Pipeline
from .config import DEMO_CACHE, MAX_UPLOAD_BYTES, ORIGIN
from .demo import PRESETS, play_demo
from .schemas import HudVisibility, PhraseOptions, PhraseResult, StageSnapshot
from .tts_service import EDGE_TTS_VERSION

LOG = logging.getLogger(__name__)
class UploadTooLarge(MultiPartException):
    pass


class StageHub:
    def __init__(self) -> None:
        self.snapshot = StageSnapshot()
        self.viewers: set[WebSocket] = set()
        self.presenter: WebSocket | None = None
        self.lock = asyncio.Lock()

    async def send_snapshot(self, socket: WebSocket) -> bool:
        try:
            await asyncio.wait_for(socket.send_text(self.snapshot.model_dump_json()), timeout=1)
        except (RuntimeError, OSError, WebSocketDisconnect, TimeoutError):
            return False
        return True

    async def broadcast(self, include_presenter: bool = False) -> None:
        viewers = tuple(self.viewers)
        if include_presenter and self.presenter is not None:
            viewers += (self.presenter,)
        delivered = await asyncio.gather(*(self.send_snapshot(viewer) for viewer in viewers))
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

    async def disconnect(self, socket: WebSocket) -> None:
        async with self.lock:
            self.viewers.discard(socket)
            if self.presenter is socket:
                self.presenter = None
                if self.snapshot.speaking:
                    self.snapshot = self.snapshot.model_copy(update={"speaking": False})
                    await self.broadcast()


@asynccontextmanager
async def lifespan(app: FastAPI):
    pipeline = Pipeline()
    worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="clearstage-mlx")
    app.state.pipeline = pipeline
    app.state.worker = worker
    app.state.busy = asyncio.Lock()
    app.state.stage = StageHub()
    sample_path = DEMO_CACHE / "act-2.mp3"
    warm_sample = sample_path.read_bytes() if sample_path.is_file() else None
    app.state.warmup = asyncio.get_running_loop().run_in_executor(worker, pipeline.warm_up, warm_sample)
    try:
        yield
    finally:
        worker.shutdown(wait=False, cancel_futures=True)


app = FastAPI(title="ClearStage", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=[ORIGIN], allow_methods=["GET", "POST"], allow_headers=["Content-Type"])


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
    return {
        "status": status,
        "active_provider": "local",
        "gemini_configured": False,
        "groq_configured": False,
        "edge_tts_version": EDGE_TTS_VERSION,
        "models_loaded": models,
    }


def phrase_options(fields: dict) -> PhraseOptions:
    for key in ("speaker_profile", "recent_bullets"):
        if key in fields:
            fields[key] = json.loads(fields[key])
    return PhraseOptions.model_validate(fields)


async def read_phrase(request: Request) -> tuple[bytes, PhraseOptions]:
    if request.headers.get("content-type", "").partition(";")[0].lower() != "multipart/form-data":
        raise HTTPException(status_code=415, detail="Expected multipart/form-data")

    async def bounded_stream():
        size = 0
        async for chunk in request.stream():
            size += len(chunk)
            if size > MAX_UPLOAD_BYTES:
                raise UploadTooLarge("Audio request is too large")
            yield chunk

    parser = MultiPartParser(request.headers, bounded_stream(), max_files=1, max_fields=9, max_part_size=16 * 1024)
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
        if mime not in ("audio/webm", "audio/mp4"):
            raise HTTPException(status_code=415, detail="Expected audio/webm or audio/mp4")
        try:
            return await audio.read(), phrase_options(fields)
        except (ValueError, TypeError) as exc:
            raise HTTPException(status_code=422, detail="Invalid phrase options") from exc
    finally:
        await form.close()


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
                    await socket.close(code=1007)
                    break
                await hub.publish(snapshot)
            else:
                await hub.set_visibility(visibility.hud_visible)
    except WebSocketDisconnect:
        pass
    finally:
        with anyio.CancelScope(shield=True):
            await hub.disconnect(socket)
