"""
ClipPulse FastAPI application: creates the app and wires the routers.

Modules:
  paths / state / web_common   shared locations, job registries and helpers
  deep_analysis                signals, Whisper, viewer timestamps for the highlight engine
  routes_system                health, storage, cache, cookies, assets
  routes_analyze               upload, analyze, score, transcribe
  render_jobs                  render pipeline, jobs, export, video files
  profiles, batch_queue, autopilot
"""
from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from starlette.datastructures import MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from . import autopilot, batch_queue, paths, profiles, render_jobs, routes_analyze, routes_system
from .autopilot import _choose_autopilot_packaging, _save_autopilot_run_to_disk
from .cancel_registry import CANCEL_REGISTRY
from .deep_analysis import _prepare_deep_analysis
from .models import RenderJob
from .render_jobs import _enqueue_render_job
from .state import AUTOPILOT_LOCK, AUTOPILOT_RUNS, JOBS, JOBS_LOCK, QUEUE_JOBS, QUEUE_LOCK
from .web_common import _build_content_disposition, _prune_old_uploads, _safe_id

# Names kept importable from backend.main for scripts and tests
__all__ = [
    "app", "RenderJob", "JOBS", "JOBS_LOCK", "AUTOPILOT_RUNS", "AUTOPILOT_LOCK", "QUEUE_JOBS", "QUEUE_LOCK",
    "_build_content_disposition", "_prune_old_uploads", "_safe_id", "_prepare_deep_analysis",
    "_enqueue_render_job", "_choose_autopilot_packaging", "_save_autopilot_run_to_disk",
]


_CLIENT_GONE = (ConnectionResetError, ConnectionAbortedError, BrokenPipeError)


def _quiet_client_disconnects(loop: asyncio.AbstractEventLoop) -> None:
    """
    The browser drops video range requests all the time (seeking, closing a card, a new preview).
    On Windows the Proactor loop prints a full traceback for each one (WinError 10054); hide only those.
    """
    previous = loop.get_exception_handler()

    def handler(lp: asyncio.AbstractEventLoop, context: dict) -> None:
        if isinstance(context.get("exception"), _CLIENT_GONE):
            return
        if previous is not None:
            previous(lp, context)
        else:
            lp.default_exception_handler(context)

    loop.set_exception_handler(handler)


class _DropStoppedStreams(logging.Filter):
    """
    When the server stops while the browser still streams a video, uvicorn cancels that request and logs
    "Exception in ASGI application" with a long CancelledError traceback. Nothing failed: drop that record.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        exc = record.exc_info[1] if record.exc_info else None
        return not isinstance(exc, (asyncio.CancelledError, *_CLIENT_GONE))


def _quiet_stopped_streams() -> None:
    log = logging.getLogger("uvicorn.error")
    if not any(isinstance(f, _DropStoppedStreams) for f in log.filters):
        log.addFilter(_DropStoppedStreams())


@asynccontextmanager
async def _app_lifespan(_app: FastAPI):
    _quiet_client_disconnects(asyncio.get_running_loop())
    _quiet_stopped_streams()
    _prune_old_uploads(max_age_hours=24.0)
    yield
    CANCEL_REGISTRY.kill_all_active()


try:
    app = FastAPI(
        title="ClipPulse — YouTube & Local to 1-Min Video Studio",
        version="2.5.0",
        lifespan=_app_lifespan,
        telemetry={"tracing": False, "metrics": False, "logs": False},
    )
except TypeError:
    app = FastAPI(title="ClipPulse — YouTube & Local to 1-Min Video Studio", version="2.5.0", lifespan=_app_lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class _NoCacheUiAssets:
    """
    Never cache the UI shell (index, .js, .css) so an update shows up on the next reload.
    A plain ASGI wrapper: other responses, video streams included, pass straight through
    (an @app.middleware("http") would pipe every video byte through itself and log a
    CancelledError traceback for each stream still open when the server stops).
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        path = (scope.get("path") or "") if scope["type"] == "http" else ""
        if not (path in ("/", "/index.html") or path.endswith((".js", ".css"))):
            await self.app(scope, receive, send)
            return

        async def send_no_cache(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
                headers["Pragma"] = "no-cache"
            await send(message)

        await self.app(scope, receive, send_no_cache)


app.add_middleware(_NoCacheUiAssets)


for _router in (
    routes_system.router,
    routes_analyze.router,
    render_jobs.router,
    profiles.router,
    batch_queue.router,
    autopilot.router,
):
    app.include_router(_router)


if paths.STATIC_DIR.exists():
    app.mount("/", StaticFiles(directory=str(paths.STATIC_DIR), html=True), name="static")
