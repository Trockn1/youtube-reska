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

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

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


@asynccontextmanager
async def _app_lifespan(_app: FastAPI):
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


@app.middleware("http")
async def _no_cache_ui_assets(request, call_next):
    response = await call_next(request)
    path = request.url.path or ""
    if path in ("/", "/index.html") or path.endswith((".js", ".css")):
        response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
        response.headers["Pragma"] = "no-cache"
    return response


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
