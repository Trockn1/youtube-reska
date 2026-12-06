"""In-memory job registries shared by the API routers."""
from __future__ import annotations

import threading

from .models import AutopilotRun, BatchQueueJob, RenderJob, TranscribeJob

JOBS: dict[str, RenderJob] = {}
JOBS_LOCK = threading.Lock()
RENDER_SEMAPHORE = threading.Semaphore(2)

TRANSCRIBE_JOBS: dict[str, TranscribeJob] = {}
TRANSCRIBE_LOCK = threading.Lock()

QUEUE_JOBS: dict[str, BatchQueueJob] = {}
QUEUE_LOCK = threading.Lock()
AUTOPILOT_RUNS: dict[str, AutopilotRun] = {}
AUTOPILOT_LOCK = threading.Lock()
PROFILES_LOCK = threading.Lock()
