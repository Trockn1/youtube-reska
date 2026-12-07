"""In-memory job registries shared by the API routers."""
from __future__ import annotations

import os
import threading

from .models import AutopilotRun, BatchQueueJob, RenderJob, TranscribeJob


def _render_slots() -> int:
    """Shorts rendered at once: 3 on a machine with 8+ CPU threads (autopilot makes 3 by default), else 2."""
    try:
        forced = int(os.environ.get("CLIPPULSE_RENDER_SLOTS", "0"))
    except ValueError:
        forced = 0
    if forced > 0:
        return max(1, min(6, forced))
    return 3 if (os.cpu_count() or 2) >= 8 else 2


RENDER_SLOTS = _render_slots()
JOBS: dict[str, RenderJob] = {}
JOBS_LOCK = threading.Lock()
RENDER_SEMAPHORE = threading.Semaphore(RENDER_SLOTS)

TRANSCRIBE_JOBS: dict[str, TranscribeJob] = {}
TRANSCRIBE_LOCK = threading.Lock()

QUEUE_JOBS: dict[str, BatchQueueJob] = {}
QUEUE_LOCK = threading.Lock()
AUTOPILOT_RUNS: dict[str, AutopilotRun] = {}
AUTOPILOT_LOCK = threading.Lock()
PROFILES_LOCK = threading.Lock()
