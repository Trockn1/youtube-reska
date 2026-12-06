from __future__ import annotations

import subprocess
import threading
from typing import Optional


class JobCancelledError(RuntimeError):
    """Raised when a user explicitly cancels an in-flight download, render, or autopilot run."""


class CancelRegistry:
    """
    Thread-safe cancellation token and child-process registry.
    Allows instant termination of FFmpeg / subprocess workers on cancel or server shutdown.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._events: dict[str, threading.Event] = {}
        self._procs: dict[str, set[subprocess.Popen]] = {}
        self._links: dict[str, set[str]] = {}  # parent_key -> child_keys

    def get_event(self, key: str) -> threading.Event:
        with self._lock:
            ev = self._events.get(key)
            if ev is None:
                ev = threading.Event()
                self._events[key] = ev
            return ev

    def is_cancelled(self, key: Optional[str]) -> bool:
        if not key:
            return False
        with self._lock:
            ev = self._events.get(key)
            return bool(ev and ev.is_set())

    def link(self, parent_key: str, child_key: str) -> None:
        """Link a child job key to a parent key (e.g. autopilot run -> render job)."""
        with self._lock:
            self._links.setdefault(parent_key, set()).add(child_key)
            parent_ev = self._events.get(parent_key)
            if parent_ev and parent_ev.is_set():
                self._events.setdefault(child_key, threading.Event()).set()

    def register_process(self, key: Optional[str], proc: subprocess.Popen) -> None:
        if not key:
            return
        should_kill = False
        with self._lock:
            ev = self._events.get(key)
            if ev and ev.is_set():
                should_kill = True
            else:
                self._procs.setdefault(key, set()).add(proc)
        if should_kill:
            self._safe_kill(proc)

    def unregister_process(self, key: Optional[str], proc: subprocess.Popen) -> None:
        if not key:
            return
        with self._lock:
            bucket = self._procs.get(key)
            if bucket:
                bucket.discard(proc)

    def cancel(self, key: str) -> int:
        """Set cancel event for `key` and all linked children; kill all active child processes."""
        procs_to_kill: list[subprocess.Popen] = []
        with self._lock:
            keys = [key]
            visited: set[str] = set()
            while keys:
                cur = keys.pop()
                if cur in visited:
                    continue
                visited.add(cur)
                ev = self._events.get(cur)
                if ev is None:
                    ev = threading.Event()
                    self._events[cur] = ev
                ev.set()
                procs_to_kill.extend(self._procs.pop(cur, set()))
                for child in self._links.get(cur, set()):
                    if child not in visited:
                        keys.append(child)

        killed = 0
        for proc in procs_to_kill:
            if self._safe_kill(proc):
                killed += 1
        return killed

    def cleanup(self, key: str) -> None:
        """Drop finished job's process set (keep recent cancel flags bounded)."""
        with self._lock:
            self._procs.pop(key, None)
            self._links.pop(key, None)
            if len(self._events) > 250:
                # Evict oldest keys without active processes
                for old_k in list(self._events.keys())[: len(self._events) - 180]:
                    if old_k not in self._procs:
                        self._events.pop(old_k, None)

    def kill_all_active(self) -> int:
        """Terminate all tracked child processes cleanly (called on server shutdown)."""
        procs: list[subprocess.Popen] = []
        with self._lock:
            for ev in self._events.values():
                ev.set()
            for bucket in self._procs.values():
                procs.extend(bucket)
            self._procs.clear()
        killed = 0
        for p in procs:
            if self._safe_kill(p):
                killed += 1
        return killed

    @staticmethod
    def _safe_kill(proc: subprocess.Popen) -> bool:
        try:
            if proc.poll() is None:
                proc.kill()
                try:
                    proc.wait(timeout=2)
                except Exception:
                    pass
                return True
        except Exception:
            pass
        return False


CANCEL_REGISTRY = CancelRegistry()
