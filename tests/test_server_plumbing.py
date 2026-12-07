import asyncio
import logging

from fastapi.testclient import TestClient

from backend.main import _DropStoppedStreams, _quiet_client_disconnects, app


def test_ui_shell_is_never_cached_but_api_and_media_headers_are_untouched():
    client = TestClient(app)
    for path in ("/", "/app.js", "/styles.css"):
        r = client.get(path)
        assert r.status_code == 200, path
        assert r.headers["cache-control"] == "no-cache, no-store, must-revalidate", path
        assert r.headers["pragma"] == "no-cache"
    r = client.get("/api/health")
    assert r.status_code == 200 and "pragma" not in r.headers


def test_dropped_browser_connections_are_not_logged_but_real_errors_are():
    loop = asyncio.new_event_loop()
    seen: list[dict] = []
    loop.set_exception_handler(lambda lp, ctx: seen.append(ctx))
    try:
        _quiet_client_disconnects(loop)
        handler = loop.get_exception_handler()
        handler(loop, {"message": "conn lost", "exception": ConnectionResetError(10054, "reset by peer")})
        handler(loop, {"message": "aborted", "exception": ConnectionAbortedError()})
        assert seen == []
        handler(loop, {"message": "real bug", "exception": ValueError("boom")})
        assert [c["message"] for c in seen] == ["real bug"]
    finally:
        loop.close()


def test_stopped_video_streams_are_not_logged_as_app_errors():
    flt = _DropStoppedStreams()

    def record(exc):
        return logging.LogRecord("uvicorn.error", logging.ERROR, __file__, 1, "Exception in ASGI application",
                                 None, (type(exc), exc, None) if exc else None)

    assert flt.filter(record(asyncio.CancelledError())) is False
    assert flt.filter(record(ConnectionResetError())) is False
    assert flt.filter(record(ValueError("real bug"))) is True
    assert flt.filter(record(None)) is True
