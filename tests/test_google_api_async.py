import asyncio
import concurrent.futures
import inspect
import json
import os
import threading
import time
from base64 import urlsafe_b64encode
from pathlib import Path
from typing import Any

import pytest

import app.MCPServer.calendar_mcp_server as calendar_mcp
import app.MCPServer.gmail_mcp_server as gmail_mcp
import app.services.google_auth_service as google_auth


class _FakeService:
    def __init__(self, handler: Any = None) -> None:
        self._handler = handler
        self.closed = False

    def close(self) -> None:
        self.closed = True


async def test_run_google_api_call_uses_worker_thread_non_blocking_and_closes_service(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loop_thread_id = threading.get_ident()
    lock = threading.Lock()
    services: list[_FakeService] = []
    spans: list[tuple[float, float]] = []
    worker_threads: list[int] = []

    def fake_get_google_service(api_name: str, version: str) -> _FakeService:
        svc = _FakeService()
        with lock:
            services.append(svc)
        return svc

    monkeypatch.setattr(google_auth, "get_google_service", fake_get_google_service)

    def slow_op(_service: _FakeService) -> str:
        start = time.perf_counter()
        time.sleep(0.15)
        end = time.perf_counter()
        with lock:
            worker_threads.append(threading.get_ident())
            spans.append((start, end))
        return "ok"

    async def heartbeat() -> list[float]:
        ticks: list[float] = []
        for _ in range(5):
            await asyncio.sleep(0.02)
            ticks.append(time.perf_counter())
        return ticks

    overall_start = time.perf_counter()
    res1, res2, ticks = await asyncio.gather(
        google_auth.run_google_api_call("calendar", "v3", slow_op),
        google_auth.run_google_api_call("gmail", "v1", slow_op),
        heartbeat(),
    )
    overall_elapsed = time.perf_counter() - overall_start

    assert res1 == "ok" and res2 == "ok"
    assert len(services) == 2 and all(s.closed for s in services)
    assert all(tid != loop_thread_id for tid in worker_threads)
    earliest_end = min(end for _s, end in spans)
    latest_start = max(start for start, _e in spans)
    assert len([t for t in ticks if t < earliest_end]) >= 2
    assert latest_start < earliest_end
    assert overall_elapsed < 0.28

    def failing_op(_service: _FakeService) -> None:
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        await google_auth.run_google_api_call("calendar", "v3", failing_op)
    assert len(services) == 3 and services[2].closed is True


async def test_get_google_service_isolates_httplib2_and_service_per_parallel_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lock = threading.Lock()
    http_ids: list[int] = []
    authed_http_ids: list[int] = []
    service_ids: list[int] = []
    build_kwargs_list: list[dict[str, Any]] = []
    services: list[_FakeService] = []

    class _FakeHttp:
        pass

    class _FakeAuthorizedHttp:
        def __init__(self, creds: Any, http: Any) -> None:
            self.creds = creds
            self.http = http

    monkeypatch.setattr(google_auth, "create_credential", lambda: object())
    monkeypatch.setattr(
        google_auth.httplib2,
        "Http",
        lambda: _track(_FakeHttp(), http_ids, lock),
    )
    monkeypatch.setattr(
        google_auth.google_auth_httplib2,
        "AuthorizedHttp",
        lambda creds, http: _track(_FakeAuthorizedHttp(creds, http), authed_http_ids, lock),
    )

    def fake_build(api_name: str, version: str, **kwargs: Any) -> _FakeService:
        svc = _FakeService()
        with lock:
            build_kwargs_list.append({"api_name": api_name, "version": version, **kwargs})
            services.append(svc)
            service_ids.append(id(svc))
        return svc

    monkeypatch.setattr(google_auth, "build", fake_build)

    def op(svc: _FakeService) -> int:
        time.sleep(0.03)
        return id(svc)

    returned_ids = await asyncio.gather(
        *(google_auth.run_google_api_call("calendar", "v3", op) for _ in range(4))
    )

    assert len(set(http_ids)) == 4
    assert len(set(authed_http_ids)) == 4
    assert len(set(service_ids)) == 4
    assert set(returned_ids) == set(service_ids)
    assert all(svc.closed for svc in services)
    for kw in build_kwargs_list:
        assert "http" in kw
        assert "credentials" not in kw
        assert kw["cache_discovery"] is False


def _track(obj: Any, bucket: list[int], lock: threading.Lock) -> Any:
    with lock:
        bucket.append(id(obj))
    return obj


def test_create_credential_double_checked_locking_and_atomic_write(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    token_path = tmp_path / "token.json"
    token_path.write_text(json.dumps({"token": "expired-token"}), encoding="utf-8")
    monkeypatch.setattr(google_auth, "TOKEN_PATH", token_path)

    refresh_calls = 0
    replace_calls: list[tuple[Path, Path]] = []
    count_lock = threading.Lock()
    real_replace = os.replace

    def spy_replace(src: Any, dst: Any) -> None:
        src_p, dst_p = Path(src), Path(dst)
        assert src_p.parent == tmp_path
        assert src_p != dst_p
        with count_lock:
            replace_calls.append((src_p, dst_p))
        real_replace(src, dst)

    class _FakeCreds:
        def __init__(self, token: str) -> None:
            self.token = token
            self.valid = token == "fresh-token"
            self.expired = token != "fresh-token"
            self.refresh_token = "refresh-xyz"

        def refresh(self, _request: Any) -> None:
            nonlocal refresh_calls
            time.sleep(0.05)
            with count_lock:
                refresh_calls += 1
            self.token = "fresh-token"
            self.valid = True
            self.expired = False

        def to_json(self) -> str:
            return json.dumps({"token": self.token, "refresh_token": self.refresh_token})

    def fake_from_file(path: str, _scopes: Any) -> _FakeCreds:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return _FakeCreds(data["token"])

    monkeypatch.setattr(google_auth.Credentials, "from_authorized_user_file", fake_from_file)
    monkeypatch.setattr(google_auth, "Request", object)
    monkeypatch.setattr(google_auth.os, "replace", spy_replace)

    barrier = threading.Barrier(6)

    def worker() -> Any:
        barrier.wait()
        return google_auth.create_credential()

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as executor:
        results = list(executor.map(lambda _: worker(), range(6)))

    assert all(c.valid and c.token == "fresh-token" for c in results)
    assert refresh_calls == 1
    assert len(replace_calls) == 1
    assert replace_calls[0][1] == token_path
    assert json.loads(token_path.read_text(encoding="utf-8")) == {
        "token": "fresh-token",
        "refresh_token": "refresh-xyz",
    }
    assert list(tmp_path.glob("*.tmp")) == []


async def test_calendar_and_gmail_tools_are_async_and_run_concurrently(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calendar_tools = [
        calendar_mcp.get_event,
        calendar_mcp.insert_event,
        calendar_mcp.update_event,
        calendar_mcp.get_calendar,
        calendar_mcp.delete_event,
    ]
    gmail_tools = [
        gmail_mcp.create_draft,
        gmail_mcp.get_list_drafts,
        gmail_mcp.get_draft,
        gmail_mcp.send_draft,
        gmail_mcp.get_list_message,
        gmail_mcp.get_message,
    ]

    assert all(inspect.iscoroutinefunction(fn) for fn in calendar_tools)
    assert all(inspect.iscoroutinefunction(fn) for fn in gmail_tools)
    assert not hasattr(calendar_mcp, "get_google_service")
    assert not hasattr(gmail_mcp, "get_google_service")

    lock = threading.Lock()
    services: list[Any] = []
    encoded_body = urlsafe_b64encode("Xin chào từ email test".encode()).decode()

    class _Exec:
        def __init__(self, payload: Any) -> None:
            self._payload = payload

        def execute(self) -> Any:
            time.sleep(0.02)
            return self._payload

    class _FakeCalendarAPI:
        def __init__(self) -> None:
            self.closed = False

        def events(self) -> Any:
            class _Events:
                def list(self, **_kw: Any) -> _Exec:
                    return _Exec(
                        {
                            "items": [
                                {
                                    "id": "ev-1",
                                    "summary": "Họp nhóm",
                                    "start": {"dateTime": "2027-01-02T10:00:00+07:00"},
                                    "end": {"dateTime": "2027-01-02T11:00:00+07:00"},
                                }
                            ]
                        }
                    )

            return _Events()

        def close(self) -> None:
            self.closed = True

    class _FakeGmailAPI:
        def __init__(self) -> None:
            self.closed = False

        def users(self) -> Any:
            class _Drafts:
                def create(self, **_kw: Any) -> _Exec:
                    return _Exec({"id": "draft-123"})

                def get(self, **_kw: Any) -> _Exec:
                    return _Exec(
                        {
                            "message": {
                                "id": "msg-1",
                                "payload": {
                                    "mimeType": "text/plain",
                                    "headers": [{"name": "Subject", "value": "TEST"}],
                                    "body": {"data": encoded_body},
                                },
                            }
                        }
                    )

            class _Users:
                def drafts(self) -> _Drafts:
                    return _Drafts()

            return _Users()

        def close(self) -> None:
            self.closed = True

    def fake_get_google_service(api_name: str, _version: str) -> Any:
        svc = _FakeCalendarAPI() if api_name == "calendar" else _FakeGmailAPI()
        with lock:
            services.append(svc)
        return svc

    monkeypatch.setattr(google_auth, "get_google_service", fake_get_google_service)

    ev_res, draft_create_res, draft_get_res = await asyncio.gather(
        calendar_mcp.get_event(timeMin="2027-01-02T00:00:00+07:00"),
        gmail_mcp.create_draft(to="a@example.com", subject="HI", content="**Hello**"),
        gmail_mcp.get_draft(id="draft-123"),
    )

    assert ev_res == [
        {
            "Success": True,
            "id": "ev-1",
            "description": "Họp nhóm",
            "startTime": {"dateTime": "2027-01-02T10:00:00+07:00"},
            "endTime": {"dateTime": "2027-01-02T11:00:00+07:00"},
            "location": None,
        }
    ]
    assert draft_create_res == {
        "success": True,
        "message": "Draft created successfully",
        "draft_id": "draft-123",
    }
    assert draft_get_res["data"] == "<untrusted_email_content>Xin chào từ email test</untrusted_email_content>"
    assert len(services) == 3
    assert len({id(s) for s in services}) == 3
    assert all(s.closed for s in services)
