import asyncio
import os
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import google_auth_httplib2
import httplib2
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build

# If modifying these scopes, delete the file token.json.
SCOPES = [
    "https://www.googleapis.com/auth/calendar",
    "https://www.googleapis.com/auth/gmail.modify",
]

BASE_DIR = Path(__file__).resolve().parents[2]
CREDENTIALS_PATH = BASE_DIR / "credentials.json"
TOKEN_PATH = BASE_DIR / "token.json"
TOKEN_LOCK_TIMEOUT_SECONDS = 30.0
_LOCK_POLL_INTERVAL_SECONDS = 0.05

_TOKEN_LOCK = threading.Lock()


@contextmanager
def _token_file_lock(
    lock_path: Path,
    timeout: float = TOKEN_LOCK_TIMEOUT_SECONDS,
) -> Generator[None]:
    """Acquire a cross-process advisory lock on lock_path with timeout."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + timeout

    with open(lock_path, "a+b") as lock_file:
        lock_file.seek(0, os.SEEK_END)
        if lock_file.tell() == 0:
            lock_file.write(b"\0")
            lock_file.flush()

        if sys.platform == "win32":
            import msvcrt

            locked = False
            try:
                while True:
                    lock_file.seek(0)
                    try:
                        msvcrt.locking(lock_file.fileno(), msvcrt.LK_NBLCK, 1)
                        locked = True
                        break
                    except OSError as exc:
                        if time.monotonic() >= deadline:
                            raise TimeoutError(
                                f"Timed out waiting for token lock: {lock_path}"
                            ) from exc
                        time.sleep(_LOCK_POLL_INTERVAL_SECONDS)
                yield
            finally:
                if locked:
                    lock_file.seek(0)
                    msvcrt.locking(lock_file.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            locked = False
            try:
                while True:
                    try:
                        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                        locked = True
                        break
                    except BlockingIOError as exc:
                        if time.monotonic() >= deadline:
                            raise TimeoutError(
                                f"Timed out waiting for token lock: {lock_path}"
                            ) from exc
                        time.sleep(_LOCK_POLL_INTERVAL_SECONDS)
                yield
            finally:
                if locked:
                    fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def _atomic_write_text(target_path: Path, content: str) -> None:
    """Atomically write text to target_path via a same-directory temp file and os.replace."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=target_path.parent,
            prefix=f".{target_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            tmp_file.write(content)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        os.replace(tmp_path, target_path)
        tmp_path = None
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def _load_credentials(token_path: Path) -> Credentials | None:
    if not token_path.exists():
        return None
    return Credentials.from_authorized_user_file(str(token_path), SCOPES)


def create_credential() -> Credentials:
    """Load, refresh (double-checked under thread + file locks), and atomically persist creds."""
    token_path = Path(TOKEN_PATH)
    lock_path = token_path.with_suffix(".json.lock")

    creds = _load_credentials(token_path)
    if creds and creds.valid:
        return creds

    with _TOKEN_LOCK, _token_file_lock(lock_path):
        creds = _load_credentials(token_path)
        if creds and creds.valid:
            return creds

        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            flow = InstalledAppFlow.from_client_secrets_file(str(CREDENTIALS_PATH), SCOPES)
            creds = flow.run_local_server(port=0)

        _atomic_write_text(token_path, creds.to_json())
        return creds


def get_google_service(api_name: str, version: str) -> Any:
    """Build a fresh Google API service with an isolated httplib2.Http instance."""
    creds = create_credential()
    authed_http = google_auth_httplib2.AuthorizedHttp(creds, http=httplib2.Http())
    return build(api_name, version, http=authed_http, cache_discovery=False)


async def run_google_api_call[T](
    api_name: str,
    version: str,
    operation: Callable[[Any], T],
) -> T:
    """Execute a synchronous Google API operation in a worker thread with an isolated service."""

    def _worker() -> T:
        service = get_google_service(api_name, version)
        try:
            return operation(service)
        finally:
            close_fn = getattr(service, "close", None)
            if callable(close_fn):
                close_fn()

    return await asyncio.to_thread(_worker)
