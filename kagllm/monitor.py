"""Live state of one account's server for the dashboard, refreshed by background threads.

- Kaggle run status, every 20 s.
- GPU stats, from the `[kagllm] gpu ...` lines the running notebook prints to its live log.
- Whether the public URL answers, every 20 s.
"""
import os
import sys
import threading
import time
from dataclasses import dataclass, field

import requests

from . import config, kaggle_ops, notebook

STATUS_EVERY = 20
HEALTH_EVERY = 20
QUOTA_EVERY = 300  # GPU hours change slowly


@dataclass
class Snapshot:
    status: str = "CHECKING"
    gpus: list[dict] = field(default_factory=list)
    gpus_at: float | None = None
    url_ok: bool | None = None
    latency_ms: int | None = None
    checked_at: float | None = None
    error: str | None = None
    url: str | None = None  # from the run's own log, so it's never a stale saved URL
    stopped: bool = False  # the run's log says it stopped (Kaggle may still show it running while it closes)
    quota: dict | None = None  # this week's GPU hours, from kaggle_ops.gpu_quota


class Monitor:
    def __init__(self, profile: config.Profile, api=None):
        """`api`: a KaggleApi connected in the main thread. Connecting inside the threads swaps the
        process-wide stdout while the dashboard is drawing."""
        self.profile = profile
        self.api = api
        self.run = config.profile_state(profile.name).get("last_run") or {}
        self.snapshot = Snapshot()
        self._lock = threading.Lock()
        self._stop = threading.Event()

    def start(self) -> "Monitor":
        for target in (self._poll_status, self._read_log, self._check_url):
            threading.Thread(target=target, daemon=True).start()
        return self

    def stop(self) -> None:
        """Threads are daemons blocked on network reads; they notice the flag at their next step."""
        self._stop.set()

    def get(self) -> Snapshot:
        with self._lock:
            return Snapshot(**vars(self.snapshot))

    def _set(self, **values) -> None:
        with self._lock:
            for key, value in values.items():
                setattr(self.snapshot, key, value)

    def _poll_status(self) -> None:
        api, quota_at = None, 0.0
        while not self._stop.is_set():
            try:
                api = api or self.api or kaggle_ops.connect(self.profile.kaggle_token)
                self._set(status=kaggle_ops.status(api, self.profile.kernel_ref), checked_at=time.time(), error=None)
            except Exception as e:  # keep the dashboard alive through network trouble
                self._set(error=f"Kaggle: {e}")
            if api and time.time() - quota_at > QUOTA_EVERY:
                try:
                    self._set(quota=kaggle_ops.gpu_quota(api))
                    quota_at = time.time()
                except Exception:  # the GPU-hours line is optional; keep the last value
                    pass
            self._stop.wait(STATUS_EVERY)

    def _read_log(self) -> None:
        api = None
        while not self._stop.is_set():
            if self.get().status not in ("RUNNING", "CHECKING"):
                self._stop.wait(STATUS_EVERY)
                continue
            try:
                api = api or self.api or kaggle_ops.connect(self.profile.kaggle_token)
                for line in kaggle_ops.log_lines(api, self.profile.kernel_ref):
                    if self._stop.is_set():
                        return
                    self.consume(line)
            except Exception:  # stream dropped; reconnect after a pause
                pass
            self._stop.wait(10)

    def consume(self, line: str) -> None:
        """Take what the dashboard needs from one line of the run's log."""
        gpus = notebook.parse_gpus(line)
        if gpus:
            self._set(gpus=gpus, gpus_at=time.time())
        url = notebook.parse_url(line)
        if url:
            self._set(url=url)
        stage = notebook.parse_stage(line)
        if stage and stage[0] == "stopped":
            self._set(stopped=True)

    def _check_url(self) -> None:
        while not self._stop.is_set():
            url = self.get().url or self.run.get("url")
            if url:
                start = time.monotonic()
                try:
                    ok = requests.get(url.removesuffix("/v1") + "/health", timeout=10).status_code == 200
                    self._set(url_ok=ok, latency_ms=int((time.monotonic() - start) * 1000))
                except requests.RequestException:
                    self._set(url_ok=False, latency_ms=None)
            self._stop.wait(HEALTH_EVERY)


# ---------------------------------------------------------------- single-key input


if os.name == "nt":
    import msvcrt

    class KeyReader:
        """Non-blocking single keys. Use as a context manager; leave it before showing a prompt."""

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            while msvcrt.kbhit():  # drop keys typed while we weren't looking
                msvcrt.getwch()

        def read(self, timeout: float) -> str | None:
            end = time.monotonic() + timeout
            while time.monotonic() < end:
                if msvcrt.kbhit():
                    key = msvcrt.getwch()
                    if key in ("\x00", "\xe0"):  # arrows/F-keys come as two characters
                        msvcrt.getwch()
                        continue
                    return key.lower()
                time.sleep(0.05)
            return None

else:
    import select
    import termios
    import tty

    class KeyReader:
        """Non-blocking single keys. Use as a context manager; leave it before showing a prompt."""

        def __enter__(self):
            self.fd = sys.stdin.fileno()
            self.saved = termios.tcgetattr(self.fd)
            tty.setcbreak(self.fd)
            return self

        def __exit__(self, *exc):
            termios.tcsetattr(self.fd, termios.TCSADRAIN, self.saved)

        def read(self, timeout: float) -> str | None:
            ready, _, _ = select.select([sys.stdin], [], [], timeout)
            return sys.stdin.read(1).lower() if ready else None
