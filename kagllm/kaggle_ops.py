"""Kaggle: account check, the private kagllm-secrets dataset, and starting/watching the kagllm-server run."""
import collections
import contextlib
import io
import json
import os
import tempfile
import threading
import time
from pathlib import Path

import requests

KERNEL_SLUG = "kagllm-server"
DATASET_SLUG = "kagllm-secrets"
SECRETS_FILE = "kagllm-secrets.json"
ACTIVE = ("QUEUED", "RUNNING", "NEW_SCRIPT")
# sys.stdout is process-wide: two threads swapping it at once can restore each other's dummy buffer
# and leave every later screen update going nowhere. One swap at a time.
_QUIET = threading.Lock()


def connect(token: str):
    """An authenticated KaggleApi for this API token. Raises ValueError if Kaggle rejects the token."""
    # The SDK prints a long "how to log in" text on failure (even at import); kagllm shows its own message.
    with _QUIET, contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        os.environ["KAGGLE_API_TOKEN"] = token
        from kaggle.api.kaggle_api_extended import AuthMethod, KaggleApi

        api = KaggleApi()
        try:
            api.authenticate()
        except SystemExit:
            raise ValueError("Kaggle rejected this API token.") from None
    # With a bad token the SDK silently falls back to other saved logins; don't let that pick another account.
    if api.config_values.get(api.CONFIG_NAME_AUTH_METHOD) != str(AuthMethod.ACCESS_TOKEN):
        raise ValueError("Kaggle rejected this API token.")
    return api


def gpu_quota(api) -> dict | None:
    """This week's GPU hours: {"used_h", "total_h", "resets"} (resets is a UTC datetime)."""
    from kagglesdk.kernels.types.kernels_api_service import ApiGetAcceleratorQuotaStatisticsRequest

    with api.build_kaggle_client() as kaggle:
        stats = kaggle.kernels.kernels_api_client.get_accelerator_quota_statistics(ApiGetAcceleratorQuotaStatisticsRequest())
    quota = stats.gpu_quota
    if quota is None:
        return None
    return {
        "used_h": quota.time_used.total_seconds() / 3600,
        "total_h": quota.total_time_allowed.total_seconds() / 3600,
        "resets": stats.quota_refresh_time,
    }


def delete_notebook(api, kernel_ref: str) -> None:
    """Delete kagllm's notebook. The only API way to cancel a run that is still queued: Kaggle's cancel call
    needs a session id that no API response contains. The next deploy recreates the notebook."""
    from kagglesdk.kernels.types.kernels_api_service import ApiDeleteKernelRequest

    request = ApiDeleteKernelRequest()
    request.user_name, request.kernel_slug = kernel_ref.split("/")
    with api.build_kaggle_client() as kaggle:
        kaggle.kernels.kernels_api_client.delete_kernel(request)


def username(api) -> str:
    return api.config_values[api.CONFIG_NAME_USER]


def status(api, kernel_ref: str) -> str:
    """Status of the latest (or given) run, e.g. QUEUED, RUNNING, COMPLETE, ERROR. NONE if it never ran."""
    try:
        state = api.kernels_status(kernel_ref).status
    except (requests.HTTPError, ValueError):
        return "NONE"
    return getattr(state, "name", str(state)).split(".")[-1].upper()


def upload_secrets(api, dataset_ref: str, secrets: dict) -> None:
    """Create or update the private dataset the run reads its tokens from, deleting older versions."""
    with tempfile.TemporaryDirectory() as folder:
        Path(folder, SECRETS_FILE).write_text(json.dumps(secrets), encoding="utf-8")
        meta = {"title": DATASET_SLUG, "id": dataset_ref, "licenses": [{"name": "unknown"}]}
        Path(folder, "dataset-metadata.json").write_text(json.dumps(meta), encoding="utf-8")
        if dataset_exists(api, dataset_ref):
            result = api.dataset_create_version(folder, "kagllm: tokens updated", quiet=True, delete_old_versions=True)
        else:
            result = api.dataset_create_new(folder, public=False, quiet=True)
    if getattr(result, "error", None):
        raise RuntimeError(f"Kaggle refused the kagllm-secrets dataset: {result.error}")
    for _ in range(60):  # a new dataset version takes a little while to process
        if _dataset_status(api, dataset_ref, tries=1) == "ready":
            return
        time.sleep(5)
    raise TimeoutError("The kagllm-secrets dataset is still processing on Kaggle; try again in a minute.")


def _dataset_status(api, dataset_ref: str, tries: int = 3) -> str | None:
    """The dataset's status, or None if Kaggle keeps refusing. A dataset answers 403 while it
    propagates right after creation and after it was deleted, so one refusal proves nothing."""
    for attempt in range(tries):
        try:
            return api.dataset_status(dataset_ref)
        except requests.HTTPError:
            if attempt == tries - 1:
                return None
            time.sleep(5)


def dataset_exists(api, dataset_ref: str, tries: int = 3) -> bool:
    """Does Kaggle still have this dataset? Retries, because a single 403 is ambiguous."""
    return _dataset_status(api, dataset_ref, tries) is not None


def start_run(api, user: str, notebook_json: str, dataset_ref: str, hours: float) -> int:
    """Push the notebook as a new version of the private kagllm-server notebook and run it on GPU T4 x2."""
    if not dataset_exists(api, dataset_ref):
        raise RuntimeError(
            f"The {dataset_ref} dataset is missing on Kaggle, so the run would start without its tokens. "
            "Run kagllm up again to recreate it."
        )
    with tempfile.TemporaryDirectory() as folder:
        Path(folder, f"{KERNEL_SLUG}.ipynb").write_text(notebook_json, encoding="utf-8")
        meta = {
            "id": f"{user}/{KERNEL_SLUG}",
            "title": KERNEL_SLUG,
            "code_file": f"{KERNEL_SLUG}.ipynb",
            "language": "python",
            "kernel_type": "notebook",
            "is_private": True,
            "enable_gpu": True,
            "enable_internet": True,
            "dataset_sources": [dataset_ref],
            "competition_sources": [],
            "kernel_sources": [],
            "model_sources": [],
            "docker_image_pinning_type": "original",  # same CUDA every run, so the llama.cpp cache keeps matching
        }
        Path(folder, "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        result = api.kernels_push(folder, timeout=str(int(hours * 3600)), acc="NvidiaTeslaT4")
    if result.error:
        raise RuntimeError(f"Kaggle refused the run: {result.error}")
    return result.version_number


def log_lines(api, kernel_ref: str):
    """Yield the run's log lines live, until the run ends. Kaggle drops a quiet stream every few minutes and a
    closed stream looks the same as a finished run, so only Kaggle's status ends this. The stream replays from
    the start after a reconnect; lines already seen are skipped."""
    seen = 0
    while True:
        try:
            with contextlib.closing(api.kernels_logs_stream(kernel_ref)) as events:
                for index, event in enumerate(events):
                    if index < seen:
                        continue
                    seen = index + 1
                    yield event.get("data") or ""
        except requests.RequestException:
            pass
        try:
            if status(api, kernel_ref) not in ACTIVE:
                return
        except requests.RequestException:
            pass  # your own network blipped; that says nothing about the run, so keep following it
        time.sleep(5)


def full_log(api, kernel_ref: str) -> str:
    """The saved log. Kaggle only saves it once a run has ended; use recent_log while it runs."""
    return api.kernels_logs(kernel_ref)


def recent_log(api, kernel_ref: str, seconds: float = 8, keep: int = 40) -> list[str]:
    """Last lines of a running session's live log, read for a few seconds (the stream replays from the start)."""
    lines: collections.deque[str] = collections.deque(maxlen=keep)
    done = threading.Event()

    def read():
        for line in log_lines(api, kernel_ref):
            if done.is_set():  # log_lines follows until the run ends; this reader only wanted a few seconds
                return
            lines.append(line.rstrip("\n"))

    reader = threading.Thread(target=read, daemon=True)
    reader.start()
    reader.join(seconds)
    done.set()
    return list(lines)
