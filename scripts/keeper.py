#!/usr/bin/env python3
"""One pooled Kaggle machine, driven from GitHub Actions.

Every machine runs this exact script; only the interval parameters differ:

  MACHINE              A|B|C|D|E
  APPLY_EVERY_MIN      how often to try for a GPU (default 5, randomised)
  REQUEUE_AFTER_MIN    delete + re-queue a kernel that has waited this long (default 11)
  MAX_SESSION_HOURS    how long a serving session may live (default 7)
  WINDOW_START/END     daily window in Asia/Shanghai (default 04:00-23:00)

The pool coordinator (Cloudflare Worker) decides who may keep a GPU: the first
machine that brings its tunnel up on 186 wins, the others drop their sessions.
"""
import json
import os
import random
import re
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from kagllm import hf_ops, notebook  # noqa: E402

BJ = timezone(timedelta(hours=8))

MACHINE = os.environ.get("MACHINE", "D").upper()
KAGGLE_USER = os.environ["KAGGLE_USER"]
SLUG = os.environ.get("KERNEL_SLUG", f"kagllm-{MACHINE.lower()}-qwen3-30b-a3b")
REF = f"{KAGGLE_USER}/{SLUG}"
REMOTE_PORT = int(os.environ.get("SSH_REMOTE_PORT", "18205"))

REPO = os.environ.get("MODEL_REPO", "lmstudio-community/Qwen3-30B-A3B-GGUF")
FILE = os.environ.get("MODEL_FILE", "Qwen3-30B-A3B-Q4_K_M.gguf")
NAME = os.environ.get("MODEL_NAME", "qwen3-30b-a3b")

APPLY_EVERY_MIN = float(os.environ.get("APPLY_EVERY_MIN", "5"))
REQUEUE_AFTER_MIN = float(os.environ.get("REQUEUE_AFTER_MIN", "11"))
MAX_SESSION_HOURS = float(os.environ.get("MAX_SESSION_HOURS", "7"))
# A RUNNING notebook still downloads the model before the tunnel exists; never requeue it early.
RUNNING_GRACE_MIN = float(os.environ.get("RUNNING_GRACE_MIN", "45"))
WINDOW_START = os.environ.get("WINDOW_START", "04:00")
WINDOW_END = os.environ.get("WINDOW_END", "23:00")
# Kaggle gives every account 30 h of GPU per week; stop applying before a session can be
# cut off mid-flight, so the account keeps a margin for the session already running.
QUOTA_GUARD_H = float(os.environ.get("QUOTA_GUARD_H", "28"))

POOL_URL = os.environ.get("POOL_URL", "").rstrip("/")
POOL_TOKEN = os.environ.get("POOL_TOKEN", "")

# Authoritative arbitration: the shared reverse tunnel on 186. Pool/KV metadata
# can go stale on quota-exhausted days; this SSH probe never lies.
SSH_HOST = os.environ.get("SSH_HOST", "43.143.234.186")
SSH_USER = os.environ.get("SSH_USER", "ubuntu")
SSH_KEY_B64 = os.environ.get("SSH_KEY_B64", "")

TIMEOUT_SECONDS = int(MAX_SESSION_HOURS * 3600) + 600
STATE_FILE = ROOT / f"state_{MACHINE}.json"
KERNEL_DIR = ROOT / f"kernel_{MACHINE}"
OUTPUT_DIR = ROOT / f"out_{MACHINE}"

URL_RE = re.compile(r"Base URL:\s*(https?://[^\s\"'\\,]+)")


def log(msg):
    print(f"[{MACHINE}] {msg}", flush=True)


def sh(cmd, timeout=600):
    log(f"$ {cmd}")
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return "", 124
    out = (p.stdout or "") + (p.stderr or "")
    if out.strip():
        print(out.strip()[-3000:], flush=True)
    return out, p.returncode


def state_read():
    if STATE_FILE.exists():
        try:
            return json.loads(STATE_FILE.read_text())
        except Exception:
            pass
    return {"last_apply": 0}


def state_write(s):
    STATE_FILE.write_text(json.dumps(s, indent=2), encoding="utf-8")


def bj_now():
    return datetime.now(BJ)


def minutes_of_day(dt):
    return dt.hour * 60 + dt.minute


def in_window():
    start = int(WINDOW_START.split(":")[0]) * 60 + int(WINDOW_START.split(":")[1])
    end = int(WINDOW_END.split(":")[0]) * 60 + int(WINDOW_END.split(":")[1])
    return start <= minutes_of_day(bj_now()) < end


# ---------------------------------------------------------------- pool client
def pool(path, payload=None, method="POST"):
    if not POOL_URL:
        return {}
    import urllib.request

    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(
        POOL_URL + path,
        data=data,
        method=method,
        headers={
            "authorization": f"Bearer {POOL_TOKEN}",
            "content-type": "application/json",
            "user-agent": "kaggle-pool-keeper/1.0",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.loads(r.read().decode())
    except Exception as e:
        log(f"pool {path} failed: {e}")
        return {}


def beat(running):
    """Tell the pool whether this machine is actually burning GPU time right now."""
    return pool("/beat", {"machine": MACHINE, "running": bool(running)})


def port_busy():
    """True if someone owns the shared 18205 tunnel on 186. Returns None if unknown.

    Uses the SSH key injected as a Secret, so it needs no KV and no new public port.
    Only the tunnel owner can bind 18205, so this is the real pool arbiter.
    """
    if not SSH_KEY_B64:
        return None
    import base64
    import tempfile as _tf
    try:
        with _tf.NamedTemporaryFile("w", suffix="_key", delete=False) as f:
            f.write(base64.b64decode(SSH_KEY_B64).decode())
            os.chmod(f.name, 0o600)
            key_path = f.name
        try:
            out, rc = sh(
                f"ssh -i {key_path} -o StrictHostKeyChecking=no -o ConnectTimeout=10 "
                f"-o BatchMode=yes {SSH_USER}@{SSH_HOST} "
                f"\"ss -lnt | grep -c ':{REMOTE_PORT} '\"",
                timeout=30,
            )
            if rc == 0:
                return out.strip().splitlines()[-1].strip() != "0"
        finally:
            os.unlink(key_path)
    except Exception as e:
        log(f"port probe failed: {e}")
    return None


def quota_exhausted(usage):
    """True once this account is close enough to its weekly GPU quota that it must stop applying.

    Kaggle's limit is 30 h/week. Racing for a GPU past 28 h risks having the live session
    killed mid-answer, so the machine parks itself: it keeps any queued kernel but never
    pushes a new one until the week rolls over.
    """
    if not usage:
        return False
    hours = float(usage.get("hours") or 0)
    if hours < QUOTA_GUARD_H:
        return False
    log(f"weekly GPU usage {hours:.2f} h (week {usage.get('week')}) >= guard {QUOTA_GUARD_H:.0f} h: not applying")
    return True


# ------------------------------------------------------------------ kaggle ops
def kaggle_status():
    out, rc = sh(f"kaggle kernels status {REF}", timeout=180)
    m = re.search(r"KernelWorkerStatus\.(\w+)", out)
    if m:
        return m.group(1).upper()
    return "NONE" if rc != 0 else "UNKNOWN"


def last_run_ts():
    out, _ = sh(f"kaggle kernels list --user {KAGGLE_USER} --search {SLUG} --page-size 50", timeout=180)
    for line in out.splitlines():
        if f"{KAGGLE_USER}/{SLUG}" in line:
            m = re.search(r"(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})", line)
            if m:
                return datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc).timestamp()
    return None


def generate_notebook():
    KERNEL_DIR.mkdir(exist_ok=True)
    nb = notebook.build(REPO, FILE, NAME, 0, time.time(), True, "auto", hf_ops.PUBLIC_CACHE_REPO)
    (KERNEL_DIR / f"{SLUG}.ipynb").write_text(nb, encoding="utf-8")
    meta = {
        "id": REF,
        "title": SLUG,
        "code_file": f"{SLUG}.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "dataset_sources": [f"{KAGGLE_USER}/kagllm-secrets"],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
        "docker_image_pinning_type": "original",
    }
    (KERNEL_DIR / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def push_kernel(st):
    generate_notebook()
    sh(f"kaggle kernels push -p {KERNEL_DIR} -t {TIMEOUT_SECONDS} --accelerator NvidiaTeslaT4", timeout=900)
    st["last_apply"] = time.time()
    st["pushes"] = int(st.get("pushes", 0)) + 1
    state_write(st)
    log(f"pushed attempt={st['pushes']}")


def delete_kernel():
    sh(f"kaggle kernels delete -y {REF}", timeout=180)


def find_url():
    urls = []
    out, _ = sh(f"timeout 45 kaggle kernels logs -f {REF}", timeout=90)
    urls += URL_RE.findall(out)
    out2, _ = sh(f"kaggle kernels logs {REF}", timeout=180)
    urls += URL_RE.findall(out2)
    OUTPUT_DIR.mkdir(exist_ok=True)
    sh(f"kaggle kernels output {REF} -p {OUTPUT_DIR} -o -q", timeout=300)
    for p in OUTPUT_DIR.rglob("*"):
        if p.is_file():
            try:
                urls += URL_RE.findall(p.read_text(errors="ignore"))
            except Exception:
                pass
    return urls[-1] if urls else None


# ------------------------------------------------------------------- one tick
def tick():
    st = state_read()
    now = time.time()

    if not in_window():
        # Outside 04:00-23:00 nothing may run. Check for a stray session at most every 10 min
        # instead of every tick, so five machines do not hammer the Kaggle API all night.
        if now - float(st.get("last_window_check") or 0) >= 600:
            st["last_window_check"] = now
            state_write(st)
            status = kaggle_status()
            if status in ("RUNNING", "QUEUED", "NEW_SCRIPT"):
                log(f"outside window ({WINDOW_START}-{WINDOW_END} BJ), stopping {status} kernel")
                delete_kernel()
        pool("/release", {"machine": MACHINE, "reason": "outside_window"})
        return

    status = kaggle_status()
    serving = bool(st.get("serving_url"))
    # Authoritative port probe. If 18205 is held, exactly one machine is serving;
    # everyone else must back off, regardless of what the pool metadata says.
    busy = port_busy() if not serving else False
    log(f"status={status} serving={serving} port_busy={busy}")
    if status != "RUNNING" and st.get("serving_url"):
        st.pop("serving_url", None)
        st["session_start"] = 0
        state_write(st)

    if status == "RUNNING":
        url = st.get("serving_url")
        if not url:
            url = find_url()
            if url:
                st["serving_url"] = url
                # The 7 h limit must survive a GitHub runner restart (fresh workspace).
                # Kaggle's lastRunTime is the authoritative session start; the local
                # value is only a cache. Take the earlier of the two.
                local_start = float(st.get("session_start") or 0)
                kaggle_start = last_run_ts() or 0
                candidates = [t for t in (local_start, kaggle_start) if t > 0]
                st["session_start"] = min(candidates) if candidates else now
                state_write(st)
        if not url:
            # Another machine may own the shared tunnel port. But on a fresh runner
            # (no local state) we may simply not have found our own Base URL yet, so
            # give the full grace period before dropping a RUNNING session.
            b = beat(True)
            age = (now - (last_run_ts() or float(st.get("last_apply") or now))) / 60
            if b.get("stop") and not busy:
                log(f"pool says stop before we ever served: {b.get('reason')} holder={b.get('holder')}")
                delete_kernel()
                st.pop("serving_url", None)
                st["session_start"] = 0
                state_write(st)
                return
            log(f"RUNNING but no Base URL yet ({age:.1f} min, grace {RUNNING_GRACE_MIN}, port_busy={busy})")
            if age >= RUNNING_GRACE_MIN:
                log("no tunnel in time, re-queueing")
                delete_kernel()
                push_kernel(st)
            return

        # Recompute from Kaggle's lastRunTime as a fallback so a lost local state
        # cannot reset the 7 h clock mid-session.
        start = min([t for t in (float(st.get("session_start") or 0), last_run_ts() or 0) if t > 0] or [now])
        served_h = (now - start) / 3600
        if served_h >= MAX_SESSION_HOURS:
            log(f"session reached {served_h:.2f} h (limit {MAX_SESSION_HOURS}), ending it")
            delete_kernel()
            st.pop("serving_url", None)
            st["session_start"] = 0
            state_write(st)
            pool("/release", {"machine": MACHINE, "reason": "max_session"})
            return

        claim = pool("/claim", {"machine": MACHINE, "port": REMOTE_PORT, "url": url})
        if claim and claim.get("ok"):
            log(f"SERVING {url} for {served_h:.2f} h (pool holder)")
            b = beat(True)
            if b.get("stop"):
                log(f"pool says stop: {b.get('reason')}")
                delete_kernel()
                st.pop("serving_url", None)
                st["session_start"] = 0
                state_write(st)
                pool("/release", {"machine": MACHINE, "reason": b.get("reason")})
            return

        # A failed /claim (network error, Worker 500, KV quota) must NOT be read as
        # "somebody else owns the pool". 18205 on 186 is the authoritative arbiter:
        # if our tunnel is serving, keep the GPU session and retry on the next tick.
        if not claim or claim.get("error"):
            log("pool /claim unavailable; keeping session because the 18205 tunnel is authoritative")
            return

        log(f"another machine holds the pool (holder={claim.get('holder')}, reason={claim.get('reason')}), dropping our session")
        delete_kernel()
        st.pop("serving_url", None)
        st["session_start"] = 0
        state_write(st)
        return

    if status in ("QUEUED", "NEW_SCRIPT"):
        b = beat(False)
        # One active notebook is enough. Back off if the pool says stop OR the
        # shared 18205 tunnel is held by the serving machine.
        if b.get("stop") or busy:
            log(f"pool says stop (holder={b.get('holder')}, reason={b.get('reason')}, port_busy={busy}), dropping queued kernel")
            delete_kernel()
            st.pop("serving_url", None)
            st["session_start"] = 0
            state_write(st)
            return
        queued_min = (now - (last_run_ts() or float(st.get("last_apply") or now))) / 60
        log(f"queued {queued_min:.1f} min (limit {REQUEUE_AFTER_MIN})")
        if quota_exhausted(b.get("usage")):
            # A queued kernel that suddenly wins a GPU would blow the remaining quota: drop it.
            log("over the weekly quota guard, dropping the queued kernel")
            delete_kernel()
            return
        if queued_min >= REQUEUE_AFTER_MIN:
            delete_kernel()
            push_kernel(st)
        return

    # NONE / COMPLETE / ERROR
    b = beat(False)
    if b.get("stop") or busy:
        log(f"pool says wait: {b.get('reason')} holder={b.get('holder')} port_busy={busy}")
        return
    if quota_exhausted(b.get("usage")):
        return
    wait = APPLY_EVERY_MIN * 60 * random.uniform(1.0, 2.0)
    since = now - float(st.get("last_apply") or 0)
    if since < wait:
        log(f"next GPU attempt in {(wait - since) / 60:.1f} min")
        return
    push_kernel(st)


if __name__ == "__main__":
    tick()
