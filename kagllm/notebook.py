"""The Kaggle notebook kagllm runs: restore llama.cpp, download the model, serve it, open an ngrok tunnel.

Each cell prints a `[kagllm] stage <name> <detail>` marker so the CLI can show progress,
and the tunnel cell prints `Base URL: <url>`.
"""
import json
import re

STAGE_MARKER = re.compile(r"\[kagllm\] stage (\w+)[ \t]*([^\r\n\\\"]*)")  # detail stops at JSON escapes
URL_LINE = re.compile(r"Base URL:\s*(https://[^\s\"'\\]+)")
GPU_LINE = re.compile(r"\[kagllm\] gpu ([\d,.| ]+)")

SETUP_CELL = """print("[kagllm] stage setup", flush=True)
import os, sys, json, subprocess, shutil, time
from pathlib import Path

ROOT = Path('/tmp/qwen-kaggle')  # keep: the cached llama.cpp binary expects this path
ROOT.mkdir(parents=True, exist_ok=True)
PORT = 8000

gpus = subprocess.check_output(['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'], text=True).strip().splitlines()
assert len(gpus) == 2 and all('T4' in gpu for gpu in gpus), f'Expected GPU T4 x2, got {gpus}'
assert shutil.which('nvcc') and shutil.which('cmake') and shutil.which('git'), 'nvcc, cmake and git are required.'
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-U', 'huggingface_hub>=2.5,<3', 'pyngrok>=9,<10', 'requests'], check=True)"""

SECRETS_CELL = """found = list(Path('/kaggle/input').rglob('kagllm-secrets.json'))
assert found, 'The kagllm-secrets dataset is not attached to this notebook.'
SECRETS = json.loads(found[0].read_text())
API_KEY = SECRETS['api_key']
HF_TOKEN = SECRETS['hf_token']
NGROK_TOKEN = SECRETS['ngrok_token']
NGROK_DOMAIN = SECRETS.get('ngrok_domain')
os.environ['HF_TOKEN'] = HF_TOKEN
print('Tokens loaded.')"""

STOP_WATCHER_CELL = """# Watch for `kagllm down` from the start: a stop file newer than DEPLOYED_AT ends the run at any stage.
import threading
from huggingface_hub import HfApi, hf_hub_download

api = HfApi(token=HF_TOKEN)
CACHE_REPO = f"{api.whoami()['name']}/kaggle-llama-cache"
api.create_repo(CACHE_REPO, private=True, exist_ok=True)
READY = False  # the keep-alive cell sets this once the server is up
STOP_CHECK_EVERY = 20


def stop_requested():
    try:
        if not api.file_exists(CACHE_REPO, "kagllm-stop.txt"):
            return False
        stop = hf_hub_download(CACHE_REPO, "kagllm-stop.txt", force_download=True, local_dir=str(ROOT / "stop"))
        return float(Path(stop).read_text().strip()) > DEPLOYED_AT
    except Exception as e:  # a network blip must neither stop nor crash the run
        print("stop check failed:", e, flush=True)
        return False


def stop_now():
    print("[kagllm] stage stopped", flush=True)
    if globals().get("server") is not None:
        server.terminate()
    if not READY:
        os._exit(0)  # still downloading or loading: end the run right away
    # serving: the keep-alive loop sees the server exit and the notebook ends normally


def watch_for_stop():
    while True:
        time.sleep(STOP_CHECK_EVERY)
        if stop_requested():
            stop_now()
            return


threading.Thread(target=watch_for_stop, daemon=True).start()
print("Stop watcher on.")"""

# How llama.cpp is built for Kaggle's T4s. Also printed in the public cache's README.
CMAKE_FLAGS = [
    "-DCMAKE_BUILD_TYPE=Release", "-DGGML_CUDA=ON", "-DCMAKE_CUDA_ARCHITECTURES=75",
    "-DGGML_CUDA_NCCL=OFF", "-DGGML_CUDA_NO_VMM=ON", "-DGGML_CCACHE=OFF", "-DLLAMA_BUILD_TESTS=OFF",
    "-DCMAKE_LIBRARY_PATH=/usr/local/nvidia/lib64",
]

_LLAMA_CELL = """import hashlib, re
from huggingface_hub import HfApi, hf_hub_download

SRC = ROOT / "llama.cpp"
BUILD = SRC / "build"
SERVER = BUILD / "bin" / "llama-server"

# A binary built for one CUDA version won't load on another, so the CUDA version is part of the cache key.
cuda_version = re.search(r"V(\\d+\\.\\d+\\.\\d+)", subprocess.check_output(["nvcc", "--version"], text=True)).group(1)
CACHE_FILE = f"llama-server-cuda{cuda_version}-sm75.tar.gz"  # api and CACHE_REPO come from the stop-watcher cell

# Where llama.cpp comes from: your private cache, then kagllm's public cache (checksum-verified), then a fresh build.
sources = {"auto": ["private", "public", "build"], "public": ["public"], "build": ["build"]}[LLAMA_FROM]
if LLAMA_FROM == "auto" and not USE_PUBLIC_CACHE:
    sources.remove("public")
for source in sources:
    if source == "private" and api.file_exists(CACHE_REPO, CACHE_FILE):
        print("[kagllm] stage llama restoring from your cache", flush=True)
        tarball = hf_hub_download(repo_id=CACHE_REPO, filename=CACHE_FILE, local_dir=str(ROOT))
        break
    if source == "public" and api.file_exists(PUBLIC_CACHE_REPO, CACHE_FILE):
        print("[kagllm] stage llama from the kagllm public cache", flush=True)
        manifest = json.loads(Path(hf_hub_download(PUBLIC_CACHE_REPO, "manifest.json", local_dir=str(ROOT / "public"))).read_text())
        tarball = hf_hub_download(PUBLIC_CACHE_REPO, CACHE_FILE, local_dir=str(ROOT / "public"))
        digest = hashlib.sha256(Path(tarball).read_bytes()).hexdigest()
        assert digest == manifest["builds"][CACHE_FILE]["sha256"], "Public llama.cpp build failed its checksum; not using it."
        break
    if source == "build":
        print(f"[kagllm] stage llama building for CUDA {cuda_version} (one time, about 45 minutes)", flush=True)
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp.git", str(SRC)], check=True)
        subprocess.run(["cmake", "-S", str(SRC), "-B", str(BUILD), *__CMAKE_FLAGS__], check=True)
        subprocess.run(["cmake", "--build", str(BUILD), "--config", "Release", "--target", "llama-server", "-j", "4"], check=True)
        commit = subprocess.check_output(["git", "-C", str(SRC), "rev-parse", "--short", "HEAD"], text=True).strip()
        (SERVER.parent / "BUILD_INFO.txt").write_text(f"llama.cpp {commit}\\nCUDA {cuda_version}\\nsm_75\\n")
        tarball = ROOT / CACHE_FILE
        subprocess.run(["tar", "-czf", str(tarball), "-C", str(BUILD), "bin"], check=True)  # keeps .so symlinks
        api.upload_file(path_or_fileobj=str(tarball), path_in_repo=CACHE_FILE, repo_id=CACHE_REPO)
        break
else:
    raise RuntimeError(f"No llama.cpp build for CUDA {cuda_version} in: {', '.join(sources)}.")

if source != "build":
    BUILD.mkdir(parents=True, exist_ok=True)
    subprocess.run(["tar", "-xzf", str(tarball), "-C", str(BUILD)], check=True)
assert SERVER.is_file(), "llama-server binary not found."
os.environ["LD_LIBRARY_PATH"] = f"{SERVER.parent}:{os.environ.get('LD_LIBRARY_PATH', '')}"
subprocess.run([str(SERVER), "--list-devices"], check=True)"""
LLAMA_CELL = _LLAMA_CELL.replace("__CMAKE_FLAGS__", json.dumps(CMAKE_FLAGS))

MODEL_CELL = """print(f"[kagllm] stage download {MODEL_FILE}", flush=True)
MODEL_PATH = hf_hub_download(repo_id=MODEL_REPO, filename=MODEL_FILE, local_dir=str(ROOT / "models"))
print("Model downloaded:", MODEL_PATH)"""

# Lines of llama-server's own log worth relaying to the run log (shown by `kagllm logs` as "[llama] ...").
SERVER_LOG_PATTERN = r"error|warn|fail|exceed|truncat|out of memory|llama_params_fit|n_ctx_slot|context size"
MIN_AUTO_CONTEXT = 16384  # coding agents need about this much just for their instructions

SERVER_ARGS_SNIPPET = """def server_args(context):
    # context 0 = auto: llama.cpp's --fit picks the largest context that fits the model and the GPUs'
    # free memory. It only adjusts arguments that are NOT set, so auto mode sets no layout at all.
    if context:
        return ["--ctx-size", str(context), "--n-gpu-layers", "all", "--split-mode", "layer", "--tensor-split", "1,1"]
    return ["--fit", "on", "--fit-ctx", "__MIN_AUTO_CONTEXT__"]
""".replace("__MIN_AUTO_CONTEXT__", str(MIN_AUTO_CONTEXT))

_SERVER_CELL = """print(f"[kagllm] stage server {MODEL_NAME}, {CONTEXT or 'auto'} context", flush=True)
import requests

__SERVER_ARGS_SNIPPET__
LOG = ROOT / "server.log"
env = os.environ.copy()
env["CUDA_VISIBLE_DEVICES"] = "0,1"
env["LLAMA_API_KEY"] = API_KEY

cmd = [
    str(SERVER),
    "--model", str(MODEL_PATH),
    "--alias", MODEL_NAME,
    "--host", "127.0.0.1",
    "--port", str(PORT),
    *server_args(CONTEXT),
    "--flash-attn", "on",
    "--cache-type-k", "q8_0",   # compact KV cache so long context fits in GPU memory
    "--cache-type-v", "q8_0",
    "--parallel", "1",
    "--jinja",
    "--no-webui",
]
with LOG.open("w") as log:
    server = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)


def relay_server_log():
    # Copy the important lines of llama-server's log into the run log, so `kagllm logs` shows real errors.
    important = re.compile(__SERVER_LOG_PATTERN__, re.I)
    with LOG.open(errors="replace") as f:
        while True:
            line = f.readline()
            if not line:
                if server.poll() is not None:
                    return
                time.sleep(1)
            elif important.search(line):
                print("[llama] " + line.rstrip()[:300], flush=True)


threading.Thread(target=relay_server_log, daemon=True).start()

LOCAL_URL = f"http://127.0.0.1:{PORT}"
for _ in range(400):
    if server.poll() is not None:
        print(LOG.read_text()[-5000:])
        raise RuntimeError("llama-server exited while loading the model (see its log above).")
    try:
        if requests.get(LOCAL_URL + "/health", timeout=3).status_code == 200:
            break
    except requests.RequestException:
        pass
    time.sleep(3)
else:
    server.terminate()
    raise TimeoutError("llama-server did not become ready in 20 minutes.")
print(f"{MODEL_NAME} is ready.")"""
SERVER_CELL = _SERVER_CELL.replace("__SERVER_ARGS_SNIPPET__", SERVER_ARGS_SNIPPET).replace(
    "__SERVER_LOG_PATTERN__", repr(SERVER_LOG_PATTERN)
)

ARBITER_CELL = """print("[kagllm] stage arbiter", flush=True)
import threading

# Five accounts race for one port on the 186 host, and only one `ssh -R` can bind it. Claiming
# it here — before the model download — means the four losers exit in seconds instead of
# burning a full model load worth of GPU quota. Whoever holds the port owns the pool slot.
SSH_HOST = SECRETS.get("ssh_host")
SSH_USER = SECRETS.get("ssh_user") or "ubuntu"
SSH_PORT = int(SECRETS.get("ssh_port") or 22)
SSH_REMOTE_PORT = int(SECRETS.get("ssh_remote_port") or 0)
SSH_KEY = SECRETS.get("ssh_private_key")
if not (SSH_HOST and SSH_KEY and SSH_REMOTE_PORT):
    raise RuntimeError("No reverse-tunnel config in the secrets dataset; ngrok is not used any more.")

if not shutil.which("ssh"):
    subprocess.run(["apt-get", "update", "-qq"], check=False)
    subprocess.run(["apt-get", "install", "-y", "-qq", "openssh-client"], check=False)
key_path = Path("/tmp/kagllm_tunnel_key")
key_path.write_text(SSH_KEY if SSH_KEY.endswith("\\n") else SSH_KEY + "\\n")
os.chmod(key_path, 0o600)
SSH_OPTS = ["-T", "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
            "-o", "ExitOnForwardFailure=yes", "-o", "ServerAliveInterval=15",
            "-o", "ServerAliveCountMax=3", "-o", "TCPKeepAlive=yes", "-o", "LogLevel=ERROR",
            "-i", str(key_path), "-p", str(SSH_PORT)]
SSH_DEST = f"{SSH_USER}@{SSH_HOST}"
SSH_FWD = ["ssh", "-N"] + SSH_OPTS + ["-R", f"127.0.0.1:{SSH_REMOTE_PORT}:127.0.0.1:{PORT}", SSH_DEST]

stopping = False
ssh_proc = None
TUNNEL_FAILS = 0


def supervise_tunnel():
    # Keep the reverse tunnel up for the whole session; give up only when the port is taken.
    global ssh_proc, TUNNEL_FAILS
    ssh_proc = first
    while not stopping:
        try:
            rc = ssh_proc.wait()
        except Exception:
            rc = -1
        if stopping:
            return
        print(f"[kagllm] ssh tunnel exited rc={rc}, reconnecting in 5 s", flush=True)
        time.sleep(5)
        try:
            proc = subprocess.Popen(SSH_FWD, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        except Exception as e:
            print("[kagllm] ssh tunnel error:", e, flush=True)
            TUNNEL_FAILS += 1
            continue
        time.sleep(10)
        if proc.poll() is not None:
            TUNNEL_FAILS += 1
            err = (proc.stderr.read() or b"").decode("utf-8", "replace").strip()
            print(f"[kagllm] tunnel re-bind refused ({TUNNEL_FAILS}): {err[-300:]}", flush=True)
        else:
            TUNNEL_FAILS = 0
            ssh_proc = proc
            print("[kagllm] tunnel back up", flush=True)


first = subprocess.Popen(SSH_FWD, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
_start = time.time()
while time.time() - _start < 8:  # a refused bind kills ssh almost immediately
    if first.poll() is not None:
        err = (first.stderr.read() or b"").decode("utf-8", "replace").strip()
        raise RuntimeError(
            f"reverse tunnel to {SSH_DEST}:{SSH_REMOTE_PORT} refused (another machine owns the port?): {err[-400:]}"
        )
    time.sleep(0.5)
if first.poll() is not None:
    err = (first.stderr.read() or b"").decode("utf-8", "replace").strip()
    raise RuntimeError(
        f"reverse tunnel to {SSH_DEST}:{SSH_REMOTE_PORT} refused (another machine owns the port?): {err[-400:]}"
    )
threading.Thread(target=supervise_tunnel, daemon=True).start()
BASE_URL = f"http://127.0.0.1:{SSH_REMOTE_PORT}/v1"
print(f"[kagllm] stage arbiter won port {SSH_REMOTE_PORT}", flush=True)"""

TUNNEL_CELL = """print("[kagllm] stage tunnel", flush=True)
check = requests.get(LOCAL_URL + "/v1/models", headers={"Authorization": "Bearer invalid-test-key"}, timeout=10)
assert check.status_code in (401, 403), "The server accepted a wrong API key; refusing to expose it."

if ssh_proc is None or ssh_proc.poll() is not None:
    raise RuntimeError("the reverse tunnel claimed at startup is gone; another machine may own the port now.")
print("[kagllm] reverse tunnel up via", SSH_DEST, flush=True)
print("Base URL:", BASE_URL, flush=True)"""

KEEP_ALIVE_CELL = """# Serve until the stop watcher ends llama-server (`kagllm down`) or the run hits its time limit.
# Every 15 s, report GPU load for the kagllm dashboard: "[kagllm] gpu index,util%,mem_used_MiB,mem_total_MiB,temp_C | ..."
print("[kagllm] stage ready", flush=True)
READY = True
GPU_QUERY = ["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used,memory.total,temperature.gpu", "--format=csv,noheader,nounits"]
while server.poll() is None:
    time.sleep(15)
    if TUNNEL_FAILS >= 6:  # ~90 s of failed re-binds: the port belongs to another machine now
        print("[kagllm] reverse tunnel is gone for good; ending the run instead of burning GPU quota", flush=True)
        break
    try:
        rows = subprocess.check_output(GPU_QUERY, text=True).strip().splitlines()
        print("[kagllm] gpu " + " | ".join(",".join(v.strip() for v in row.split(",")) for row in rows), flush=True)
    except Exception as e:  # stats are nice to have; never let them end the run
        print("gpu stats failed:", e)
stopping = True
_tunnel_proc = globals().get("ssh_proc")
if _tunnel_proc is not None:
    try:
        _tunnel_proc.terminate()
    except Exception:
        pass
if "ngrok" in globals():
    ngrok.kill()"""


# A free Hugging Face account has 100 GB of private storage in total, shared with your llama.cpp builds.
MAX_CACHE_GB = 60
NO_RAW_FILES = r"(?!)"  # a regex that never matches: used when a model has no repo files to skip
# Strata prints its own progress; kagllm turns the milestones into stage markers and relays the rest as "[strata] ...".
STRATA_STAGES = [
    (r"downloading the model files", "download"),
    (r"checking that the model files are complete|preparing the model data|packing the experts|preparing the draft layer", "download"),
    (r"starting the engine|\bloading the model|strata is serving", "server"),
]
STRATA_PROGRESS = r"\d+(\.\d+)?%|still working|eta\b|\d+(\.\d+)? ?[MG]B/"

_STRATA_CELL = """print("[kagllm] stage strata", flush=True)
import re, requests

DATA = Path('/tmp/strata-data')  # Strata's download plus its one-time prepared files
DATA.mkdir(parents=True, exist_ok=True)
os.environ['STRATA_KEY'] = API_KEY  # --api-key-env names the variable to read the key from

STRATA = shutil.which('strata')
if not STRATA:
    print('[kagllm] stage strata installing Strata itself (one time)', flush=True)  # launch fetches the engine after this
    subprocess.run('cd /tmp && curl -fsSL --connect-timeout 15 --max-time 120 '
                   'https://github.com/Niko1221/Strata/releases/latest/download/install.sh -o install.sh && sh install.sh',
                   shell=True, check=True)
    os.environ['PATH'] = '/root/.local/bin:' + os.environ.get('PATH', '')  # where the installer puts strata
    STRATA = shutil.which('strata')
assert STRATA, 'strata is not on PATH after installing it.'
ENGINE = subprocess.check_output([STRATA, '--version'], text=True).strip()
print('[strata] engine ' + ENGINE, flush=True)
MAX_CACHE_GB = __MAX_CACHE_GB__
ENGINE_VERSION = re.sub(r'[^\\w.-]+', '-', ENGINE)  # "strata 0.4.2" -> "strata-0.4.2": one folder name, no "/"
MODEL_PART = f'{FAMILY}-{MODEL_ID}-sm75'  # one folder per model
CACHE_KEY = f'strata/{ENGINE_VERSION}/{MODEL_PART}'  # a new engine version means new prepared files
RAW = re.compile(__RAW_PATTERN__, re.I)  # names copied straight from the repo: re-downloading them is quicker than storing them


def prepared(path):
    return not RAW.search(str(path.relative_to(DATA)))


def restore_cache():
    # Strata looks for its prepared files where it left them, so the file check, the expert packing and the draft
    # layer run once per engine version and model instead of once per run.
    files = [f for f in api.list_repo_files(CACHE_REPO) if f.startswith(CACHE_KEY + '/')]
    if not files:
        print('[kagllm] stage strata your cache has no prepared files yet (first run does the work)', flush=True)
        return
    print(f'[kagllm] stage strata restoring prepared files from your cache ({len(files)} files)', flush=True)
    for name in files:
        target = DATA / name[len(CACHE_KEY) + 1:]
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(hf_hub_download(repo_id=CACHE_REPO, filename=name, local_dir=str(ROOT / 'cache')), str(target))


restore_cache()

_STAGES = __STAGES__
_PROGRESS = re.compile(__PROGRESS__, re.I)
announced, shown = [], set()
last_marker = {'at': 0.0, 'kind': ''}


def relay(line):
    line = line.rstrip()
    if not line:
        return
    kind = re.sub(r'\\d+(\\.\\d+)?', '#', line)[:60]  # the line without its numbers
    for pattern, stage in _STAGES:
        if re.search(pattern, line, re.I):
            if stage in announced and stage != announced[-1]:
                return  # never step back to a finished stage
            # Repeats keep the CLI's progress current: every new kind of line, and the same kind every 30 s.
            if stage not in announced or kind != last_marker['kind'] or time.monotonic() - last_marker['at'] >= 30:
                if stage not in announced:
                    announced.append(stage)
                last_marker.update(at=time.monotonic(), kind=kind)
                print(f'[kagllm] stage {stage} ' + line[:60], flush=True)
            return
    if _PROGRESS.search(line):
        if kind in shown:  # one line per kind of progress, or the log floods
            return
        shown.add(kind)
    print('[strata] ' + line[:300], flush=True)


def launch_args(context):
    return [STRATA, 'launch', '--family', FAMILY, '--model', MODEL_ID, '--yes', '--no-tui',
            '--gpu', '0,1', '--vision', 'off', '--port', str(PORT), '--api-key-env', 'STRATA_KEY',
            '--data-dir', str(DATA), '--context', context]


def launch(context):
    # launch installs the engine, downloads the model and returns once the server answers; it keeps serving.
    print(f'[kagllm] stage strata launching {FAMILY} {MODEL_ID} at {context} context', flush=True)
    proc = subprocess.Popen(launch_args(context), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, errors='replace')
    for line in proc.stdout:
        relay(line)
    return proc.wait()


def serving():
    try:
        r = requests.get(f'http://127.0.0.1:{PORT}/v1/models', headers={'Authorization': f'Bearer {API_KEY}'}, timeout=5)
        return r.status_code == 200
    except requests.RequestException:
        return False


def wait_serving(minutes):
    deadline = time.monotonic() + minutes * 60
    while time.monotonic() < deadline:
        if serving():
            return True
        time.sleep(5)
    return False


launch(CONTEXT)
if not wait_serving(2):
    # 256k is what was tested; a context that never comes up gets one try at a smaller one.
    print(f'[kagllm] stage strata {CONTEXT} context did not come up; retrying at {RETRY_CONTEXT}', flush=True)
    subprocess.run([STRATA, 'launch', '--stop'], timeout=120)
    time.sleep(10)
    launch(RETRY_CONTEXT)
    CONTEXT = RETRY_CONTEXT
assert wait_serving(15), f'Strata never served at {CONTEXT} context (see the [strata] lines above).'

for path in sorted((p for p in DATA.rglob('*') if p.is_file()), key=lambda p: p.stat().st_size, reverse=True):
    print(f'[strata] data {path.stat().st_size / 1e9:7.2f} GB {path}', flush=True)  # the cache saves the prepared ones


def drop_old_keys():
    # Prepared files only work with the engine that made them, so older version folders are dead weight on your quota.
    stale = [f for f in api.list_repo_files(CACHE_REPO)
             if f.startswith('strata/') and f.split('/')[2] == MODEL_PART and not f.startswith(CACHE_KEY + '/')]
    if not stale:
        return
    for f in stale:
        api.delete_file(repo_id=CACHE_REPO, path_in_repo=f, commit_message='kagllm: prepared files for one engine version only')
    print(f'[strata] cache dropped {len(stale)} files from older Strata versions', flush=True)


def save_cache():
    # Runs in a thread, so the URL appears while your cache fills; a failed upload must never end the run.
    files = [p for p in DATA.rglob('*') if p.is_file() and prepared(p)]
    total = sum(p.stat().st_size for p in files) / 1e9
    if not files:
        print('[strata] cache nothing prepared to cache', flush=True)
        return
    if total > MAX_CACHE_GB:
        print(f'[strata] cache skipped: {total:.1f} GB would eat your 100 GB private quota, and every engine version '
              'is a fresh copy. Upgrade at huggingface.co/settings/billing if you want it cached.', flush=True)
        return
    started = time.time()
    stage = ROOT / 'cache-stage'
    for p in files:
        link = stage / CACHE_KEY / p.relative_to(DATA)  # symlinks, so staging the upload costs no disk
        link.parent.mkdir(parents=True, exist_ok=True)
        if link.is_symlink() or link.exists():
            link.unlink()
        os.symlink(str(p), str(link))
    print(f'[strata] cache uploading {total:.1f} GB ({len(files)} files)', flush=True)
    try:
        # huggingface_hub 2.x: upload_folder streams, splits big folders into several commits and resumes.
        api.upload_folder(repo_id=CACHE_REPO, folder_path=str(stage), commit_message='kagllm: Strata prepared files')
        print(f'[strata] cache uploaded {total:.1f} GB in {time.time() - started:.0f} s', flush=True)
        drop_old_keys()
    except Exception as e:
        print(f'[strata] cache update failed (the run keeps going): {e}', flush=True)


threading.Thread(target=save_cache, daemon=True).start()


class StrataServer:  # stands in for llama-server's Popen in the tunnel, keep-alive and stop cells
    misses = 0

    def poll(self):  # None while serving; tolerate 3 failed checks in a row before giving up
        if serving():
            self.misses = 0
            return None
        self.misses += 1
        return None if self.misses <= 3 else 1

    def terminate(self):
        subprocess.run([STRATA, 'launch', '--stop'], timeout=120)


server = StrataServer()
LOCAL_URL = f'http://127.0.0.1:{PORT}'
print(f'{MODEL_NAME} is serving.')"""
STRATA_CELL = (_STRATA_CELL.replace("__STAGES__", json.dumps(STRATA_STAGES)).replace("__PROGRESS__", repr(STRATA_PROGRESS))
               .replace("__MAX_CACHE_GB__", json.dumps(MAX_CACHE_GB)))


def strata_settings_cell(family: str, model: str, name: str, context: str, retry_context: str, deployed_at: float) -> str:
    """The run's Strata choices, in the first cell so the stop watcher sees DEPLOYED_AT before anything starts."""
    return "\n".join([
        "# Written by kagllm for this run.",
        f"FAMILY = {json.dumps(family)}",
        f"MODEL_ID = {json.dumps(model)}",
        f"MODEL_NAME = {json.dumps(name)}",
        f"CONTEXT = {json.dumps(context)}  # --context as tested; RETRY_CONTEXT is the fallback if it never serves",
        f"RETRY_CONTEXT = {json.dumps(retry_context)}",
        f"DEPLOYED_AT = {deployed_at!r}  # a `kagllm down` after this moment stops the run",
    ])


LLAMA_SOURCES = ("auto", "public", "build")


def settings_cell(
    repo: str, file: str, name: str, ctx: int, deployed_at: float, use_public_cache: bool, llama_from: str, public_repo: str
) -> str:
    if llama_from not in LLAMA_SOURCES:
        raise ValueError(f"llama_from must be one of {LLAMA_SOURCES}")
    return "\n".join([
        "# Written by kagllm for this run.",
        f"MODEL_REPO = {json.dumps(repo)}",
        f"MODEL_FILE = {json.dumps(file)}",
        f"MODEL_NAME = {json.dumps(name)}",
        f"CONTEXT = {int(ctx)}",
        f"DEPLOYED_AT = {deployed_at!r}  # a `kagllm down` after this moment stops the run",
        f"USE_PUBLIC_CACHE = {bool(use_public_cache)!r}",
        f"PUBLIC_CACHE_REPO = {json.dumps(public_repo)}",
        f"LLAMA_FROM = {json.dumps(llama_from)}  # auto: your cache, then the public cache, then build",
    ])


def _to_notebook(sources: list[str]) -> str:
    """Wrap cell sources as the notebook JSON Kaggle runs."""
    cells = [
        {
            "cell_type": "code",
            "id": f"kagllm-{i}",
            "metadata": {},
            "execution_count": None,
            "outputs": [],
            "source": src.splitlines(keepends=True),
        }
        for i, src in enumerate(sources)
    ]
    return json.dumps(
        {
            "nbformat": 4,
            "nbformat_minor": 5,
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
            "cells": cells,
        },
        indent=1,
    )


def build(
    repo: str,
    file: str,
    name: str,
    ctx: int,
    deployed_at: float,
    use_public_cache: bool = True,
    llama_from: str = "auto",
    public_repo: str = "abdullah0x0/kllm-llama-server",
) -> str:
    """The notebook JSON for one deploy."""
    settings = settings_cell(repo, file, name, ctx, deployed_at, use_public_cache, llama_from, public_repo)
    return _to_notebook([
        settings, SETUP_CELL, SECRETS_CELL, ARBITER_CELL, STOP_WATCHER_CELL, LLAMA_CELL, MODEL_CELL, SERVER_CELL, TUNNEL_CELL, KEEP_ALIVE_CELL
    ])


def build_strata(family: str, model: str, name: str, context: str, retry_context: str, deployed_at: float, raw: str = "") -> str:
    """The notebook JSON for a Strata run: same cells, its own engine cell instead of llama.cpp + model + server.

    STRATA_CELL ends by defining PORT's LOCAL_URL and a `server` object, so the tunnel, keep-alive and stop cells
    work unchanged. `raw` names the repo's own files, which are downloaded again rather than stored in your cache.
    """
    skip = "|".join(p for p in (raw, "mmproj") if p) or NO_RAW_FILES  # re-downloading those is cheaper than storing them
    cell = STRATA_CELL.replace("__RAW_PATTERN__", json.dumps(skip))
    return _to_notebook([strata_settings_cell(family, model, name, context, retry_context, deployed_at),
                        SETUP_CELL, SECRETS_CELL, ARBITER_CELL, STOP_WATCHER_CELL, cell, TUNNEL_CELL, KEEP_ALIVE_CELL])


def parse_stage(line: str) -> tuple[str, str] | None:
    match = STAGE_MARKER.search(line)
    return (match.group(1), match.group(2).strip()) if match else None


def parse_url(line: str) -> str | None:
    match = URL_LINE.search(line)
    return match.group(1) if match else None


def parse_gpus(line: str) -> list[dict] | None:
    """GPU stats from a `[kagllm] gpu ...` line: one dict per GPU (util %, memory MiB, temperature C)."""
    match = GPU_LINE.search(line)
    if not match:
        return None
    gpus = []
    for part in match.group(1).split("|"):
        values = [v.strip() for v in part.split(",")]
        try:
            index, util, used, total, temp = (float(v) for v in values)
        except ValueError:  # wrong field count, or nvidia-smi printed [N/A]
            return None
        gpus.append({"index": int(index), "util": util, "mem_used": used, "mem_total": total, "temp": temp})
    return gpus
