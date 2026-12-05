"""Hugging Face: token check, GGUF listing, the stop signal, and publishing the public llama.cpp cache."""
import hashlib
import json
import re
import tarfile
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.errors import EntryNotFoundError, RepositoryNotFoundError
from huggingface_hub.hf_api import RepoFile

# 2x T4 = 30 GB of GPU memory; the context cache and CUDA need a few GB of that.
MAX_MODEL_GB = 26
STOP_FILE = "kagllm-stop.txt"
SPLIT_PART = re.compile(r"-\d{5}-of-\d{5}\.gguf$")
PUBLIC_CACHE_REPO = "abdullah0x0/kllm-llama-server"
CACHE_FILE = re.compile(r"llama-server-cuda([\d.]+)-sm75\.tar\.gz")


@dataclass
class GGUF:
    file: str
    size: int

    @property
    def gb(self) -> float:
        return self.size / 1e9

    @property
    def is_split(self) -> bool:
        return bool(SPLIT_PART.search(self.file))

    @property
    def fits(self) -> bool:
        return not self.is_split and self.gb <= MAX_MODEL_GB


def check_token(token: str) -> str:
    """Return the token's username. Raises ValueError for a read-only token (kagllm writes the llama.cpp cache)."""
    info = HfApi(token=token).whoami()
    if info.get("auth", {}).get("accessToken", {}).get("role") == "read":
        raise ValueError("this token is read-only; kagllm needs write access for the llama.cpp cache")
    return info["name"]


NOT_A_MODEL = ("mmproj", "imatrix", "mtp-")  # vision projectors, quantization data, draft heads


def gguf_files(entries) -> list[GGUF]:
    """Model files from a repo listing, smallest first."""
    files = [
        GGUF(e.path, e.size)
        for e in entries
        if isinstance(e, RepoFile)
        and e.path.endswith(".gguf")
        and not any(tag in e.path.rsplit("/", 1)[-1].lower() for tag in NOT_A_MODEL)
    ]
    return sorted(files, key=lambda g: g.size)


def list_gguf(repo: str, token: str | None = None) -> list[GGUF]:
    try:
        entries = HfApi(token=token).list_repo_tree(repo, recursive=True)
        files = gguf_files(entries)
    except RepositoryNotFoundError:
        raise ValueError(f"Hugging Face repo '{repo}' not found (or it's private).") from None
    if not files:
        raise ValueError(f"'{repo}' has no .gguf files. Look for a repo name ending in -GGUF.")
    return files


def request_stop(token: str, cache_repo: str) -> None:
    """The running notebook checks this file every 30 s and shuts down if it's newer than its start."""
    api = HfApi(token=token)
    api.create_repo(cache_repo, private=True, exist_ok=True)  # a run that hasn't reached setup yet may not have made it
    api.upload_file(
        path_or_fileobj=str(time.time()).encode(),
        path_in_repo=STOP_FILE,
        repo_id=cache_repo,
        commit_message="kagllm: stop server",
    )


def build_info(tarball: Path) -> dict:
    """llama.cpp commit and CUDA version from bin/BUILD_INFO.txt (builds made before kagllm 0.3 don't have it)."""
    with tarfile.open(tarball) as tar:
        try:
            text = tar.extractfile("bin/BUILD_INFO.txt").read().decode()
        except KeyError:
            return {}
    info = dict(line.split(" ", 1) for line in text.splitlines() if " " in line)
    return {"llama_cpp_commit": info.get("llama.cpp"), "cuda": info.get("CUDA")}


def publish_cache(
    token: str, private_repo: str, public_repo: str, readme_for, extra_files: dict[str, bytes], llama_commit: str | None
) -> list[dict]:
    """Copy every llama.cpp build in your private cache to the public repo, with SHA-256 in manifest.json.

    `readme_for(builds)` writes the README from the final manifest; `extra_files` (e.g. a license) are uploaded as-is.
    """
    api = HfApi(token=token)
    builds = [f for f in api.list_repo_files(private_repo) if CACHE_FILE.fullmatch(f)]
    if not builds:
        raise ValueError(f"No llama.cpp builds in {private_repo} yet. Deploy once first.")
    api.create_repo(public_repo, private=False, exist_ok=True)
    try:
        manifest = json.loads(Path(hf_hub_download(public_repo, "manifest.json", token=token)).read_text())
    except EntryNotFoundError:
        manifest = {"builds": {}}

    published = []
    with tempfile.TemporaryDirectory() as folder:
        for name in builds:
            path = Path(hf_hub_download(private_repo, name, token=token, local_dir=folder))
            info = build_info(path)
            entry = {
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "size": path.stat().st_size,
                "cuda": info.get("cuda") or CACHE_FILE.fullmatch(name).group(1),
                "gpu_arch": "sm_75 (Tesla T4)",
                "llama_cpp_commit": info.get("llama_cpp_commit") or llama_commit or "unknown",
                "published": time.strftime("%Y-%m-%d"),
            }
            api.upload_file(path_or_fileobj=str(path), path_in_repo=name, repo_id=public_repo, commit_message=f"kagllm: publish {name}")
            manifest["builds"][name] = entry
            published.append({"file": name, **entry})

    files = {
        "manifest.json": json.dumps(manifest, indent=2).encode(),
        "README.md": readme_for(manifest["builds"]).encode(),
        **extra_files,
    }
    for path_in_repo, content in files.items():
        api.upload_file(path_or_fileobj=content, path_in_repo=path_in_repo, repo_id=public_repo)
    return published
