"""Local state in ~/.kagllm: one profile per Kaggle account, its tokens, recent models, last run.

config.json holds everything that isn't secret; credentials.json holds the tokens.
Set KAGLLM_HOME to use another folder (the tests do).
"""
import hashlib
import json
import os
import secrets
import shutil
from dataclasses import dataclass
from pathlib import Path

CONFIG_FILE = "config.json"
CREDENTIALS_FILE = "credentials.json"
RECENT_MODELS_KEPT = 5


def home() -> Path:
    return Path(os.environ.get("KAGLLM_HOME") or Path.home() / ".kagllm")


def import_kllm_settings() -> None:
    """kagllm was called kllm before 0.6.0. On its first run, copy the accounts saved under the old name."""
    old = Path.home() / ".kllm"
    if os.environ.get("KAGLLM_HOME") or home().exists() or not (old / CREDENTIALS_FILE).exists():
        return
    home().mkdir()
    for name in (CONFIG_FILE, CREDENTIALS_FILE):
        shutil.copy(old / name, home() / name)


def _read(name: str) -> dict:
    path = home() / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _write(name: str, data: dict) -> None:
    home().mkdir(parents=True, exist_ok=True)
    (home() / name).write_text(json.dumps(data, indent=2), encoding="utf-8")


@dataclass
class Profile:
    name: str
    kaggle_user: str
    hf_user: str
    kaggle_token: str
    hf_token: str
    ngrok_token: str
    api_key: str
    ngrok_domain: str | None = None
    use_public_cache: bool = True  # may the run use kagllm's prebuilt llama.cpp instead of building its own?

    @property
    def kernel_ref(self) -> str:
        return f"{self.kaggle_user}/kagllm-server"

    @property
    def dataset_ref(self) -> str:
        return f"{self.kaggle_user}/kagllm-secrets"

    @property
    def cache_repo(self) -> str:
        return f"{self.hf_user}/kaggle-llama-cache"

    def notebook_secrets(self) -> dict:
        """What the Kaggle run needs to read from the private kagllm-secrets dataset."""
        return {
            "api_key": self.api_key,
            "hf_token": self.hf_token,
            "ngrok_token": self.ngrok_token,
            "ngrok_domain": self.ngrok_domain,
        }

    def secrets_hash(self) -> str:
        """Covers where the secrets land, not only their content: pointing the profile at another
        Kaggle account must count as "not uploaded", or kagllm would trust a hash for a dataset the
        new account has never had."""
        payload = {"dataset_ref": self.dataset_ref, **self.notebook_secrets()}
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def profile_names() -> list[str]:
    return sorted(_read(CONFIG_FILE).get("profiles", {}))


def active_name() -> str | None:
    return _read(CONFIG_FILE).get("active")


def load_profile(name: str | None = None) -> Profile | None:
    name = name or active_name()
    config, creds = _read(CONFIG_FILE), _read(CREDENTIALS_FILE)
    if not name or name not in config.get("profiles", {}) or name not in creds:
        return None
    info = config["profiles"][name]
    return Profile(
        name=name,
        kaggle_user=info["kaggle_user"],
        hf_user=info["hf_user"],
        ngrok_domain=info.get("ngrok_domain"),
        use_public_cache=info.get("use_public_cache", True),
        **creds[name],
    )


def save_profile(
    name: str,
    kaggle_user: str,
    hf_user: str,
    kaggle_token: str,
    hf_token: str,
    ngrok_token: str,
    ngrok_domain: str | None,
    use_public_cache: bool = True,
) -> Profile:
    """Create or update a profile and make it the active one. Keeps the profile's API key if it has one."""
    config, creds = _read(CONFIG_FILE), _read(CREDENTIALS_FILE)
    profiles = config.setdefault("profiles", {})
    profiles[name] = {
        **profiles.get(name, {}),
        "kaggle_user": kaggle_user,
        "hf_user": hf_user,
        "ngrok_domain": ngrok_domain,
        "use_public_cache": use_public_cache,
    }
    api_key = creds.get(name, {}).get("api_key") or "kagllm-" + secrets.token_urlsafe(24)
    creds[name] = {"kaggle_token": kaggle_token, "hf_token": hf_token, "ngrok_token": ngrok_token, "api_key": api_key}
    config["active"] = name
    _write(CREDENTIALS_FILE, creds)
    _write(CONFIG_FILE, config)
    return load_profile(name)


def use_profile(name: str) -> None:
    config = _read(CONFIG_FILE)
    if name not in config.get("profiles", {}):
        raise KeyError(name)
    config["active"] = name
    _write(CONFIG_FILE, config)


def remove_profile(name: str) -> None:
    config, creds = _read(CONFIG_FILE), _read(CREDENTIALS_FILE)
    config.get("profiles", {}).pop(name, None)
    creds.pop(name, None)
    if config.get("active") == name:
        config["active"] = next(iter(sorted(config.get("profiles", {}))), None)
    _write(CREDENTIALS_FILE, creds)
    _write(CONFIG_FILE, config)


def profile_state(name: str) -> dict:
    """Non-secret per-profile state: uploaded secrets hash and the last run."""
    return _read(CONFIG_FILE).get("profiles", {}).get(name, {})


def update_profile_state(name: str, **values) -> None:
    config = _read(CONFIG_FILE)
    config.setdefault("profiles", {}).setdefault(name, {}).update(values)
    _write(CONFIG_FILE, config)


def connected_apps() -> list[str]:
    """Which apps kagllm sets up by itself after a deploy. No key means the old behaviour: Qwen Code only."""
    return _read(CONFIG_FILE).get("apps", ["qwen"])


def set_connected_apps(apps: list[str]) -> None:
    config = _read(CONFIG_FILE)
    config["apps"] = apps
    _write(CONFIG_FILE, config)


def recent_models() -> list[dict]:
    return _read(CONFIG_FILE).get("recent_models", [])


def remember_model(repo: str, file: str, ctx: int, engine: str = "llama") -> None:
    """Remember a deploy for the model menu. The engine is stored only for Strata picks: no key means llama.cpp.

    Without it a Strata pick would come back asking llama.cpp for a file that never fits.
    """
    config = _read(CONFIG_FILE)
    entry = {"repo": repo, "file": file, "ctx": ctx}
    if engine != "llama":
        entry["engine"] = engine
    others = [m for m in config.get("recent_models", []) if (m["repo"], m["file"]) != (repo, file)]
    config["recent_models"] = [entry, *others][:RECENT_MODELS_KEPT]
    _write(CONFIG_FILE, config)
