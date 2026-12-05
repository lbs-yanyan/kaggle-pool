"""Connecting tools to a running server: kagllm owns one entry in each chosen app's config, the rest get snippets."""
import json
import shutil
from pathlib import Path

from . import config

KEY_NAME = "KAGLLM_API_KEY"
# The servers ignore the model name in requests and the apps remember a model by its id, so kagllm's entry
# id never changes: a new deploy only rewrites that entry's URL and label, and the app keeps working.
ENTRY_ID = "kagllm"
MAX_OUTPUT_TOKENS = 32768  # what the apps may ask for; the context window is the server's, not theirs


def _load(path: Path) -> dict:
    """An app's JSON config, or an empty one when it has none yet."""
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _save(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def _backup(path: Path) -> None:
    """Keep the user's file as it was before kagllm's first change; later deploys leave the backup alone."""
    bak = Path(str(path) + ".bak-kagllm")
    if path.is_file() and not bak.exists():
        bak.write_bytes(path.read_bytes())


def qwen_dir() -> Path:
    return Path.home() / ".qwen"


def qwen_installed() -> bool:
    return qwen_dir().is_dir()


def configure_qwen_code(url: str, api_key: str, model: str, ctx: int, engine: str = "llama") -> bool:
    """Point Qwen Code at the server. Returns False if Qwen Code isn't installed."""
    folder = qwen_dir()
    if not qwen_installed():
        return False

    env_path = folder / ".env"
    _backup(env_path)
    lines = env_path.read_text(encoding="utf-8").splitlines() if env_path.exists() else []
    lines = [line for line in lines if not line.startswith(f"{KEY_NAME}=")] + [f"{KEY_NAME}={api_key}"]
    env_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    settings_path = folder / "settings.json"
    _backup(settings_path)
    settings = _load(settings_path)
    providers = settings.setdefault("modelProviders", {}).setdefault("openai", [])
    providers[:] = [p for p in providers if p.get("envKey") != KEY_NAME]  # one kagllm server at a time
    providers.append({
        "id": ENTRY_ID,
        "name": f"kagllm · {model}",
        "description": "kagllm: llama-server on Kaggle T4 x2 (follows your latest deploy)",
        "envKey": KEY_NAME,
        "baseUrl": url,
        "generationConfig": {"timeout": 300000, "streamIdleTimeoutMs": 600000, "maxRetries": 1, "contextWindowSize": ctx},
    })
    settings.setdefault("security", {}).setdefault("auth", {})["selectedType"] = "openai"
    settings.setdefault("model", {})["name"] = ENTRY_ID
    _save(settings_path, settings)
    return True


def pi_dir() -> Path:
    return Path.home() / ".pi" / "agent"


def pi_installed() -> bool:
    return pi_dir().is_dir()


def configure_pi(url: str, api_key: str, model: str, ctx: int, engine: str) -> bool:
    """Give pi coding agent one kagllm provider and make it the default. Returns False if pi isn't installed."""
    if not pi_installed():
        return False

    models_path = pi_dir() / "models.json"
    _backup(models_path)
    models = _load(models_path)
    # pi drives thinking through the engine: Strata reads reasoning_effort, llama.cpp needs the chat template.
    thinking_format = "openai" if engine == "strata" else "qwen-chat-template"
    models.setdefault("providers", {})[ENTRY_ID] = {
        "name": ENTRY_ID,
        "baseUrl": url,
        "api": "openai-completions",
        "apiKey": api_key,
        "headers": {"ngrok-skip-browser-warning": "true"},
        "compat": {"thinkingFormat": thinking_format, "supportsReasoningEffort": True, "maxTokensField": "max_tokens"},
        "models": [
            {
                "id": ENTRY_ID,
                "name": f"kagllm · {model}",
                "reasoning": True,
                "thinkingLevelMap": {"off": "none", "minimal": None, "low": "low", "medium": "medium", "high": "high"},
                "input": ["text"],
                "contextWindow": ctx,
                "maxTokens": MAX_OUTPUT_TOKENS,
                "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
            }
        ],
    }
    _save(models_path, models)

    settings_path = pi_dir() / "settings.json"
    _backup(settings_path)
    settings = _load(settings_path)
    settings["defaultProvider"] = ENTRY_ID
    settings["defaultModel"] = ENTRY_ID
    _save(settings_path, settings)
    return True


def opencode_dir() -> Path:
    return Path.home() / ".config" / "opencode"


def opencode_installed() -> bool:
    return shutil.which("opencode") is not None or opencode_dir().is_dir()


def configure_opencode(url: str, api_key: str, model: str, ctx: int, engine: str = "llama") -> bool:
    """Add kagllm as an OpenCode provider and select its kagllm model. Returns False if OpenCode isn't installed."""
    if not opencode_installed():
        return False

    path = opencode_dir() / "opencode.json"
    _backup(path)
    data = _load(path)
    data.setdefault("$schema", "https://opencode.ai/config.json")
    data.setdefault("provider", {})[ENTRY_ID] = {
        "npm": "@ai-sdk/openai-compatible",
        "name": ENTRY_ID,
        "options": {
            "baseURL": url,
            "apiKey": api_key,
            "headers": {"ngrok-skip-browser-warning": "true"},
        },
        "models": {ENTRY_ID: {"name": f"kagllm · {model}", "limit": {"context": ctx, "output": MAX_OUTPUT_TOKENS}}},
    }
    data["model"] = f"{ENTRY_ID}/{ENTRY_ID}"
    _save(path, data)
    return True


def claude_installed() -> bool:
    return shutil.which("claude") is not None


def claude_settings_path() -> Path:
    """kagllm's own Claude Code settings file: writing ~/.claude/settings.json would send the user's real
    Claude Code to kagllm, so they opt in with --settings instead."""
    return config.home() / "claude-settings.json"


def configure_claude_code(url: str, api_key: str, model: str, _ctx: int, _engine: str) -> bool:
    """Write a settings file for `claude --settings`. Both engines serve the Anthropic API, whose URL has no /v1."""
    if not claude_installed():
        return False
    path = claude_settings_path()
    _backup(path)
    # API_TIMEOUT_MS only covers waiting for headers; API_FORCE_IDLE_TIMEOUT stops the 5 minute pause limit from
    # killing a request while a long prompt is still being read by a slow server.
    _save(path, {"env": {
        "ANTHROPIC_BASE_URL": url.removesuffix("/v1"),
        "ANTHROPIC_AUTH_TOKEN": api_key,
        "ANTHROPIC_MODEL": ENTRY_ID,
        "ANTHROPIC_DEFAULT_HAIKU_MODEL": ENTRY_ID,
        "API_TIMEOUT_MS": "600000",
        "API_FORCE_IDLE_TIMEOUT": "0",
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
    }})
    return True


# id -> what the user sees, how to spot it on this PC, how to point it at the server.
APPS = {
    "claude": ("Claude Code", claude_installed, configure_claude_code),
    "opencode": ("OpenCode", opencode_installed, configure_opencode),
    "qwen": ("Qwen Code", qwen_installed, configure_qwen_code),
    "pi": ("pi coding agent", pi_installed, configure_pi),
}


def label(app_id: str) -> str:
    return APPS[app_id][0]


def configure_apps(apps: list[str], url: str, api_key: str, model: str, ctx: int, engine: str) -> tuple[list[str], dict[str, str]]:
    """Point every chosen app at the server. Returns the app ids set up, and id -> why the rest weren't."""
    set_up, why = [], {}
    for app_id, (_, installed, configure) in APPS.items():
        if app_id not in apps:
            continue
        if not installed():
            why[app_id] = "not installed on this PC"
        elif not configure(url, api_key, model, ctx, engine):
            why[app_id] = "its config file could not be updated"
        else:
            set_up.append(app_id)
    return set_up, why


def snippets(url: str, api_key: str, model: str, claude_app: bool = False) -> dict[str, str]:
    """Copy-paste setups for common clients. `url` ends in /v1. Claude Code is left out when kagllm set it up."""
    root = url.removesuffix("/v1")
    out = {
        "Any OpenAI-compatible app (Cline, Roo Code, Continue, Open WebUI...)": (
            f"Base URL : {url}\nAPI key  : {api_key}\nModel    : {model}"
        ),
    }
    if not claude_app:
        out["Claude Code (PowerShell)"] = (
            f'$env:ANTHROPIC_BASE_URL="{root}"; $env:ANTHROPIC_AUTH_TOKEN="{api_key}"; '
            f'$env:ANTHROPIC_MODEL="{model}"; claude'
        )
    out["Python (openai package)"] = (
        f'from openai import OpenAI\nclient = OpenAI(base_url="{url}", api_key="{api_key}")\n'
        f'client.chat.completions.create(model="{model}", messages=[{{"role": "user", "content": "hi"}}])'
    )
    return out
