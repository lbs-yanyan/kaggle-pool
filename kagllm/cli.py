"""kagllm: run any GGUF model on Kaggle's free T4 GPUs and get an OpenAI-compatible URL."""
import sys
import time
from typing import Annotated

import questionary
import requests
import typer
from huggingface_hub.errors import HfHubHTTPError
from rich.live import Live
from rich.text import Text

from . import agents, config, hf_ops, kaggle_ops, notebook, strata, ui
from .monitor import KeyReader, Monitor
from .ui import console

app = typer.Typer(
    add_completion=False,
    rich_markup_mode="rich",
    help="Run any GGUF model on Kaggle's free T4 GPUs and get an OpenAI-compatible URL.",
)
account_app = typer.Typer(help="Manage Kaggle accounts (one profile each).", rich_markup_mode="rich")
app.add_typer(account_app, name="account")

DEFAULT_MODEL = {"repo": "unsloth/Qwen3.8-27B-GGUF", "file": "Qwen3.8-27B-UD-Q4_K_XL.gguf"}
AUTO_CONTEXT = 0  # llama.cpp picks the largest context that fits the model and the GPUs
FRIENDLY_ERRORS = (ValueError, RuntimeError, TimeoutError, KeyError, requests.RequestException, HfHubHTTPError)


def _ask(question):
    """Run a questionary prompt; Ctrl+C or Esc cancels the command."""
    answer = question.ask()
    if answer is None:
        raise typer.Exit(1)
    return answer


def _profile() -> config.Profile:
    profile = config.load_profile()
    if not profile:
        ui.error("No Kaggle account set up yet. Run [bold]kagllm setup[/].")
        raise typer.Exit(1)
    return profile


def _connect(profile: config.Profile):
    with console.status(f"Connecting to Kaggle as {profile.kaggle_user}..."):
        return kaggle_ops.connect(profile.kaggle_token)


def model_name_for(file: str) -> str:
    return file.removesuffix(".gguf").lower()


# ---------------------------------------------------------------- setup & accounts


def _bare_domain(text: str) -> str:
    """The hostname alone, so a pasted https://name.ngrok-free.app/ works too."""
    return text.strip().removeprefix("https://").removeprefix("http://").rstrip("/")


def _ngrok_domain_problem(text: str) -> bool | str:
    """questionary's validate: True, or what to tell the user. ngrok needs the full domain, not just a name."""
    domain = _bare_domain(text)
    return not domain or "." in domain or "Enter the full domain from dashboard.ngrok.com → Domains, e.g. name.ngrok-free.app"


def _ask_token(label: str, current: str | None, check):
    """Ask for a token until `check(token)` passes; Enter keeps the current one. Returns (token, check result)."""
    while True:
        hint = " (Enter keeps the current one)" if current else ""
        token = _ask(questionary.password(f"{label}{hint}:")).strip() or current
        if not token:
            continue
        try:
            with console.status("Checking..."):
                result = check(token)
            return token, result
        except Exception as e:  # any failure here means "this token didn't work"; let the user retry
            ui.error(f"That didn't work: {e}")


@app.command()
def setup(
    profile: Annotated[str | None, typer.Option("--profile", "-p", help="Profile name, e.g. personal or work.")] = None,
    own_llama: Annotated[bool, typer.Option("--own-llama", help="Build your own llama.cpp (about 45 minutes, once) instead of using kagllm's prebuilt one.")] = False,
):
    """Add or update a Kaggle account with its Hugging Face and ngrok tokens."""
    ui.logo()
    name = profile or _ask(questionary.text("Profile name:", default=config.active_name() or "default"))
    existing = config.load_profile(name)

    console.print(f"\n[bold]1/3 Kaggle[/]  kaggle.com → Settings → API → [{ui.ACCENT}]Generate New Token[/]")
    kaggle_token, kaggle_user = _ask_token(
        "Kaggle API token", existing and existing.kaggle_token, lambda t: kaggle_ops.username(kaggle_ops.connect(t))
    )
    ui.ok(f"Kaggle account: [bold]{kaggle_user}[/]")

    console.print(f"\n[bold]2/3 Hugging Face[/]  huggingface.co/settings/tokens → token with [{ui.ACCENT}]write[/] access")
    hf_token, hf_user = _ask_token("Hugging Face token", existing and existing.hf_token, hf_ops.check_token)
    ui.ok(f"Hugging Face account: [bold]{hf_user}[/]")

    console.print(f"\n[bold]3/3 ngrok[/]  dashboard.ngrok.com → [{ui.ACCENT}]Your Authtoken[/]")
    ngrok_token, _ = _ask_token("ngrok authtoken", existing and existing.ngrok_token, lambda t: None)
    ngrok_domain = _bare_domain(_ask(questionary.text(
        "ngrok static domain, so your URL never changes (optional, Enter to skip):",
        default=(existing and existing.ngrok_domain) or "",
        validate=_ngrok_domain_problem,
    ))) or None
    ui.warn("ngrok tokens can't be checked from here; a wrong one shows up when the tunnel opens.")

    # The prebuilt llama.cpp from kagllm's public cache is the default; --own-llama opts out.
    saved = config.save_profile(
        name, kaggle_user, hf_user, kaggle_token, hf_token, ngrok_token, ngrok_domain, use_public_cache=not own_llama
    )
    console.print()
    if own_llama:
        ui.warn("Your first deploy will build its own llama.cpp (about 45 minutes, once).")
    else:
        console.print(
            f"[dim]llama.cpp comes prebuilt from {hf_ops.PUBLIC_CACHE_REPO} (checksum-verified); "
            "run `kagllm setup --own-llama` to build your own instead.[/]"
        )
    ui.ok(f"Saved profile [bold]{saved.name}[/] and made it active. Next: [bold]kagllm up[/]")


@account_app.command("list")
def account_list():
    """Show your profiles."""
    active = config.active_name()
    names = config.profile_names()
    if not names:
        ui.warn("No profiles yet. Run [bold]kagllm setup[/].")
        return
    for name in names:
        p = config.load_profile(name)
        marker = "[green]●[/]" if name == active else " "
        console.print(f" {marker} [bold]{name}[/]  kaggle: {p.kaggle_user}  ·  hf: {p.hf_user}")


@account_app.command("use")
def account_use(name: Annotated[str, typer.Argument(help="Profile to switch to.")]):
    """Switch the active Kaggle account."""
    try:
        config.use_profile(name)
    except KeyError:
        ui.error(f"No profile named '{name}'. See [bold]kagllm account list[/].")
        raise typer.Exit(1)
    ui.ok(f"Now using [bold]{name}[/] ({config.load_profile(name).kaggle_user}).")


@account_app.command("add")
def account_add(name: Annotated[str, typer.Argument(help="Name for the new profile.")]):
    """Add another Kaggle account."""
    setup(profile=name)


@account_app.command("remove")
def account_remove(name: Annotated[str, typer.Argument(help="Profile to delete from this PC.")]):
    """Forget a profile's tokens on this PC (nothing on Kaggle is deleted)."""
    if name not in config.profile_names():
        ui.error(f"No profile named '{name}'.")
        raise typer.Exit(1)
    if _ask(questionary.confirm(f"Delete profile '{name}' and its tokens from this PC?", default=False)):
        config.remove_profile(name)
        ui.ok(f"Removed {name}.")


# ---------------------------------------------------------------- deploy


def _pick_file(repo: str, token: str) -> hf_ops.GGUF:
    with console.status(f"Listing {repo}..."):
        files = hf_ops.list_gguf(repo, token)
    entry = strata.find_repo(repo)  # a catalog model: Strata fetches these files itself
    choices = []
    for f in files:
        label = f"{f.file}  ({f.gb:.1f} GB)"
        if entry and not f.fits:
            choices.append(questionary.Choice(f"{label}  → runs with Strata", value=f))
            continue
        reason = "split into parts" if f.is_split else None if f.fits else "too big for 2× T4, and kagllm's Strata list doesn't have it"
        choices.append(questionary.Choice(label, value=f, disabled=reason))
    if all(c.disabled for c in choices):
        raise ValueError(f"No file in {repo} fits on 2× T4 (max {hf_ops.MAX_MODEL_GB} GB). Try a smaller model.")
    return _ask(questionary.select("Which file? (Q4_K_M is a good default)", choices=choices))


def _engine(repo: str) -> str:
    """Which engine runs a choice: Strata only for a catalog model too big for llama.cpp on 2× T4."""
    entry = strata.find_repo(repo)
    return strata.STRATA if entry and entry.gb > hf_ops.MAX_MODEL_GB else strata.LLAMA


def _pick_model(token: str) -> tuple[str, str]:
    recent = config.recent_models() or [DEFAULT_MODEL]
    choices = []
    for m in recent:
        label = f"{m['file']}  ·  {m['repo']}"
        if m.get("engine") == strata.STRATA:
            label += "  ·  → runs with Strata"
        choices.append(questionary.Choice(label, value=m))
    choices.append(questionary.Choice("Big model with Strata (too big for 2× T4 with llama.cpp)...", value="strata"))
    choices.append(questionary.Choice("Another model from Hugging Face...", value="other"))
    picked = _ask(questionary.select("Which model?", choices=choices))
    if picked == "strata":
        entry = _ask(questionary.select(
            "Which big model? (Strata downloads its own files; about 30 minutes the first time)",
            choices=[questionary.Choice(f"{e.label}  ·  {e.gb:.1f} GB  ·  → runs with Strata", value=e) for e in strata.STRATA_MODELS],
        ))
        return entry.repos[0], entry.model
    if picked != "other":
        return picked["repo"], picked["file"]
    repo = _ask(questionary.text("Hugging Face repo with GGUF files (e.g. unsloth/Qwen3.8-27B-GGUF):")).strip()
    return repo, _pick_file(repo, token).file


def _find_file(repo: str, file: str, token: str) -> hf_ops.GGUF:
    match = next((f for f in hf_ops.list_gguf(repo, token) if f.file == file), None)
    if not match:
        raise ValueError(f"'{file}' is not in {repo}. Copy the exact name from the repo's Files tab.")
    if match.is_split:
        raise ValueError(f"{file} is one part of a split model, which kagllm can't load yet.")
    return match


def _request_stop(profile: config.Profile) -> None:
    hf_ops.request_stop(profile.hf_token, profile.cache_repo)
    config.update_profile_state(profile.name, stop_requested_at=time.time())


def _wait_until_stopped(api, kernel_ref: str, label: str, minutes: int = 10) -> bool:
    """Wait for Kaggle to close the run, showing its status: the run itself ends within ~20 s of the
    stop signal, but Kaggle then takes a few minutes to save and close it."""
    start = time.monotonic()
    with console.status(label) as spinner:
        while time.monotonic() - start < minutes * 60:
            state = kaggle_ops.status(api, kernel_ref)
            if state not in kaggle_ops.ACTIVE:
                return True
            spinner.update(f"{label} · Kaggle: {state.lower()} · {ui.duration(time.monotonic() - start)}")
            time.sleep(10)
    return False


MAX_SUBMITS = 3  # the first submit plus two automatic resubmits


def _wait_for_gpu(api, profile: config.Profile, steps, submit, requeue_after: float):
    """Submit the run and wait until Kaggle gives it a GPU. If it waits in Kaggle's queue longer than
    `requeue_after` minutes, cancel it and submit again (up to MAX_SUBMITS; 0 = never resubmit).
    Returns (version, run, final status)."""
    attempt = 1
    version, run = submit()
    steps.done("run", f"kagllm-server version {version}")
    steps.start("queue")
    queued_at = time.monotonic()
    while (state := kaggle_ops.status(api, f"{profile.kernel_ref}/{version}")) in ("QUEUED", "NEW_SCRIPT", "NONE"):
        waited = time.monotonic() - queued_at
        if requeue_after and waited >= requeue_after * 60 and attempt < MAX_SUBMITS:
            attempt += 1
            steps.detail["queue"] = ui.queue_hint(0, attempt, MAX_SUBMITS)
            kaggle_ops.delete_notebook(api, profile.kernel_ref)  # the only way to cancel a queued run
            time.sleep(5)
            version, run = submit()
            steps.detail["run"] = f"kagllm-server, submitted {attempt} times"
            queued_at = time.monotonic()
            continue
        steps.detail["queue"] = ui.queue_hint(waited, attempt, MAX_SUBMITS)
        time.sleep(10)
    return version, run, state


def _tokens_uploaded(api, profile: config.Profile) -> bool:
    """Are the tokens both current locally and actually on Kaggle? The stored hash alone is not
    enough: the dataset can be deleted by hand, and a stale hash would then claim "up to date"
    forever while every run dies inside the notebook."""
    return (
        config.profile_state(profile.name).get("secrets_hash") == profile.secrets_hash()
        and kaggle_ops.dataset_exists(api, profile.dataset_ref)
    )


def _deploy(
    api, profile: config.Profile, repo: str, file: str, name: str, ctx: int, hours: float, llama_from: str,
    engine: str = strata.LLAMA, requeue_after: float = 5,
) -> None:
    steps = ui.Checklist()
    if engine == strata.STRATA:
        steps.skip(strata.LLAMA)
    else:
        steps.skip(strata.STRATA)
    with Live(steps, console=console, refresh_per_second=8, transient=False):
        steps.done("account", profile.kaggle_user)

        steps.start("model", file)
        if engine == strata.STRATA:
            entry = strata.find_repo(repo)
            steps.done("model", f"{file} · Strata downloads it ({entry.gb:.1f} GB)")
        else:
            gguf = _find_file(repo, file, profile.hf_token)
            steps.done("model", f"{gguf.file} · {gguf.gb:.1f} GB")

        steps.start("tokens")
        if not _tokens_uploaded(api, profile):
            kaggle_ops.upload_secrets(api, profile.dataset_ref, profile.notebook_secrets())
            config.update_profile_state(profile.name, secrets_hash=profile.secrets_hash())
            steps.done("tokens", "uploaded to your private kagllm-secrets dataset")
        else:
            steps.done("tokens", "up to date")

        def submit():
            deployed_at = time.time()
            if engine == strata.STRATA:
                entry = strata.find_repo(repo)
                nb = notebook.build_strata(entry.family, entry.model, name, entry.context, entry.retry_context, deployed_at, entry.raw)
            else:
                nb = notebook.build(repo, file, name, ctx, deployed_at, profile.use_public_cache, llama_from, hf_ops.PUBLIC_CACHE_REPO)
            version = kaggle_ops.start_run(api, profile.kaggle_user, nb, profile.dataset_ref, hours)
            # Record the run now, so the dashboard knows it even if this screen is closed before the URL appears.
            run = {"url": None, "model": name, "ctx": ctx, "version": version, "started": deployed_at, "hours": hours, "engine": engine}
            config.update_profile_state(profile.name, last_run=run)
            return version, run

        steps.start("run")
        version, run, state = _wait_for_gpu(api, profile, steps, submit, requeue_after)
        run_ref = f"{profile.kernel_ref}/{version}"
        if state != "RUNNING":
            steps.fail("queue", f"the run ended with status {state}")
            raise RuntimeError(f"Kaggle stopped the run ({state}). See: kagllm logs")
        steps.done("queue", "")
        url = _follow_start(api, run_ref, steps)

    _connect_to_server(api, profile, run_ref, run, url, hours)
    config.remember_model(repo, file, ctx, engine)


def _follow_start(api, run_ref: str, steps: ui.Checklist) -> str | None:
    """Tick the steps off as the run's log reaches them. Returns the URL, or None if the run ended first."""
    for line in kaggle_ops.log_lines(api, run_ref):
        stage = notebook.parse_stage(line)
        if stage and stage[0] in steps.keys:
            steps.advance_to(*stage)
        url = notebook.parse_url(line)
        if url:
            steps.advance_to("tunnel")
            steps.done("tunnel", url)
            return url
    steps.fail(steps.current() or "setup", "the run stopped; log below")
    return None


def _connect_to_server(api, profile: config.Profile, run_ref: str, run: dict, url: str | None, hours_left: float | None) -> None:
    """Save the server's URL, show how to connect and set up the apps; or show why the run ended first."""
    if not url:
        console.print("[dim]" + "\n".join(kaggle_ops.full_log(api, run_ref).splitlines()[-40:]) + "[/]")
        raise RuntimeError("The run ended before the server came up (see the log above).")
    info = _server_info(url, profile.api_key)
    if not info:
        raise RuntimeError("The URL was printed but the server doesn't answer. Check: kagllm logs")
    model_id, served_ctx = info
    config.update_profile_state(profile.name, last_run={**run, "url": url, "model": model_id, "ctx": served_ctx})
    _show_connection(profile, url, model_id, served_ctx, hours_left, run.get("engine", strata.LLAMA))


def _reconnect(api, profile: config.Profile) -> None:
    """Follow the run already on Kaggle: its log replays from the start, so the steps catch up to where it is now."""
    run = config.profile_state(profile.name).get("last_run") or {}
    steps = ui.Checklist()
    for key in ("model", "tokens", strata.LLAMA if run.get("engine") == strata.STRATA else strata.STRATA):
        steps.skip(key)
    with Live(steps, console=console, refresh_per_second=8, transient=False):
        steps.done("account", profile.kaggle_user)
        steps.done("run", f"reconnected to {run.get('model') or 'the running server'}")
        steps.start("queue")
        url = _follow_start(api, profile.kernel_ref, steps)
    hours_left = None
    if run.get("hours") and run.get("started"):
        hours_left = max(run["hours"] - (time.time() - run["started"]) / 3600, 0)
    _connect_to_server(api, profile, profile.kernel_ref, run, url, hours_left)


def _server_info(url: str, api_key: str, tries: int = 12) -> tuple[str, int] | None:
    for _ in range(tries):
        try:
            r = requests.get(f"{url}/models", headers={"Authorization": f"Bearer {api_key}"}, timeout=15)
            if r.status_code == 200:
                model = r.json()["data"][0]
                return model["id"], model.get("meta", {}).get("n_ctx")
        except requests.RequestException:
            pass
        time.sleep(5)
    return None


def _report_apps(set_up: list[str], why: dict[str, str]) -> None:
    """Say which apps kagllm pointed at the server, and why the others weren't."""
    if set_up:
        ui.ok(f"Set up for this server: {', '.join(agents.label(a) for a in set_up)}. Start them in any project folder.")
    if "claude" in set_up:
        ui.ok(f'Start Claude Code with [bold]claude --settings "{agents.claude_settings_path()}"[/]')
    for app_id, reason in why.items():
        ui.warn(f"{agents.label(app_id)}: {reason}")


def _show_connection(profile: config.Profile, url: str, model: str, ctx: int, hours_left: float | None, engine: str = strata.LLAMA) -> None:
    console.print()
    console.print(ui.connection_panel(profile.kaggle_user, url, profile.api_key, model, ctx, hours_left))
    set_up, why = agents.configure_apps(config.connected_apps(), url, profile.api_key, model, ctx, engine)
    console.print(ui.snippets_panel(agents.snippets(url, profile.api_key, model, claude_app="claude" in set_up)))
    _report_apps(set_up, why)


@app.command()
def up(
    repo: Annotated[str | None, typer.Option(help="Hugging Face repo with GGUF files.")] = None,
    file: Annotated[str | None, typer.Option(help="GGUF file in that repo (asked if missing).")] = None,
    name: Annotated[str | None, typer.Option(help="Model name for clients (default: from the file name).")] = None,
    ctx: Annotated[int, typer.Option(help="Context size in tokens. 0 = auto: the largest that fits the model and the GPUs.")] = AUTO_CONTEXT,
    hours: Annotated[float, typer.Option(help="Stop the run automatically after this many hours (Kaggle max 12).")] = 8.0,
    detach: Annotated[bool, typer.Option(help="Exit once the server is ready instead of opening the dashboard.")] = False,
    requeue_after: Annotated[float, typer.Option(help="Minutes to wait in Kaggle's GPU queue before cancelling and resubmitting (0 = never).")] = 5.0,
    llama_from: Annotated[str, typer.Option(hidden=True, help="Where llama.cpp comes from: auto, public or build.")] = "auto",
):
    """Deploy a model, get its URL, then watch it on the live dashboard."""
    if llama_from not in notebook.LLAMA_SOURCES:
        raise ValueError(f"--llama-from must be one of: {', '.join(notebook.LLAMA_SOURCES)}")
    profile = _profile()
    api = _connect(profile)

    if kaggle_ops.status(api, profile.kernel_ref) in kaggle_ops.ACTIVE:
        last = config.profile_state(profile.name).get("last_run") or {}
        action = _ask(questionary.select(
            f"A server is already running ({last.get('model', 'unknown model')}). What now?",
            choices=["Reconnect to it", "Stop it and deploy another model", "Cancel"],
        ))
        if action == "Reconnect to it":
            reconnect(detach=detach)
            return
        if action == "Cancel":
            return
        if kaggle_ops.status(api, profile.kernel_ref) in QUEUED:
            if not _cancel_queued(api, profile, yes=False):
                return
        else:
            _request_stop(profile)
            if not _wait_until_stopped(api, profile.kernel_ref, "Stopping the running server"):
                raise TimeoutError("Kaggle is still closing the old run. Try again in a few minutes.")
            ui.ok("Stopped.")

    if repo and not file:
        file = _pick_file(repo, profile.hf_token).file
    elif not repo:
        repo, file = _pick_model(profile.hf_token)
    engine = _engine(repo)

    try:
        default_name = strata.name_for(strata.find_repo(repo)) if engine == strata.STRATA else model_name_for(file)
        _deploy(api, profile, repo, file, name or default_name, ctx, min(hours, 12), llama_from, engine, requeue_after)
    except KeyboardInterrupt:
        ui.warn(STOPPED_WATCHING)
        raise typer.Exit(130)
    if not detach:
        watch()


STOPPED_WATCHING = "Stopped watching. The run keeps going on Kaggle: [bold]kagllm reconnect[/] to follow it again, or [bold]kagllm down[/]."


@app.command()
def reconnect(detach: Annotated[bool, typer.Option(help="Exit once the server is ready instead of opening the dashboard.")] = False):
    """Reconnect to the server already running on Kaggle: follow its start, then show its URL and set up your apps."""
    profile = _profile()
    api = _connect(profile)
    saved = config.profile_state(profile.name)
    state = ui.display_status(kaggle_ops.status(api, profile.kernel_ref), saved.get("last_run") or {}, False, saved.get("stop_requested_at"))
    if state not in kaggle_ops.ACTIVE:
        console.print("The server is stopping." if state == "STOPPING" else "No server running. Start one with [bold]kagllm up[/].")
        return
    try:
        _reconnect(api, profile)
    except KeyboardInterrupt:
        ui.warn(STOPPED_WATCHING)
        raise typer.Exit(130)
    if not detach:
        watch()


@app.command()
def status():
    """Show whether the server runs, and how to connect to it."""
    profile = _profile()
    api = _connect(profile)
    saved = config.profile_state(profile.name)
    last = saved.get("last_run")
    state = ui.display_status(kaggle_ops.status(api, profile.kernel_ref), last or {}, False, saved.get("stop_requested_at"))
    label = ui.STATUS_STYLE.get(state, ("", "", state.lower()))[2]
    console.print(f"Account [bold]{profile.kaggle_user}[/] ([dim]{profile.name}[/]) · server: [bold]{label}[/]")
    quota = kaggle_ops.gpu_quota(api)
    if quota:
        console.print(Text("GPU hours: ") + ui.quota_text(quota))
    if state != "RUNNING" or not last:
        if state not in kaggle_ops.ACTIVE and state != "STOPPING":
            console.print("No server running. Start one with [bold]kagllm up[/].")
        return
    if not last.get("url"):
        console.print("The server is still starting. Follow it with [bold]kagllm reconnect[/].")
        return
    hours_left = last["hours"] - (time.time() - last["started"]) / 3600
    if not _server_info(last["url"], profile.api_key, tries=1):
        ui.warn("The run is on, but the server isn't answering yet (still starting?). See [bold]kagllm logs[/].")
    _show_connection(profile, last["url"], last["model"], last["ctx"], max(hours_left, 0), last.get("engine", strata.LLAMA))


QUEUED = ("QUEUED", "NEW_SCRIPT")


def _cancel_queued(api, profile: config.Profile, yes: bool) -> bool:
    """Cancel a run that is still waiting for a GPU. Returns False if the user declined."""
    if not yes and not _ask(questionary.confirm(
        "The run is still waiting for a GPU. Cancelling it deletes kagllm's notebook on Kaggle "
        "(recreated on the next deploy; past run logs are lost). Cancel it?", default=True,
    )):
        return False
    _request_stop(profile)  # in case it got a GPU in the meantime
    kaggle_ops.delete_notebook(api, profile.kernel_ref)
    config.update_profile_state(profile.name, last_run=None)
    ui.ok("Queued run cancelled.")
    return True


@app.command()
def down(yes: Annotated[bool, typer.Option("--yes", "-y", help="Don't ask before cancelling a queued run.")] = False):
    """Stop the server so it stops using your GPU hours. Also cancels a run still waiting for a GPU."""
    profile = _profile()
    api = _connect(profile)
    state = kaggle_ops.status(api, profile.kernel_ref)
    if state not in kaggle_ops.ACTIVE:
        console.print("No server running.")
        return
    if state in QUEUED:
        _cancel_queued(api, profile, yes)
        return
    _request_stop(profile)
    ui.ok("Stop signal sent. The server shuts down within about 20 s, at any stage.")
    if _wait_until_stopped(api, profile.kernel_ref, "Waiting for Kaggle to close the run"):
        ui.ok("Server stopped.")
    else:
        ui.warn("Kaggle is still closing the run; it ends on its own. The dashboard shows it as stopping.")


@app.command()
def settings():
    """Choose which apps kagllm sets up automatically: Claude Code, OpenCode, Qwen Code, pi coding agent."""
    _settings_menu()


@app.command()
def logs(follow: Annotated[bool, typer.Option("--follow", "-f", help="Keep printing new lines.")] = False):
    """Print the Kaggle log of the latest run (GPU stat lines left out)."""
    profile = _profile()
    api = _connect(profile)
    show = lambda line: "[kagllm] gpu " not in line and console.print(line.rstrip("\n"), markup=False)  # noqa: E731
    if follow:
        for line in kaggle_ops.log_lines(api, profile.kernel_ref):
            show(line)
    elif kaggle_ops.status(api, profile.kernel_ref) in kaggle_ops.ACTIVE:
        with console.status("Reading the live log..."):
            lines = kaggle_ops.recent_log(api, profile.kernel_ref, keep=400)
        for line in [line for line in lines if "[kagllm] gpu " not in line][-40:]:
            show(line)
    else:
        console.print(kaggle_ops.full_log(api, profile.kernel_ref), markup=False)


# ---------------------------------------------------------------- maintainer


LLAMA_LICENSE_URL = "https://raw.githubusercontent.com/ggml-org/llama.cpp/master/LICENSE"


def public_cache_readme(builds: dict) -> str:
    rows = "\n".join(
        f"| `{name}` | {b['cuda']} | `{b['llama_cpp_commit']}` | `{b['sha256']}` |" for name, b in sorted(builds.items())
    )
    flags = " \\\n  ".join(notebook.CMAKE_FLAGS)
    return f"""---
license: mit
tags: [llama.cpp, kaggle, kagllm]
---

# kagllm llama-server for Kaggle T4

Prebuilt [llama.cpp](https://github.com/ggml-org/llama.cpp) `llama-server` for Kaggle's **GPU T4 x2**
notebooks (CUDA arch `sm_75`), used by kagllm so a first deploy takes seconds instead
of a ~45 minute build.

| File | CUDA | llama.cpp commit | SHA-256 |
|---|---|---|---|
{rows}

kagllm downloads the file matching the session's CUDA version, checks its SHA-256 against `manifest.json`,
and refuses it on a mismatch. Users can opt out with `kagllm setup --own-llama`, and their first deploy then builds its own.

## How it was built

On a Kaggle GPU T4 x2 notebook (pinned original environment), from a shallow clone of llama.cpp:

```bash
cmake -S llama.cpp -B llama.cpp/build \\
  {flags}
cmake --build llama.cpp/build --config Release --target llama-server -j 4
tar -czf <file> -C llama.cpp/build bin
```

The archive must be unpacked to `/tmp/qwen-kaggle/llama.cpp/build` (the binary's library path points there).

## License

llama.cpp is MIT-licensed; its license is included as `LICENSE-llama.cpp`.
"""


@app.command("publish-cache", hidden=True)
def publish_cache(
    llama_commit: Annotated[str | None, typer.Option(help="llama.cpp commit, for builds that don't record it.")] = None,
):
    """(Maintainers) Copy your private llama.cpp builds to kagllm's public cache."""
    profile = _profile()
    if profile.hf_user != hf_ops.PUBLIC_CACHE_REPO.split("/")[0]:
        raise ValueError(f"Only the owner of {hf_ops.PUBLIC_CACHE_REPO} can publish to it.")
    with console.status("Publishing to the public cache..."):
        license_text = requests.get(LLAMA_LICENSE_URL, timeout=30)
        license_text.raise_for_status()
        published = hf_ops.publish_cache(
            profile.hf_token, profile.cache_repo, hf_ops.PUBLIC_CACHE_REPO,
            readme_for=public_cache_readme, extra_files={"LICENSE-llama.cpp": license_text.content}, llama_commit=llama_commit,
        )
    for p in published:
        ui.ok(f"{p['file']}  ·  CUDA {p['cuda']}  ·  llama.cpp {p['llama_cpp_commit']}  ·  sha256 {p['sha256'][:16]}...")
    console.print(f"Public cache: https://huggingface.co/{hf_ops.PUBLIC_CACHE_REPO}")


# ---------------------------------------------------------------- dashboard


def _server_state(name: str) -> str:
    try:
        profile = config.load_profile(name)
        return kaggle_ops.status(kaggle_ops.connect(profile.kaggle_token), profile.kernel_ref)
    except FRIENDLY_ERRORS:
        return "UNKNOWN"


def _accounts_menu() -> None:
    names = config.profile_names()
    with console.status("Checking your accounts..."):
        states = {name: _server_state(name) for name in names}
    choices = []
    for name in names:
        p = config.load_profile(name)
        server = "server running" if states[name] == "RUNNING" else states[name].lower().replace("_", " ")
        current = "  [current]" if name == config.active_name() else ""
        choices.append(questionary.Choice(f"{name}  ·  {p.kaggle_user}  ·  {server}{current}", value=("use", name)))
    choices += [
        questionary.Separator(),
        questionary.Choice("Add another Kaggle account", value=("add", None)),
        questionary.Choice("Change tokens of the current account", value=("edit", None)),
        questionary.Choice("Remove an account from this PC", value=("remove", None)),
        questionary.Choice("Back", value=("back", None)),
    ]
    action, name = _ask(questionary.select("Accounts (pick one to switch to it):", choices=choices))
    if action == "use":
        account_use(name)
    elif action == "add":
        setup(profile=_ask(questionary.text("Name for the new profile (e.g. work):")).strip())
    elif action == "edit":
        setup(profile=config.active_name())
    elif action == "remove":
        account_remove(_ask(questionary.select("Remove which account?", choices=names)))


def _adopt_url(profile: config.Profile, run: dict, url: str) -> None:
    """The run's log shows a URL kagllm hadn't saved (e.g. the deploy screen was closed early): save it and
    point the apps kagllm manages at it."""
    run["url"] = url
    info = _server_info(url, profile.api_key, tries=1)  # the real model name and (auto-sized) context
    if info:
        run["model"], run["ctx"] = info
    config.update_profile_state(profile.name, last_run=run)
    if run.get("ctx"):
        agents.configure_apps(config.connected_apps(), url, profile.api_key, run["model"], run["ctx"], run.get("engine", strata.LLAMA))


def _settings_menu() -> None:
    """Settings kagllm can change: which apps it points at its server by itself."""
    chosen = set(config.connected_apps())
    picked = None
    while True:  # Enter switches the app under the cursor; a checkbox's Enter saved without it
        choices = []
        for app_id, (name, installed, _) in agents.APPS.items():
            found = installed()
            note = "found on this PC" if found else "not installed"
            mark = "●" if app_id in chosen else "○"
            choices.append(questionary.Choice(f"{mark} {name}  ·  {note}", value=app_id, disabled=None if found else note))
        choices += [questionary.Separator(), questionary.Choice("Done", value="done")]
        picked = _ask(questionary.select(
            "Apps kagllm sets up automatically after every deploy (Enter switches one on or off, then pick Done):",
            choices=choices, default=picked,
        ))
        if picked == "done":
            break
        chosen ^= {picked}
    apps = [app_id for app_id in agents.APPS if app_id in chosen]
    config.set_connected_apps(apps)
    if apps:
        ui.ok(f"kagllm will set up: {', '.join(agents.label(a) for a in apps)}")
    else:
        ui.warn("kagllm will not touch any app's config; the copy-paste snippets stay available.")

    profile = config.load_profile()
    last = config.profile_state(profile.name).get("last_run") or {} if profile else {}
    if not last.get("url") or not last.get("ctx"):
        return
    console.print(f"[dim]A server is running: {last.get('model', 'unknown model')} at {last['url']}[/]")
    if _ask(questionary.confirm("Set them up for the running server now?", default=False)):
        _report_apps(*agents.configure_apps(apps, last["url"], profile.api_key, last["model"], last["ctx"], last.get("engine", "llama")))


DASHBOARD_ACTIONS = {"u": "deploy", "d": "stop", "a": "accounts", "c": "connect", "l": "logs", "s": "settings", "q": "quit", "\x03": "quit"}


@app.command()
def watch():
    """Live dashboard: server status, GPU usage, URL health. Keys: u d a c l s q."""
    message = ""
    while True:
        profile = _profile()
        stop_requested_at = config.profile_state(profile.name).get("stop_requested_at")
        mon = Monitor(profile, api=_connect(profile)).start()  # connect here, not in the monitor's threads
        action = None
        try:
            with KeyReader() as keys, Live(console=console, refresh_per_second=4, transient=True) as live:
                while action is None:
                    snap = mon.get()
                    serving = snap.status == "RUNNING" and not snap.stopped
                    if serving and snap.url and mon.run and snap.url != mon.run.get("url"):
                        _adopt_url(profile, mon.run, snap.url)
                    live.update(ui.dashboard(profile.name, profile.kaggle_user, mon.run, snap, message, stop_requested_at))
                    action = DASHBOARD_ACTIONS.get(keys.read(0.25) or "")
        finally:
            mon.stop()
        message = ""
        if action == "quit":
            console.print("[dim]Left the dashboard. The server keeps running; [bold]kagllm[/] reopens it.[/]")
            return
        try:
            if action == "deploy":
                up(detach=True)
            elif action == "stop":
                down()
            elif action == "accounts":
                _accounts_menu()
            elif action == "connect":
                status()
            elif action == "settings":
                _settings_menu()
            elif action == "logs":
                logs()
        except typer.Exit:
            pass
        except FRIENDLY_ERRORS as e:
            message = str(e)


@app.callback(invoke_without_command=True)
def _root(ctx: typer.Context):
    if ctx.invoked_subcommand is None:
        ui.logo()
        if not config.load_profile():
            console.print("Welcome! Let's connect your Kaggle, Hugging Face and ngrok accounts.\n")
            setup()
        watch()


def main() -> None:
    config.import_kllm_settings()
    try:
        result = app(standalone_mode=False)  # returns the exit code when a command calls typer.Exit
        sys.exit(result if isinstance(result, int) else 0)
    except FRIENDLY_ERRORS as e:
        ui.error(str(e))
        sys.exit(1)
    except KeyboardInterrupt:
        sys.exit(130)
    except Exception as e:  # click usage errors and the like
        import click

        if isinstance(e, click.ClickException):
            e.show()
            sys.exit(e.exit_code)
        raise
