"""What kagllm looks like: the logo, the deploy checklist, and the connection panel."""
import time

from rich.console import Console, Group
from rich.panel import Panel
from rich.spinner import Spinner
from rich.table import Table
from rich.text import Text

from . import __version__

console = Console(highlight=False)

LOGO = [
    "██╗  ██╗ █████╗  ██████╗ ██╗     ██╗     ███╗   ███╗",
    "██║ ██╔╝██╔══██╗██╔════╝ ██║     ██║     ████╗ ████║",
    "█████╔╝ ███████║██║  ███╗██║     ██║     ██╔████╔██║",
    "██╔═██╗ ██╔══██║██║   ██║██║     ██║     ██║╚██╔╝██║",
    "██║  ██╗██║  ██║╚██████╔╝███████╗███████╗██║ ╚═╝ ██║",
    "╚═╝  ╚═╝╚═╝  ╚═╝ ╚═════╝ ╚══════╝╚══════╝╚═╝     ╚═╝",
]
# The logo fades top to bottom through these colors; labels, spinner and hints use the first (ACCENT),
# panel borders the last (BORDER).
LOGO_COLORS = ["#00F5A0", "#00EBB8", "#00E1D0", "#00D7E8", "#00C2F5", "#00A8FF"]  # "Aurora": green to sky
ACCENT = LOGO_COLORS[0]
BORDER = LOGO_COLORS[-1]


def logo_text() -> Text:
    text = Text()
    for line, color in zip(LOGO, LOGO_COLORS):
        text.append("  " + line + "\n", style=f"bold {color}")
    text.append(f"  your own LLM API on Kaggle's free GPUs · v{__version__}", style="dim")
    return text


def logo() -> None:
    console.print()
    console.print(logo_text())
    console.print()


def ok(message: str) -> None:
    console.print(f"[green]✔[/] {message}")


def warn(message: str) -> None:
    console.print(f"[yellow]![/] {message}")


def error(message: str) -> None:
    console.print(f"[red]✖[/] {message}")


def duration(seconds: float) -> str:
    minutes, seconds = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}:{minutes:02d}:{seconds:02d}" if hours else f"{minutes}:{seconds:02d}"


class Checklist:
    """The live deploy progress: one row per step, with a spinner on the running one."""

    STEPS = [
        ("account", "Kaggle account"),
        ("model", "Model file"),
        ("tokens", "Tokens on Kaggle"),
        ("run", "Run started"),
        ("queue", "Waiting for a GPU"),
        ("setup", "Preparing the GPU machine"),
        ("strata", "Strata engine"),
        ("llama", "llama.cpp"),
        ("download", "Downloading model"),
        ("server", "Loading model on the GPUs"),
        ("tunnel", "Opening the public URL"),
    ]

    def __init__(self):
        self.keys = [key for key, _ in self.STEPS]
        self.labels = dict(self.STEPS)
        self.state = {key: "pending" for key in self.keys}
        self.detail = {key: "" for key in self.keys}
        self.started: dict[str, float] = {}
        self.finished: dict[str, float] = {}
        self.spinner = Spinner("dots", style=ACCENT)

    def skip(self, key: str) -> None:
        """Drop a step this run never reaches: llama.cpp or Strata, whichever isn't the engine."""
        if key in self.keys:
            self.keys.remove(key)
            for state in (self.state, self.detail, self.started, self.finished):
                state.pop(key, None)

    def start(self, key: str, detail: str = "") -> None:
        self.state[key] = "running"
        self.started[key] = time.monotonic()
        if detail:
            self.detail[key] = detail

    def done(self, key: str, detail: str | None = None) -> None:
        if key not in self.started:
            self.started[key] = time.monotonic()
        self.state[key] = "done"
        self.finished[key] = time.monotonic()
        if detail is not None:
            self.detail[key] = detail

    def fail(self, key: str, detail: str) -> None:
        self.state[key] = "failed"
        self.detail[key] = detail

    def advance_to(self, key: str, detail: str = "") -> None:
        """A log marker for `key` arrived: everything before it is finished."""
        for earlier in self.keys[: self.keys.index(key)]:
            if self.state[earlier] in ("pending", "running"):
                self.done(earlier)
        if self.state[key] != "running":
            self.start(key, detail)
        elif detail:
            self.detail[key] = detail

    def current(self) -> str | None:
        return next((key for key in self.keys if self.state[key] == "running"), None)

    def __rich__(self):
        table = Table.grid(padding=(0, 2))
        table.add_column(width=2)
        table.add_column(min_width=26)
        table.add_column(style="dim")
        table.add_column(justify="right", style="dim")
        now = time.monotonic()
        for key in self.keys:
            state = self.state[key]
            elapsed = ""
            if state == "running":
                icon, label_style = self.spinner, "bold"
                elapsed = duration(now - self.started[key])
            elif state == "done":
                icon, label_style = Text("✔", style="green"), ""
                if self.finished[key] - self.started[key] >= 1:
                    elapsed = duration(self.finished[key] - self.started[key])
            elif state == "failed":
                icon, label_style = Text("✖", style="red"), "red"
            else:
                icon, label_style = Text("○", style="dim"), "dim"
            table.add_row(icon, Text(self.labels[key], style=label_style), self.detail[key], elapsed)
        return table


def connection_panel(account: str, url: str, api_key: str, model: str, ctx: int, hours_left: float | None) -> Panel:
    table = Table.grid(padding=(0, 2))
    table.add_column(style=f"bold {ACCENT}")
    table.add_column()
    table.add_row("Base URL", Text(url, style="bold"))
    table.add_row("API key", api_key)
    table.add_row("Model", model)
    table.add_row("Context", f"{ctx:,} tokens")
    table.add_row("Account", account)
    if hours_left is not None:
        table.add_row("Stops in", f"about {hours_left:.1f} h (or run kagllm down)")
    return Panel(table, title="[bold green]Server ready", border_style="green", padding=(1, 2))


STATUS_STYLE = {
    "RUNNING": ("●", "green", "running"),
    "QUEUED": ("●", "yellow", "waiting for a GPU"),
    "NEW_SCRIPT": ("●", "yellow", "starting"),
    "CHECKING": ("○", "dim", "checking..."),
    "COMPLETE": ("●", "dim", "stopped"),
    "CANCEL_REQUESTED": ("●", "yellow", "stopping"),
    "CANCEL_ACKNOWLEDGED": ("●", "dim", "stopped"),
    "ERROR": ("●", "red", "failed (see logs)"),
    "NONE": ("○", "dim", "never deployed"),
    "STOPPING": ("●", "yellow", "stopping · Kaggle is closing the run (takes a few minutes)"),
}
ACTIVE = ("RUNNING", "QUEUED", "NEW_SCRIPT", "CHECKING")


def display_status(kaggle_status: str, run: dict, stopped_in_log: bool, stop_requested_at: float | None) -> str:
    """Kaggle's status, corrected for stops: a stopped run keeps showing RUNNING while Kaggle closes it,
    and one stopped mid-load ends as ERROR."""
    stop_sent = stop_requested_at is not None and stop_requested_at > (run.get("started") or 0)
    if kaggle_status in ACTIVE and (stopped_in_log or stop_sent):
        return "STOPPING"
    if kaggle_status == "ERROR" and stop_sent:
        return "COMPLETE"
    return kaggle_status
KEYS_HELP = "[bold]u[/] deploy  [bold]d[/] stop  [bold]a[/] accounts  [bold]c[/] connect info  [bold]l[/] logs  [bold]s[/] settings  [bold]q[/] quit"


def _bar(fraction: float, width: int = 20) -> Text:
    filled = round(max(0.0, min(fraction, 1.0)) * width)
    color = "green" if fraction < 0.7 else "yellow" if fraction < 0.9 else "red"
    return Text("█" * filled, style=color) + Text("░" * (width - filled), style="dim")


def _ago(timestamp: float | None) -> str:
    return "" if timestamp is None else f"{duration(time.time() - timestamp)} ago"


QUEUE_HINT_AFTER = 120


def queue_hint(waited_seconds: float, attempt: int = 1, max_attempts: int = 1) -> str:
    """Says the wait is on Kaggle's side, so a long queue doesn't look like kagllm hanging."""
    if attempt > 1 and waited_seconds < QUEUE_HINT_AFTER:
        return f"Kaggle's GPU queue was slow, so kagllm resubmitted the run (attempt {attempt} of {max_attempts})"
    if waited_seconds < QUEUE_HINT_AFTER:
        return ""
    hint = "Waiting on Kaggle: its free GPUs are busy. Ctrl+C is safe: kagllm reopens the run."
    if attempt < max_attempts:
        hint += " kagllm resubmits it if this goes on."
    return hint


def quota_text(quota: dict) -> Text:
    used, total = quota["used_h"], quota["total_h"]
    text = Text(f"{used:.1f} of {total:.0f} h used this week ") + _bar(used / total if total else 0, 12)
    if quota.get("resets"):
        text += Text(f"   resets {quota['resets']:%b %d}", style="dim")
    return text


def dashboard(
    profile_name: str, kaggle_user: str, run: dict, snap, message: str = "", stop_requested_at: float | None = None
) -> Panel:
    """The live home screen. `run` is the profile's last_run, `snap` a monitor.Snapshot."""
    state = display_status(snap.status, run, snap.stopped, stop_requested_at)
    icon, color, label = STATUS_STYLE.get(state, ("●", "white", state.lower()))
    running = state == "RUNNING"
    table = Table.grid(padding=(0, 2))
    table.add_column(style=f"bold {ACCENT}", min_width=8)
    table.add_column()

    status = Text(f"{icon} {label}", style=f"bold {color}")
    if running and run.get("started"):
        left = run["hours"] - (time.time() - run["started"]) / 3600
        status += Text(f"   up {duration(time.time() - run['started'])} · stops in about {max(left, 0):.1f} h", style="dim")
    queued_for = time.time() - run["started"] if state == "QUEUED" and run.get("started") else None
    if queued_for is not None:
        status += Text(f"   for {duration(queued_for)}", style="dim")
    table.add_row("Server", status)
    if queued_for is not None and queue_hint(queued_for):
        table.add_row("", Text(queue_hint(queued_for), style="yellow"))

    if run and state in ACTIVE:
        context = f"{run['ctx']:,} context" if run.get("ctx") else "auto context"
        table.add_row("Model", f"{run.get('model')} · {context}")
        live_url = snap.url or run.get("url")
        if live_url:
            url = Text(live_url, style="bold")
            if snap.url_ok:
                url += Text(f"  ✔ answering · {snap.latency_ms} ms", style="green")
            elif snap.url_ok is False:
                url += Text("  ✖ not answering", style="red")
        else:
            url = Text("starting... (the URL appears once the model is loaded)", style="dim")
        table.add_row("URL", url)

    if running:
        if snap.gpus:
            for gpu in snap.gpus:
                mem = gpu["mem_used"] / gpu["mem_total"] if gpu["mem_total"] else 0
                line = Text(f"{gpu['util']:3.0f}% ") + _bar(gpu["util"] / 100, 12)
                line += Text(f"   mem {gpu['mem_used'] / 1024:4.1f}/{gpu['mem_total'] / 1024:.1f} GB ") + _bar(mem, 12)
                line += Text(f"   {gpu['temp']:.0f}°C", style="dim")
                table.add_row(f"GPU {gpu['index']}", line)
            table.add_row("", Text(f"GPU stats {_ago(snap.gpus_at)}", style="dim"))
        else:
            table.add_row("GPU", Text("waiting for stats (they start once the server is ready)", style="dim"))

    if snap.quota:
        table.add_row("GPU hours", quota_text(snap.quota))

    if snap.error:
        table.add_row("", Text(snap.error, style="yellow"))
    if message:
        table.add_row("", Text(message, style="bold yellow"))

    title = f"[bold]{kaggle_user}[/] [dim]({profile_name})[/]"
    return Panel(table, title=title, title_align="left", subtitle=KEYS_HELP, border_style=color if running else BORDER, padding=(1, 2))


def snippets_panel(snippets: dict[str, str]) -> Panel:
    parts = []
    for title, text in snippets.items():
        parts += [Text(title, style="bold"), Text(text, style=ACCENT), Text("")]
    return Panel(Group(*parts[:-1]), title="Connect anything", border_style=BORDER, padding=(1, 2))
