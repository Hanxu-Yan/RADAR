"""Progress reporting for local runs. Keep machine-readable output on stdout."""
from __future__ import annotations

from contextlib import contextmanager
from time import monotonic
from typing import Callable, Iterator, TYPE_CHECKING

from rich.console import Console
from rich.live import Live
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeElapsedColumn
from rich.spinner import Spinner
from rich.text import Text

from ._streams import diagnostic_stderr

if TYPE_CHECKING:
    from .api import AnalysisResult


def console() -> Console:
    stream = diagnostic_stderr()
    auto = None if stream.isatty() else False
    return Console(
        file=stream, markup=False, highlight=False, emoji=False, force_jupyter=False,
        force_terminal=auto, force_interactive=auto,
    )


def progress_bar(output: Console, unit: str, *, transient: bool = False) -> Progress:
    return Progress(
        TextColumn("{task.description}", style="bold cyan", markup=False),
        BarColumn(bar_width=None, complete_style="cyan", finished_style="green"),
        MofNCompleteColumn(), TextColumn(unit), TimeElapsedColumn(),
        console=output, auto_refresh=output.is_interactive, refresh_per_second=8,
        transient=transient, disable=not output.is_interactive,
        redirect_stdout=False, redirect_stderr=False,
    )


@contextmanager
def source_progress(total: int, enabled: bool) -> Iterator[Callable[[], None]]:
    if not enabled:
        yield lambda: None
        return
    output = console()
    unit = "file" if total == 1 else "files"
    if not output.is_interactive or not total:
        yield lambda: None
        output.print(Text.assemble(("Source Map", "bold cyan"), f"  {total:,} {unit}"))
        return
    with progress_bar(output, unit) as progress:
        task = progress.add_task("Source Map", total=total)
        yield lambda: progress.advance(task)


def cached_source_map(count: int) -> None:
    unit = "file" if count == 1 else "files"
    console().print(Text.assemble(
        ("Source Map", "bold cyan"), f"  {count:,} {unit}  ", ("cached", "green"),
    ))


@contextmanager
def phase(name: str, enabled: bool, steps: Callable[[], int] | None = None) -> Iterator[None]:
    if not enabled:
        yield
        return
    output = console()
    started = monotonic()

    def label() -> Text:
        text = Text.assemble((name, "bold cyan"))
        if steps is not None:
            count = steps()
            text.append(f"  {count} step{'s' if count != 1 else ''}")
        text.append(f"  {monotonic() - started:.1f}s", style="dim")
        return text

    if output.is_interactive:
        spinner = Spinner("dots", style="cyan")

        def render() -> Spinner:
            spinner.update(text=label())
            return spinner

        with Live(
            console=output, get_renderable=render, transient=True, refresh_per_second=8,
            redirect_stdout=False, redirect_stderr=False,
        ):
            yield
    else:
        yield
    output.print(label())


def query_summary(result: AnalysisResult, elapsed: float) -> None:
    output = console()
    status = ("Failed", "bold red") if result.error else ("Finished", "bold green")
    output.print(Text.assemble(
        status, f"  {result.token_usage.get('total', 0):,} tokens  ", (f"{elapsed:.1f}s", "dim"),
    ))
    if result.trace_path:
        output.print(Text.assemble(("Trace  ", "bold"), str(result.trace_path)), soft_wrap=True)
