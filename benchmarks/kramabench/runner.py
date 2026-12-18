"""Run KramaBench and display per-domain scores and their task-weighted average."""
from __future__ import annotations

import argparse
from collections import deque
from contextlib import ExitStack
from datetime import timedelta
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from time import monotonic

from rich import box
from rich.console import Console
from rich.table import Table
from rich.text import Text

from data_analysis.runtime_settings import resolve_agent_endpoint
from data_analysis.terminal import console, phase, progress_bar


DOMAINS = ("legal", "archeology", "astronomy", "biomedical", "environment", "wildfire")
TASK_PREFIX = "RADAR_TASK_COMPLETED "


def run_domain(
    root: Path, system: str, domain: str, workers: int, verbose: bool, output: Console,
) -> tuple[int, int, int, float | None]:
    command = [
        sys.executable, "-u", "evaluate.py", "--sut", system, "--workload", domain,
        "--num_workers", str(workers), "--no_pipeline_eval",
    ]
    if system == "RADAROracle":
        command.append("--use_truth_subset")
    if verbose:
        command.append("--verbose")

    workload = root / "workload" / f"{domain}.json"
    expected = set()
    if workload.is_file() and system in {"RADAR", "RADAROracle"}:
        expected = {str(task["id"]) for task in json.loads(workload.read_text(encoding="utf-8"))}
    completed = set()
    score = None
    tail = deque(maxlen=10)
    with ExitStack() as display:
        unit = "task" if len(expected) == 1 else "tasks"
        progress = display.enter_context(progress_bar(output, unit, transient=True))
        task = progress.add_task("Running", total=len(expected) or None)
        with subprocess.Popen(
            command, cwd=root, env={**os.environ, "_RADAR_TASK_PREFIX": TASK_PREFIX},
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace",
        ) as process:
            for line in process.stdout:
                message = line.strip()
                if message.startswith(TASK_PREFIX):
                    task_id = message.removeprefix(TASK_PREFIX)
                    if task_id in expected and task_id not in completed:
                        completed.add(task_id)
                        progress.advance(task)
                    continue
                if message == "Evaluating results...":
                    display.close()
                    display.enter_context(phase("Scoring", output.is_interactive and not verbose))
                # KramaBench computes the score with metric-specific support weights.
                match = re.fullmatch(r"Total score is:\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)", message)
                if match:
                    score = float(match[1])
                if verbose:
                    output.print(line, end="", soft_wrap=True)
                elif message:
                    tail.append(message)
            code = process.wait()
    if code:
        output.print(f"{domain} failed (exit {code})", style="bold red")
        if tail:
            output.print("\n".join(tail))
    return code, len(completed), len(expected), score if not code else None


def main() -> int:
    parser = argparse.ArgumentParser(prog="bash benchmarks/kramabench/run.sh", description=__doc__)
    parser.add_argument("domains", nargs="*", default=DOMAINS, help="Defaults to all six domains")
    parser.add_argument("--verbose", action="store_true", help="Show full KramaBench logs")
    args = parser.parse_intermixed_args()
    root = Path(os.getenv("KRAMABENCH_DIR", "Kramabench")).expanduser().resolve()
    oracle = os.getenv("ORACLE") == "1"
    system = os.getenv("SUT_NAME") or ("RADAROracle" if oracle else "RADAR")
    if oracle and system != "RADAROracle":
        parser.error("ORACLE=1 requires SUT_NAME=RADAROracle")
    if not (root / "evaluate.py").is_file():
        parser.error(f"KramaBench evaluate.py not found in {root}. Set KRAMABENCH_DIR.")
    if os.getenv("JUDGE_API_KEY") or os.getenv("JUDGE_BASE_URL"):
        judge = root / "benchmark" / "llm_tools" / "gpt_interface.py"
        if not judge.is_file() or "JUDGE_BASE_URL" not in judge.read_text(encoding="utf-8"):
            parser.error("Apply benchmarks/kramabench/judge-endpoint.patch for separate judge credentials.")
    if system in {"RADAR", "RADAROracle"}:
        try:
            resolve_agent_endpoint()
        except RuntimeError as error:
            parser.error(str(error))
    workers = os.getenv("EVAL_WORKERS", "4")
    if not workers.isdecimal() or int(workers) < 1:
        parser.error("EVAL_WORKERS must be a positive integer")

    output = console()
    unit = "worker" if int(workers) == 1 else "workers"
    output.print(Text.assemble(("KramaBench", "bold cyan"), f"  {system}  {workers} {unit}"))
    table = Table(box=box.SIMPLE_HEAD, header_style="bold cyan")
    table.add_column("Domain")
    table.add_column("Tasks", justify="right")
    table.add_column("Score", justify="right")
    table.add_column("Elapsed", justify="right")
    table.add_column("Status")
    failed = False
    total_completed = total_tasks = total_seconds = 0
    weighted_score = 0.0
    complete = True
    for index, domain in enumerate(args.domains, 1):
        output.print(f"[{index}/{len(args.domains)}] {domain}", style="bold")
        started = monotonic()
        try:
            code, completed, tasks, score = run_domain(root, system, domain, int(workers), args.verbose, output)
        except (OSError, KeyError, TypeError, ValueError) as error:
            output.print(f"{domain} failed. {error}", style="red")
            code, completed, tasks, score = 1, 0, 0, None
        seconds = round(monotonic() - started)
        failed |= code != 0
        total_completed += completed
        total_tasks += tasks
        total_seconds += seconds
        if score is None or not tasks or completed != tasks:
            complete = False
        else:
            # Weight the original percentages before rounding them for display.
            weighted_score += score * tasks
        count = f"{completed}/{tasks}" if tasks else "—"
        percentage = f"{score:.2f}%" if score is not None else "—"
        status = Text("Failed", "red") if code else Text("Done", "green")
        table.add_row(domain, count, percentage, str(timedelta(seconds=seconds)), status)
    if len(args.domains) > 1 and total_tasks:
        table.add_section()
        overall = f"{weighted_score / total_tasks:.2f}%" if complete else "—"
        if not failed and not complete:
            status = Text("Incomplete", "yellow")
        else:
            status = Text("Failed", "red") if failed else Text("Done", "green")
        table.add_row("Overall", f"{total_completed}/{total_tasks}", overall,
                      str(timedelta(seconds=total_seconds)), status, style="bold")
    output.print(table)
    for name, path in (
        ("Scores", root / "results" / "aggregated_results.csv"),
        ("Traces", root / "system_scratch" / system / "trajectories"),
    ):
        if path.exists():
            output.print(Text.assemble((f"{name}  ", "bold"), str(path)), soft_wrap=True)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
