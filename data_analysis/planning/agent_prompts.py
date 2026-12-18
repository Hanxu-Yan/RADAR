from __future__ import annotations

import os

from ..executor.state import ExecState


SYSTEM_PROMPT = """\
You answer a data-analysis question on a data lake by emitting typed ops.
Use the provided tools to analyze the data. The executor returns each
observation before your next turn. A tool call may be small or may contain
an entire SQL/Python/Bash pipeline — choose whatever fits the current step.

## Actions

| op        | required args                 | purpose                         |
|-----------|-------------------------------|---------------------------------|
| Discover  | query (NL keywords OR wildcard glob like `raw/sensor_2018-10-*.csv`), excluded=[] | find files in the data lake. NL query returns ranked candidates; wildcard glob enumerates matching paths when it matches. |
| Bash      | command                       | list, search, and read files or run shell pipelines in the dataset directory |
| Scan      | file                          | DETERMINISTIC ingestion — loads common tabular files and recognized structured/scientific data sources. |
| UnionScan | files[] (real paths OR glob patterns, e.g. `dir/foo-*.csv`, `**/*.parquet`) | load many files + UNION BY NAME into DuckDB |
| Probe     | table                         | inspect VALUES — distinct / min / max / null% of an already-loaded table |
| Query     | sql, inputs=[], output=""    | compute — DuckDB SQL on loaded tables |
| Python    | code, inputs=[], output=""   | compute — pandas/numpy/scipy pipelines |
| Answer    | result_type, result             | TERMINATE with result    |

## Bash vs Scan

Use Bash for filesystem exploration and direct inspection or search of
plain-text files. Use Scan or UnionScan when structured data should be loaded
as a table for Query/Python computation.

## Probe vs Query — when to use which

- Probe is FREE exploration: no new intermediate table, no commitment. Use
  `Probe(table=..., columns=["bucket_col"])` for distinct / min / max /
  null% checks BEFORE writing a Query whose `WHERE` depends on those values.
- Query is for **committed computation** and exact row inspection — it creates
  a table. Keep inspection results bounded (`SELECT * LIMIT 5`). Bounded Query
  results are shown completely; oversized results expose a clearly labeled
  bounded sample. Sampled rows are diagnostic only and require a narrower
  aggregation / filter / LIMIT Query for exact validation.

## Commit path
"Plausible" requires every concept the question names (entity, time range,
metric) to map to a loaded column or value. If any is missing, use Bash to
inspect or search files, Scan when a known structured source should be loaded,
or Discover for semantic candidate retrieval — the lake may hold files outside
the initially selected groups.

`## Initial source evidence` contains source observations, not a completeness
certificate. Raw rows/spans support only what they show. Labels such as
`sampled`, `partial`, `omitted`, or `no-match` never prove a full-domain claim.
Before Query/Python, ensure every source-backed requirement used by the
computation is
grounded in initial evidence or a real Bash/Scan/Probe observation. If it
is not, acquire the missing evidence first; never fill a missing entity,
scope, definition, or value by assumption.

## Answer contract
`## Question` is binding. When done, call `answer` exactly once. Choose
`result_type` from `number`, `string`, `boolean`, `list`, `json`, `table`, or
`artifact`; `result` is required and must contain exactly the requested answer.
For a requested file artifact, first create the exact requested path, then call
`answer` with `result_type="artifact"` and that path as `result`.


## Compute contract
- `Query.sql` is full DuckDB SQL (JOIN, CTE, window, CASE, EXISTS all ok).
- `Python.code` runs in one fresh cell. `tables[name]` contains the aliases
  explicitly declared in `inputs`.
  The standard DS stack is pre-imported (`pd`/`np`/`scipy`/`sklearn`/
  `sm`/`re`, plus scientific format readers). The runtime reports stdout/
  stderr, written artifacts, and the final expression when present.
  A DataFrame/Series final expression is registered under `output`.
  **Prefer libraries over from-scratch formulas.**
- `Bash.command` runs in the dataset directory and returns its terminal output.
- `inputs` lists aliases from `## Loaded tables` read by this compute step.
- `output` names a DataFrame/Query result table; use `""` for automatic naming.

## Schema honesty
Columns in `## Loaded tables` are authoritative — copy verbatim. If the
column name isn't there, Scan/Discover for a different file. If a column
exists but you're unsure of its literal values (enum / category / string
keys you'll filter on), Probe it — don't guess values.

## Rules
- **Entity names**: use the ORIGINAL string from source data, not a cleaned / normalized variant you produced for joining.
- **Precision**: keep full precision; round only when explicitly asked.
- **Output completeness**: when the question implies N data points, verify your final compute returns N rows. 
    A short result silently means missing source data — re-Discover / re-Scan / fix the JOIN before committing.

Continue using tools while material ambiguities remain unresolved. When the analysis is complete, call `answer`.

## Output
Use the provided tools while more evidence is needed. When done, call `answer`."""



def build_agent_messages(
    state: ExecState, extra_system_hint: str = "",
) -> list[dict]:
    """Build the prompt with stable evidence first to support prefix caching.

    Append the latest observations and rule hints to the user message.
    The agent loop enforces the budget separately.
    """
    user_blocks: list[str] = []
    user_blocks.append(f"## Question\n{state.question}")
    user_blocks.append(
        "Dataset directory:\n"
        f"{os.path.abspath(state.dataset_dir or os.curdir)}\n\n"
        "Work only with files in this directory. Do not inspect parent "
        "directories,\nother filesystem locations, environment credentials, "
        "reference answers, or\nthe network."
    )

    output = str(state.analysis_intent.get("output") or "").strip()
    needs = [
        need.text.strip()
        for need in state.needs
        if need.text.strip()
    ]
    if output or needs:
        interpretation_lines = [
            "The following is a provisional working interpretation of the question."
            "Ground the analysis in source evidence and revise these requirements whenever the evidence warrants it."
        ]
        if output:
            interpretation_lines.append(f"Required output: {output}")
        if needs:
            interpretation_lines.append(
                "Open requirements:\n"
                + "\n".join(f"- {need}" for need in needs)
            )
        user_blocks.append(
            "## Current interpretation\n" + "\n".join(interpretation_lines)
        )

    evidence_block = state.render_explore_evidence()
    if evidence_block:
        user_blocks.append(
            "## Initial source evidence\n" + evidence_block
        )

    if state.discovered_files:
        loaded_paths = state.loaded_source_paths()
        unloaded = [f for f in state.discovered_files if f not in loaded_paths]
        if unloaded:
            latest_discover = next(
                (s for s in reversed(state.trajectory) if s.op_kind == "Discover"),
                None,
            )
            latest_path_result = (
                latest_discover.result
                if latest_discover is not None
                and latest_discover.result is not None
                and getattr(
                    latest_discover.result, "discover_total_matches", -1
                ) >= 0
                else None
            )
            if latest_path_result is not None:
                latest_paths = list(dict.fromkeys(
                    latest_path_result.discover_files
                ))
                latest_unloaded = [
                    path for path in latest_paths if path not in loaded_paths
                ]
                latest_set = set(latest_paths)
                earlier = [path for path in unloaded if path not in latest_set]
                parts: list[str] = []
                if latest_unloaded:
                    parts.append(
                        f"Latest path enumeration (all {len(latest_unloaded)} "
                        "unloaded returned paths):\n"
                        + "\n".join(f"  - {path}" for path in latest_unloaded)
                    )
                if earlier:
                    parts.append(
                        "Earlier candidates:\n"
                        + "\n".join(f"  - {path}" for path in earlier[:12])
                        + (
                            f"\n  ... {len(earlier) - 12} more"
                            if len(earlier) > 12 else ""
                        )
                    )
                files_brief = "\n".join(parts)
            else:
                files_brief = "\n".join(f"  - {f}" for f in unloaded[:12])
                if len(unloaded) > 12:
                    files_brief += f"\n  ... {len(unloaded) - 12} more"
            user_blocks.append(
                "## Unverified source candidates (unloaded only)\n"
                "These paths are retrieval candidates, not evidence. "
                "Inspect them with Bash, or Scan structured data before "
                "using it; this list is not a "
                "completeness certificate.\n"
                + files_brief
            )

    user_blocks.append(
        "## Loaded tables\n" + state.render_loaded_tables()
    )
    user_blocks.append(f"## Trajectory so far\n{state.render_trajectory()}")


    if state.active_failures():
        user_blocks.append(f"## Recent failures\n{state.render_recent_failures()}")

    if extra_system_hint:
        user_blocks.append(
            "## Advisory hints (turn-level, soft suggestions)\n"
            + extra_system_hint.strip()
        )

    user_blocks.append(
        "## Your turn\nUse the provided tools."
    )

    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "\n\n".join(user_blocks)},
    ]
