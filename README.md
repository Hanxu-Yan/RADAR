# RADAR

RADAR is an **auditable runtime for agentic data analysis**. It makes an
agent’s analytical choices inspectable and supports their revision through
execution feedback.

RADAR builds a reusable **Source Map** of heterogeneous files. For each
question, it retrieves relevant evidence and tracks where it came from and
how much of each source was inspected. **Runtime validation** checks proposed
operations against this evidence and observations recorded by typed operators.
When RADAR detects a conflict, it can reject the operation or provide
diagnostic feedback so the agent can revise its analysis.

![RADAR builds a Source Map, explores relevant sources for each query, and validates operators during execution.](assets/radar-overview.png)

## Installation

Requires Python 3.10 or later.

```bash
git clone https://github.com/Hanxu-Yan/RADAR.git
cd RADAR
python -m pip install -e .
```

## Quick start

Set the API key and base URL for your OpenAI-compatible model provider.

```bash
export OPENAI_API_KEY="your-api-key"
export OPENAI_BASE_URL="https://your-api-endpoint/v1"
```

You can also pass `api_key` and `base_url` directly to `RADAR(...)`.
Each argument overrides its corresponding environment variable.

Place your data files in `./my_data`, then ask a question:

```python
from data_analysis import RADAR

agent = RADAR(model="your-model-name", output_dir="./radar_outputs")
agent.process_dataset("./my_data")
result = agent.query("What are the total sales by region?")

if result.error:
    raise RuntimeError(result.error)
print(result.answer)
```

Call `process_dataset()` once for your data directory, then use `query()` for
each question. Call `process_dataset()` again when changing the data.

To generate a file, include the output requirement in your question:

```python
result = agent.query("Save the total sales by region to sales_by_region.csv.")
print(result.artifacts)
```

Generated files and run logs are saved under `output_dir`. Keep this directory
outside your input data directory.
Set `verbose=True` in `RADAR(...)` to show progress.

## Command line

You can also use the included example script:

```bash
python examples/analyze.py ./my_data "What are the total sales by region?" \
    --model your-model-name --output-dir ./radar_outputs
```

The CLI writes the JSON answer to stdout and shows progress on stderr when
running in a terminal. Use `--quiet` to hide progress or `--verbose` to include
it in logs.

## Evaluation

We use [KramaBench](benchmarks/kramabench/README.md) to illustrate how to evaluate RADAR.

## Citation

If you use this codebase, or otherwise found our work valuable, please cite:

```bibtex
@misc{yan2026failloudlyauditableruntime,
  title={Fail Loudly: An Auditable Runtime for Agentic Data Analysis},
  author={Hanxu Yan and Langxuan Deng and Zhengle Wang and Yibo Wang and Chunwei Liu},
  year={2026},
  eprint={2609.32528},
  archivePrefix={arXiv},
  primaryClass={cs.AI},
  url={https://arxiv.org/abs/2609.32528},
}
```

## License

This project is released under the [MIT License](https://github.com/Hanxu-Yan/RADAR/blob/main/LICENSE).
