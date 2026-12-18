# Evaluating RADAR on KramaBench

## Setup

Use Python 3.10 or later and run all commands from the RADAR repository root.

```bash
python -m pip install -e .
git clone https://github.com/mitdbg/Kramabench.git Kramabench
cp benchmarks/kramabench/radar.py benchmarks/kramabench/radar_oracle.py Kramabench/systems/
```

To register both adapters with [KramaBench](https://github.com/mitdbg/Kramabench),
add these imports to `Kramabench/systems/__init__.py`.

```python
from .radar import RADAR
from .radar_oracle import RADAROracle
```

### Wildfire data

The `wildfire` domain requires two additional files from Kaggle.

```bash
python Kramabench/data/wildfire/input/load_data.py
```

The script prints the download directories. Copy `WeatherEvents_Jan2016-Dec2022.csv`
and `ZHVI.csv` from those directories into `Kramabench/data/wildfire/input/`.

## Model configuration

Set RADAR's API credentials and model. `EVAL_MODEL` defaults to `deepseek-v4-flash`.

```bash
export OPENAI_API_KEY="your-api-key"
export OPENAI_BASE_URL="https://your-endpoint/v1"
export EVAL_MODEL="deepseek-v4-flash"
```

KramaBench uses `gpt-5-mini` to score some answers. By default, the judge
shares RADAR's API key and endpoint.

### Optional judge configuration

Apply the [judge patch](judge-endpoint.patch) once to use separate judge
credentials or the OpenRouter model name `openai/gpt-5-mini`.

```bash
git -C Kramabench apply ../benchmarks/kramabench/judge-endpoint.patch
```

Set one or both variables. Each defaults to its corresponding `OPENAI_*` value.

```bash
export JUDGE_API_KEY="your-judge-key"
export JUDGE_BASE_URL="https://your-judge-endpoint/v1"
```

## Evaluation

In **Full Input** mode (default), RADAR uses the Source Map to select
relevant sources for each question.

```bash
bash benchmarks/kramabench/run.sh astronomy
```

In **Oracle Input** mode, RADAR skips source selection and uses the sources
that KramaBench lists for each question.

```bash
ORACLE=1 bash benchmarks/kramabench/run.sh astronomy
```

Pass one or more domain names or omit them to run all six domains
(`archeology`, `astronomy`, `biomedical`, `environment`, `legal`, and `wildfire`).

The script scores answers and skips pipeline evaluation (`--no_pipeline_eval`).
It uses four workers by default. Set `EVAL_WORKERS` to change the worker count.
The terminal shows task progress and a score table. Add `--verbose` to see
the full KramaBench logs.

## Results

Paths are relative to `Kramabench/`. The system name is `RADAR` for Full Input
and `RADAROracle` for Oracle Input.

| Output | Path |
| --- | --- |
| Aggregate scores | `results/aggregated_results.csv` |
| Per-task scores | `results/<system>/<domain>_measures_<timestamp>.csv` |
| Execution traces | `system_scratch/<system>/trajectories/<domain>/<task_id>.json` |
