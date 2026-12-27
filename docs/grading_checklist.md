# Grading checklist

One row per rubric line, pointing at the evidence.

| # | Requirement | Evidence |
|---|---|---|
| 1a | Task, data, target, metrics | [Overview](index.md), README |
| 1b | Repository structure, `.gitignore` | README "Repository layout", `.gitignore` |
| 1c | Reproducible environment | `requirements.txt` (exact pins), `requirements-lock.txt`, [Environment](environment.md), README setup |
| 2a | Data loading + structure | `src/download.py`, `src/schemas.py::RAW_SCHEMA`, [Data](data.md) |
| 2b | EDA | `src/eda.py`, MLflow run `6874eb37f09d497cad9398c0cc08d49d` (`stage=eda`, job 10606), findings in [Data](data.md) |
| 2c | Quality issues found **and** fixed | `src/clean.py`, counts per rule in [Data](data.md) (MLflow runs `5fa7b8d1…` v1, job 10608, `2146ff90…` v2, job 10607, `stage=clean`), `tests/test_clean.py` |
| 2d | Re-runnable preprocessing | `dvc.yaml` stages `clean`, `split_window`, `features` |
| 2e | Split, leakage prevention | `src/split.py`, `windows_schema` leakage check, `tests/test_split.py`, `tests/test_windows.py` |
| 3a | Baseline | `src/models/baseline.py`, `src/train.py::run_baseline`, DVC stage `baseline` (`dvc repro --force`, job 10607), MLflow run `25fb74aa85314823843ce5f16ea941ab`: val macro-F1 0.9208 |
| 3b | Additional model, configurable training | `src/models/cnn.py`, `src/models/cnn_gru.py`, `configs/params.yaml`, `--set` overrides |
| 4a | MLflow integration | `src/tracking.py` |
| 4b | Hyperparameters logged automatically | `start_run` logs the flattened resolved config + `resolved_config.json` |
| 4c | Train + validation metrics | `train_loss_step`, `train_*`/`val_*` per epoch (`src/train.py::fit`) |
| 4d | Artifacts | bundle, confusion matrices, learning curves, reports, feature importances, lock file, Slurm log |
| 4e | ≥ 4 runs, logical HPO | [Experiments](experiments.md): Rounds A, S, D and C with MLflow parent runs `95509c8e`, `c35ecc78`, `e1b6c90b`, `ece88d5e`; [Results](results.md) |
| 5a | Modular code | `src/` modules, single `plan_windows` code path |
| 5b | Docstrings | ruff `D` rules (Google convention), [API reference](api.md) |
| 5c | Type hints | ruff `ANN` rules |
| 5d | Readability | ruff `E,F,I,UP,B,SIM,RUF,N` |
| 5e | Ruff + pre-commit | `pyproject.toml`, `.pre-commit-config.yaml` |
| 5f | Structured logging | `src/utils.py` (`key=value` text or JSON lines, run/stage context) |
| 6a | ≥ 3 unit tests | `tests/test_clean.py`, `test_windows.py`, `test_features.py`, `test_split.py`, `test_utils.py`, `test_config.py` |
| 6b | Pandera, valid + invalid | `tests/test_schemas.py` |
| 6c | ≥ 3 model-behaviour tests | `tests/test_model_behaviour.py` (INV noise, INV shift, MFT, DIR; DIR fails for the final CNN, see [Weaknesses](weaknesses.md)) + `tests/test_models.py` |
| 6d | Integration test (CLI) | `tests/test_cli.py` |
| 6e | Tests in pre-commit | `.pre-commit-config.yaml` hook `pytest` |
| 7a | DVC | `dvc.yaml`, `dvc.lock`, `data/raw.dvc` |
| 7b | ≥ 2 data versions | git tags `data-v1` (naive), `data-v2` (full quality pipeline), table in [Data](data.md#data-versions) |
| 7c | External storage + restore | DVC remote on `/shared`, restore from an empty cache in job 10152, output in [Reproducibility](reproducibility.md) |
| 7d | Versioned pipeline, traceability | lineage tags `git.commit`, `dvc.data_hash`, `config.hash`, `reproduce.command` |
| 8a | Automatic CI | `.github/workflows/ci.yml` (push + PR) |
| 8b | Lint + tests in CI | jobs `lint`, `test` |
| 8c | Reporting | JUnit check run, step summary, uploaded reports, README badges |
| 9a | Comparisons | [Results](results.md): final forest `d2fb3901` against final CNN `0daa3b44`, LOSO `245f81fd` / `8ec85f84` |
| 9b | Weaknesses | [Weaknesses](weaknesses.md) |
