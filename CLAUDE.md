# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

MLOps course project: activity recognition on PAMAP2 (3 IMUs + heart rate, 12 protocol activities)
with a feature-engineered RandomForest baseline, a 1D CNN and a CNN-GRU. The point is exact
reproducibility: DVC-versioned data and pipeline, MLflow lineage on every run, deterministic GPU
training on a Slurm cluster. `docs/grading_checklist.md` maps each rubric line to its evidence;
keep it in sync when evidence (run ids, jobs) changes.

## Two machines

* **Laptop (Windows, `.venv`, CPU torch):** editing, lint, fast tests. No data, no training.
  Activate with `source .venv/Scripts/activate` in Git Bash.
* **Cluster (`ssh deep21`, conda env `mlops`, repo at `/shared/shmqak/projects/pamap2-activity-mlops`):**
  all data, training and tracking. **Never run heavy work on the login node**: every step is a
  Slurm job under `--account=mlops_2026_fall`; GPU jobs are pinned to `rtx2080ti` (results are only
  bit-identical on the same GPU type). Course QOS per user: 2 running jobs, 10 submitted jobs,
  8 CPUs, and every array task counts as a job; `submit_sweep.sh` refuses a round that would
  exceed the submit limit (submit the rest later with `slurm/sweep.sh` and the same
  `PARENT_RUN_ID`, `--array=<i>-<j>`).
  The cluster checkout must be on a pushed, committed revision: tracked runs refuse a dirty tree
  (`DirtyWorkingTreeError`) unless `--allow-dirty`, which tags the run `git.dirty`.

## Commands

```bash
# laptop
pytest -q                                  # fast suite (synthetic data only)
pytest tests/test_windows.py::test_name    # single test
pytest -m "not model"                      # `model` tests auto-skip without a trained bundle
ruff check . && ruff format --check .      # same as CI lint (ruff pinned in requirements.txt)
pre-commit run --all-files                 # hooks: ruff, no-data guard, notebook guard, pytest -x
mkdocs build --strict                      # docs, as in CI

# cluster (from the repo root on deep21)
sbatch --job-name=eda slurm/run_cpu.sh eda                     # any `python -m src.main <cmd>` on CPU
sbatch slurm/repro.sh baseline                                 # dvc repro up to the baseline (CPU)
sbatch --gres=gpu:rtx2080ti:1 --job-name=repro-gpu slurm/repro.sh   # full repro incl. train/evaluate
sbatch slurm/train.sh --set train.lr=3e-4                      # one GPU training run
scripts/submit_sweep.sh configs/sweeps/round_a_lr.txt "<hypothesis>"   # HPO round = parent run + job array
COMMAND=baseline scripts/submit_sweep.sh configs/sweeps/baseline.txt "<hypothesis>"   # CPU sweep
sbatch slurm/verify_repro.sh <run_id>                          # re-run, assert identical metrics + weights hash
make export-runs                                               # regenerate the table in docs/results.md
```

Sweep files have one config per line, each line a space-separated list of `--set` overrides.

## Architecture

* **Config.** `configs/params.yaml` is the single source of truth and the DVC params file.
  `src/config.py` loads it into strict pydantic models (unknown keys fail); `--set a.b=value`
  overrides are applied *before* validation, so they are type-checked. Every run logs the fully
  resolved config (flattened params + `resolved_config.json`), and `reproduce.command` is built
  from it, so any change to behaviour should be a config key, not a code constant.
* **CLI = pipeline.** `src/main.py` (Typer) exposes every step; `dvc.yaml` stages just call those
  commands (`clean → split_window → features → baseline`, `train`, `evaluate`). Slurm scripts all
  `source slurm/common.sh`, which activates conda and exports determinism variables
  (`PYTHONHASHSEED`, `CUBLAS_WORKSPACE_CONFIG`, thread counts) *before* Python starts.
* **Tracking.** All MLflow access goes through `src/tracking.py`. `start_run()` sets lineage tags
  (`git.commit`, `dvc.data_hash`, `config.hash`, `gpu.name`, `reproduce.command`, Slurm ids),
  logs the config, and attaches the Slurm log (`SLURM_LOG_FILE`) on exit. Later steps that reopen a
  run (`evaluate`) use `tag_prefix="evaluate."` so training lineage is not overwritten. Writes go
  through `with_retry` (SQLite lock errors). HPO rounds: `sweep-init` creates a parent run, array
  tasks nest under it via `--parent-run-id`.
* **Store selection.** `slurm/mlflow_env.sh` (sourced by `common.sh`, `submit_sweep.sh`, Makefile):
  a git-ignored `.env` wins (university server `http://10.3.6.35:5000`, basic auth, reachable only
  from the cluster network; browse via `ssh -N -L 5001:10.3.6.35:5000 deep21`); without `.env`
  the interim SQLite store on `/shared/shmqak/mlflow` is used. `MLFLOW_ARTIFACT_ROOT` applies only
  to SQLite. Python reads `.env` with `load_dotenv(override=False)`, so anything exported earlier
  wins over `.env`.
* **Data versions.** `data.version` selects a cleaning profile in `src/clean.py` (v1 naive, v2 full
  quality rules); git tags `data-v1` / `data-v2` mark the DVC state of each. The workspace holds
  the version in the current `dvc.lock`; `src/data_versions.py` fetches any other version read-only
  from the DVC remote into `data/versions/<v>/clean`, so current code can train on old data.
* **Windows.** `src/windows.py::plan_windows` is the single code path for subject-wise split,
  train-only normalisation and window indexing, shared by the baseline features and the deep
  models (leakage checks live in `src/schemas.py`). Val subject 102 and test subject 101 are fixed
  (rule in `docs/data.md`); **the test split is evaluated once, for final models only**; selection
  uses validation macro-F1.
* **Models.** `src/models/` (baseline, cnn, cnn_gru) plus `bundle.py`, a self-contained model
  folder (weights, resolved config, MLflow run id, weights SHA-256) consumed by `evaluate`,
  `verify-repro` and the model-behaviour tests. `src/workflows.py` holds the multi-run flows:
  evaluate, LOSO, sweep parent, verify-repro.

## Rules that are easy to break

* No data, models, `.env`, `mlflow.db` or tracking state in git: `scripts/check_no_data.py` runs
  as a pre-commit hook and over the whole history in CI. Tests use synthetic data only
  (`tests/conftest.py`).
* Numbers in `docs/results.md` are generated by `scripts/export_runs.py`, never typed by hand.
  `docs/experiments.md` is hypothesis-first: each round's plan was written before its runs, and
  results are appended under it with run ids.
* Dependencies are pinned exactly (`requirements.txt`, full transitive `requirements-lock.txt`);
  laptop/CI swap only the torch `+cu126` build for `+cpu`.
* Ruff enforces Google docstrings (`D`) and type hints (`ANN`) on all `src/` code.
* The laptop is Windows: the `mixed-line-ending` hook rejects CRLF, so write files with LF.
* `viz/` is exploratory and deliberately outside the pipeline (output in git-ignored `reports/figures/`).
