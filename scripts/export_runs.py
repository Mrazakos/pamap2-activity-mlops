"""Write the result tables of all tracked runs into ``docs/results.md``.

Queries MLflow (``MLFLOW_TRACKING_URI``) and replaces every block between
``<!-- <name>:start -->`` and ``<!-- <name>:end -->`` with a Markdown table of
parameters and metrics only (never data): the final models, their per-class
test F1, leave-one-subject-out, the seed averages and the list of all runs.
Every number in these tables therefore comes straight from the tracking store::

    python -m scripts.export_runs [--out docs/results.md]
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import mlflow
import pandas as pd

from src.config import load_config
from src.constants import ACTIVITY_NAMES
from src.tracking import experiment_name, tracking_uri

PARAMS: dict[str, str] = {
    "seed": "seed",
    "data.version": "data",
    "data.sensor_subset": "sensors",
    "windows.window_seconds": "window s",
    "train.lr": "lr",
    "train.batch_size": "bs",
    "model.dropout": "dropout",
    "model.conv_channels": "channels",
    "train.class_weighting": "cls-w",
    "train.weight_decay": "wd",
    "train.scheduler": "sched",
    "baseline.n_estimators": "trees",
    "baseline.max_depth": "depth",
}
METRICS: dict[str, str] = {
    "best_val_macro_f1": "val macro-F1",
    "best_val_accuracy": "val acc",
    "best_val_f1_standing": "val F1 standing",
    "test_macro_f1": "test macro-F1",
    "test_accuracy": "test acc",
    "best_epoch": "best ep",
    "loso_macro_f1_mean": "LOSO mean",
    "loso_macro_f1_std": "LOSO std",
}


def fetch_runs() -> pd.DataFrame:
    """Fetch every finished run of the experiment, oldest first.

    Returns:
        The raw ``mlflow.search_runs`` table.
    """
    mlflow.set_tracking_uri(tracking_uri())
    return mlflow.search_runs(
        experiment_names=[experiment_name(load_config())],
        filter_string="attributes.status = 'FINISHED'",
        order_by=["attributes.start_time ASC"],
    )


def _column(runs: pd.DataFrame, name: str) -> pd.Series:
    """A column of the raw runs table, all missing if no run has it."""
    return runs[name] if name in runs else pd.Series(float("nan"), index=runs.index, dtype=object)


def final_runs(runs: pd.DataFrame) -> pd.DataFrame:
    """The final models: evaluated on test, not a LOSO fold and not a verification re-run.

    Args:
        runs: Output of :func:`fetch_runs`.

    Returns:
        The matching rows of ``runs``.
    """
    keep = (
        (_column(runs, "tags.test.evaluated") == "true")
        & _column(runs, "tags.mlflow.parentRunId").isna()
        & _column(runs, "tags.verify_of").isna()
    )
    return runs.loc[keep.fillna(False).astype(bool)]


def final_table(runs: pd.DataFrame) -> pd.DataFrame:
    """Validation and test scores of the final models.

    Args:
        runs: Output of :func:`fetch_runs`.

    Returns:
        One row per final model.
    """
    final = final_runs(runs)
    table = pd.DataFrame({"model": _column(final, "tags.model.kind")})
    for key in ("best_val_macro_f1", "best_val_accuracy", "test_macro_f1", "test_accuracy"):
        table[METRICS[key]] = _column(final, f"metrics.{key}").astype(float).round(3)
    table["run_id"] = final["run_id"].str[:8]
    return table.reset_index(drop=True)


def per_class_table(runs: pd.DataFrame) -> pd.DataFrame:
    """Test F1 per activity, one column per final model.

    Args:
        runs: Output of :func:`fetch_runs`.

    Returns:
        One row per activity.
    """
    final = final_runs(runs)
    table = pd.DataFrame({"activity": list(ACTIVITY_NAMES.values())})
    for _, run in final.iterrows():
        scores = [run.get(f"metrics.test_f1_{name}", float("nan")) for name in table["activity"]]
        table[run["tags.model.kind"]] = pd.Series(scores, dtype=float).round(3)
    return table.dropna(subset=table.columns[1:], how="all").reset_index(drop=True)


def loso_table(runs: pd.DataFrame) -> pd.DataFrame:
    """Leave-one-subject-out macro-F1 per held-out subject, one column per model.

    Args:
        runs: Output of :func:`fetch_runs`.

    Returns:
        One row per held-out subject, then the mean and the standard deviation.
    """
    held_out = _column(runs, "tags.loso.held_out")
    folds = runs.loc[held_out.notna()]
    if folds.empty:
        return pd.DataFrame()
    table = pd.DataFrame(
        {
            "held out": held_out.loc[folds.index].astype(str),
            "model": folds["tags.model.kind"],
            "score": folds["metrics.test_macro_f1"].astype(float),
        }
    ).pivot_table(index="held out", columns="model", values="score", aggfunc="last")
    summary = pd.DataFrame({"mean": table.mean(), "std": table.std(ddof=1)}).T
    return pd.concat([table, summary]).round(3).rename_axis("held out").reset_index()


def seeds_table(runs: pd.DataFrame) -> pd.DataFrame:
    """Validation macro-F1 of every configuration that ran with several seeds.

    LOSO folds and verification re-runs are left out. If a seed ran twice (e.g. on
    two GPU types), the latest run counts.

    Args:
        runs: Output of :func:`fetch_runs`.

    Returns:
        One row per configuration: number of seeds, mean, minimum and maximum.
    """
    keep = (
        _column(runs, "tags.stage").isin(["baseline", "train"])
        & _column(runs, "tags.loso.held_out").isna()
        & _column(runs, "tags.verify_of").isna()
    )
    picked = runs.loc[keep]
    config = pd.DataFrame({"model": _column(picked, "tags.model.kind").astype(str)})
    is_baseline = _column(picked, "tags.stage") == "baseline"
    for key, label in PARAMS.items():
        values = _column(picked, f"params.{key}").fillna("").astype(str)
        # The full config is logged for every run; blank the settings its model does not use.
        if key.startswith("baseline."):
            values = values.where(is_baseline, "")
        elif key.startswith(("train.", "model.")):
            values = values.where(~is_baseline, "")
        config[label] = values
    config["score"] = _column(picked, "metrics.best_val_macro_f1").astype(float)
    settings = [c for c in config.columns if c not in ("seed", "score")]
    latest = config.drop_duplicates([*settings, "seed"], keep="last")
    table = (
        latest.groupby(settings, sort=False)["score"]
        .agg(seeds="count", mean="mean", min="min", max="max")
        .round(3)
        .reset_index()
    )
    return table.loc[table["seeds"] > 1].reset_index(drop=True)


def runs_frame(runs: pd.DataFrame) -> pd.DataFrame:
    """Every finished run with selected params, metrics and tags.

    Args:
        runs: Output of :func:`fetch_runs`.

    Returns:
        One row per run.
    """
    if runs.empty:
        return runs
    names = runs.set_index("run_id")["tags.mlflow.runName"].to_dict()
    table = pd.DataFrame(
        {
            "round": runs.get("tags.mlflow.parentRunId", pd.Series(dtype=str)).map(names).fillna("-"),
            "run": runs["tags.mlflow.runName"],
            "stage": runs.get("tags.stage", "-"),
            "model": runs.get("tags.model.kind", pd.Series(dtype=str)).fillna("-"),
        }
    )
    for key, label in PARAMS.items():
        table[label] = runs.get(f"params.{key}", pd.Series(dtype=str)).fillna("")
    for key, label in METRICS.items():
        table[label] = runs.get(f"metrics.{key}", pd.Series(dtype=float)).round(4)
    table["run_id"] = runs["run_id"].str[:8]
    # Sweep parents only group runs (their name is the "round" column), so they get no row.
    keep = table["stage"].isin(["baseline", "train", "loso"])
    return table.loc[keep].reset_index(drop=True)


def render(table: pd.DataFrame) -> str:
    """Render the table as Markdown (empty cells for missing values).

    Args:
        table: One of the result tables.

    Returns:
        Markdown text.
    """
    if table.empty:
        return "_No finished runs yet._"
    shown = table.astype(object).fillna("").astype(str).replace({"nan": "", "None": ""})
    header = "| " + " | ".join(shown.columns) + " |"
    rule = "|" + "|".join("---" for _ in shown.columns) + "|"
    rows = ["| " + " | ".join(r) + " |" for r in shown.itertuples(index=False)]
    return "\n".join([header, rule, *rows])


def fill_blocks(text: str, tables: dict[str, pd.DataFrame]) -> str:
    """Replace the content of each named block with its rendered table.

    Args:
        text: Page with ``<!-- <name>:start -->`` / ``<!-- <name>:end -->`` markers.
        tables: Block name to table.

    Returns:
        The updated page.

    Raises:
        ValueError: If the page lacks one of the blocks.
    """
    for name, table in tables.items():
        start, end = f"<!-- {name}:start -->", f"<!-- {name}:end -->"
        pattern = re.compile(re.escape(start) + r".*?" + re.escape(end), re.DOTALL)
        if not pattern.search(text):
            raise ValueError(f"no {start} ... {end} block")
        block = f"{start}\n{render(table)}\n{end}"
        text = pattern.sub(lambda _, block=block: block, text)
    return text


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("docs/results.md"))
    args = parser.parse_args()
    runs = fetch_runs()
    tables = {"runs-table": runs_frame(runs)}
    if not runs.empty:
        tables |= {
            "final-table": final_table(runs),
            "per-class-table": per_class_table(runs),
            "loso-table": loso_table(runs),
            "seeds-table": seeds_table(runs),
        }
    page = fill_blocks(args.out.read_text(encoding="utf-8"), tables)
    args.out.write_text(page, encoding="utf-8", newline="\n")
    print(f"updated {args.out}")


if __name__ == "__main__":
    main()
