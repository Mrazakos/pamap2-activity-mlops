"""The generated result tables of ``scripts/export_runs.py`` (synthetic run table)."""

from __future__ import annotations

import pandas as pd
import pytest

from scripts.export_runs import fill_blocks, final_table, loso_table, per_class_table, seeds_table


def _run(run_id: str, seed: int, val: float, **extra: object) -> dict[str, object]:
    """One row as ``mlflow.search_runs`` returns it."""
    return {
        "run_id": run_id,
        "tags.stage": "train",
        "tags.model.kind": "cnn",
        "params.seed": str(seed),
        "params.train.lr": "0.0003",
        "metrics.best_val_macro_f1": val,
    } | extra


@pytest.fixture
def runs() -> pd.DataFrame:
    """Two seeds (one of them run twice), a final model, its re-run and two LOSO folds."""
    test = {"tags.test.evaluated": "true", "metrics.test_macro_f1": 0.5, "metrics.test_f1_lying": 0.7}
    fold = {"tags.mlflow.parentRunId": "p", "params.train.lr": "0.1"}
    return pd.DataFrame(
        [
            _run("a", 1, 0.2),
            _run("b", 1, 0.6),
            _run("final", 42, 0.8, **test),
            _run("rerun", 42, 0.1, **test, **{"tags.verify_of": "final"}),
            _run("f1", 42, 0.9, **test, **fold, **{"tags.loso.held_out": "101"}),
            _run(
                "f2",
                42,
                0.9,
                **(test | {"metrics.test_macro_f1": 0.9}),
                **fold,
                **{"tags.loso.held_out": "102"},
            ),
        ]
    )


def test_final_tables_skip_reruns_and_folds(runs: pd.DataFrame) -> None:
    assert final_table(runs)["run_id"].tolist() == ["final"]
    per_class = per_class_table(runs).set_index("activity")["cnn"]
    assert per_class.to_dict() == {"lying": 0.7}  # activities without a score get no row


def test_seeds_table_uses_latest_run_per_seed(runs: pd.DataFrame) -> None:
    table = seeds_table(runs)
    assert len(table) == 1
    assert table.loc[0, ["seeds", "mean", "min", "max"]].tolist() == [2, 0.7, 0.6, 0.8]


def test_loso_table_reports_folds_mean_and_std(runs: pd.DataFrame) -> None:
    table = loso_table(runs).set_index("held out")["cnn"]
    assert table.to_dict() == {"101": 0.5, "102": 0.9, "mean": 0.7, "std": 0.283}


def test_fill_blocks_replaces_only_the_named_block() -> None:
    page = "x\n<!-- t:start -->\nold\n<!-- t:end -->\ny"
    filled = fill_blocks(page, {"t": pd.DataFrame({"a": [1]})})
    assert "old" not in filled
    assert "| 1 |" in filled
    with pytest.raises(ValueError, match="no <!-- missing:start -->"):
        fill_blocks(page, {"missing": pd.DataFrame()})
