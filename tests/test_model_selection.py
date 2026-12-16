import pandas as pd
import polars as pl
import pytest

from utilsforecast.model_selection import ParetoFrontier


def _perf(engine):
    df = pd.DataFrame(
        {
            "metric": ["mae", "rmse"],
            "model1": [1.0, 1.0],
            "model2": [2.0, 2.0],  # dominated by model1
            "model3": [0.5, 3.0],
        }
    )
    return pl.from_pandas(df) if engine == "polars" else df


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_find_non_dominated_model_subset_drops_other_models(engine):
    df = _perf(engine)
    res = ParetoFrontier.find_non_dominated(df, model_subset=["model1", "model3"])
    assert isinstance(res, type(df))
    # model2 wasn't compared and is dominated, it isn't on the frontier
    assert list(res.columns) == ["metric", "model1", "model3"]
    assert list(res["metric"]) == ["mae", "rmse"]


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_find_non_dominated_model_subset_drops_dominated_subset_model(engine):
    df = _perf(engine)
    res = ParetoFrontier.find_non_dominated(df, model_subset=["model1", "model2"])
    assert list(res.columns) == ["metric", "model1"]


def test_find_non_dominated_model_subset_keeps_id_columns():
    df = _perf("pandas").assign(series=["a", "a"], cutoff=[1, 1])
    res = ParetoFrontier.find_non_dominated(
        df, model_subset=["model3"], id_col="series"
    )
    assert list(res.columns) == ["metric", "model3", "series", "cutoff"]


def test_find_non_dominated_without_subset_unchanged():
    res = ParetoFrontier.find_non_dominated(_perf("pandas"))
    assert list(res.columns) == ["metric", "model1", "model3"]
