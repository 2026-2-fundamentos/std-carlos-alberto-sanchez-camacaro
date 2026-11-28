from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]


def test_aggregates_reconcile():
    raw=pd.read_csv(ROOT/"data/risk_predictions.csv")
    table=pd.read_csv(ROOT/"submission/threshold_tradeoff.csv")
    assert (table[["tp","fp","fn","tn"]].sum(axis=1)==len(raw)).all()
    assert table.selected.is_monotonic_decreasing
    assert table.selected.iloc[0]==len(raw)
    cal=pd.read_csv(ROOT/"submission/calibration_summary.csv")
    assert cal["count"].sum()==len(raw)
    np.testing.assert_allclose((cal.observed_rate*cal["count"]).sum(),raw.observed_default.sum())
    groups=pd.read_csv(ROOT/"submission/group_review.csv")
    assert groups["count"].sum()==len(raw)
    assert "application_id" not in table and "application_id" not in groups
