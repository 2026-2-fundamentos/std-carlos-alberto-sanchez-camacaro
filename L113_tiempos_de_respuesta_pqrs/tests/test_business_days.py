"""Casos limite del conteo de dias y solicitudes pendientes."""
import runpy
from pathlib import Path
import pandas as pd

MODULE = runpy.run_path(str(Path(__file__).resolve().parents[1] / "src/pregunta_01.py"))


def test_weekends_same_day_and_pending():
    data = pd.DataFrame({
        "in_date": ["2026-12-04", "2026-12-05", "2026-12-07", "2026-12-07"],
        "out_date": ["2026-12-07", "2026-12-07", "2026-12-07", None],
    })
    result = MODULE["add_response_times"](data)
    assert result.business_days.iloc[:3].tolist() == [1, 1, 0]
    assert pd.isna(result.business_days.iloc[3])
    assert result.on_time.tolist() == [True, True, True, False]
    assert result.pending.sum() == 1
