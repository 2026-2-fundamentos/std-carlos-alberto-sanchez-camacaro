import runpy
from pathlib import Path
import pandas as pd
import pytest

ROOT=Path(__file__).resolve().parents[1]
MODULE=runpy.run_path(str(ROOT/"src/main.py"))


@pytest.mark.parametrize("filename,expected_error",[
    ("invalid_date.csv","valid_dates"),
    ("invalid_duplicate_key.csv","unique_key"),
    ("invalid_negative_production.csv","nonnegative_production"),
    ("invalid_schema.csv","schema"),
])
def test_bad_inputs_fail_expected_check(filename,expected_error):
    result=MODULE["validate"](pd.read_csv(ROOT/"data"/filename))
    assert not result["valid"] and expected_error in result["errors"]


def test_real_export_passes():
    assert MODULE["validate"](pd.read_csv(ROOT/"data/machine_throughput_export.csv"))["valid"]


@pytest.mark.parametrize("bad",[float("inf"),float("nan"),1.5])
def test_nonfinite_or_fractional_production_is_rejected(bad):
    data=pd.read_csv(ROOT/"data/invalid_negative_production.csv")
    data.loc[0,"daily_units_produced"]=bad
    assert not MODULE["validate"](data)["valid"]
