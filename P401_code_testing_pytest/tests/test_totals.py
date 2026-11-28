import runpy
from pathlib import Path
import pandas as pd
import pytest

MODULE=runpy.run_path(str(Path(__file__).resolve().parents[1]/"src/main.py"))


@pytest.fixture
def tables():
    return (
        pd.DataFrame({"driverId":[1,2],"name":["A","B"],"certified":["Y","N"]}),
        pd.DataFrame({"driverId":[1,1,2],"week":[1,2,1],"hours-logged":[2,3,9],"miles-logged":[20,30,90]}),
    )


def test_certified_only_and_correct_totals(tables):
    drivers,timesheet=tables
    result=MODULE["certified_driver_totals"](drivers,timesheet)
    assert result.to_dict("records")==[{"driverId":1,"name":"A","hours-logged":5,"miles-logged":50}]
    assert timesheet["hours-logged"].tolist()==[2,3,9]


@pytest.mark.parametrize("problem",["negative","unknown","duplicate"])
def test_invalid_timesheets_are_rejected(tables,problem):
    drivers,timesheet=tables
    if problem=="negative":
        timesheet.loc[0,"hours-logged"]=-1
    elif problem=="unknown":
        timesheet.loc[0,"driverId"]=99
    else:
        timesheet=pd.concat([timesheet,timesheet.iloc[:1]])
    with pytest.raises(ValueError):
        MODULE["certified_driver_totals"](drivers,timesheet)
