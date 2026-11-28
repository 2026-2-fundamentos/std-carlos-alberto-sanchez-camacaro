"""Validacion explicita de esquema, claves, fechas y produccion."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

ACTIVITY=Path(__file__).resolve().parents[1]
COLUMNS=["factory_id","machine_id","daily_units_produced","factory_date"]


def validate(data):
    checks={"schema":data.columns.tolist()==COLUMNS}
    if not checks["schema"]:
        return {"valid":False,"row_count":len(data),"checks":checks,"errors":["schema"]}
    checks["nonempty"]=not data.empty
    checks["not_null"]=bool(data.notna().all().all())
    values=data[COLUMNS[:3]].apply(pd.to_numeric,errors="coerce")
    checks["numeric_finite"]=bool(np.isfinite(values.to_numpy(dtype=float)).all())
    checks["integer_values"]=bool(values.notna().all().all() and values.mod(1).eq(0).all().all())
    checks["positive_ids"]=bool(values[["factory_id","machine_id"]].gt(0).all().all())
    checks["nonnegative_production"]=bool(values.daily_units_produced.ge(0).all())
    dates=pd.to_datetime(data.factory_date,format="%Y-%m-%d",errors="coerce")
    checks["valid_dates"]=bool(dates.notna().all() and data.factory_date.astype(str).str.fullmatch(r"\d{4}-\d{2}-\d{2}").all())
    # Claves canonicas: "01" y 1 representan la misma fabrica.
    keys=values[["factory_id","machine_id"]].assign(factory_date=dates)
    checks["unique_key"]=not keys.duplicated().any()
    return {"valid":all(checks.values()),"row_count":len(data),"checks":checks,
            "errors":[name for name,passed in checks.items() if not passed]}


def main():
    report={}
    for file in sorted((ACTIVITY/"data").glob("*.csv")):
        report[file.name]=validate(pd.read_csv(file))
    if not report["machine_throughput_export.csv"]["valid"]:
        raise ValueError("La fuente principal no supero la validacion.")
    for name,result in report.items():
        if name.startswith("invalid_") and result["valid"]:
            raise AssertionError(f"El control no detecto {name}")
    out=ACTIVITY/"submission"
    out.mkdir(parents=True,exist_ok=True)
    (out/"validation_report.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print({name:result["valid"] for name,result in report.items()})
    return report


if __name__=="__main__":
    main()
