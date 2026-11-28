"""Agregacion de produccion con validaciones y pruebas unittest."""
from pathlib import Path
import pandas as pd

ACTIVITY=Path(__file__).resolve().parents[1]


def factory_totals(operations):
    required=["factory_id","machine_id","daily_units_produced"]
    if not set(required)<=set(operations):
        raise ValueError("Faltan columnas de operaciones.")
    if operations[required].isna().any().any() or operations.duplicated(["factory_id","machine_id"]).any():
        raise ValueError("Claves duplicadas o valores ausentes.")
    data=operations[required].copy()
    data["daily_units_produced"]=pd.to_numeric(data.daily_units_produced,errors="raise")
    if data.daily_units_produced.lt(0).any():
        raise ValueError("Produccion negativa.")
    return data.groupby("factory_id",as_index=False,sort=True).daily_units_produced.sum()


def main():
    operations=pd.read_csv(ACTIVITY/"data/daily_operations.csv")
    result=factory_totals(operations)
    out=ACTIVITY/"submission"
    out.mkdir(parents=True,exist_ok=True)
    result.to_csv(out/"factory_totals.csv",index=False)
    print(result.to_string(index=False))
    return result


if __name__=="__main__":
    main()
