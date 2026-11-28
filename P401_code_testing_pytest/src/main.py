"""Totales de conductores certificados, con validacion de registros."""
from pathlib import Path
import pandas as pd

ACTIVITY=Path(__file__).resolve().parents[1]
MEASURES=["hours-logged","miles-logged"]


def certified_driver_totals(drivers,timesheet):
    if not {"driverId","name","certified"}<=set(drivers) or not {"driverId","week",*MEASURES}<=set(timesheet):
        raise ValueError("Columnas requeridas ausentes.")
    if drivers.driverId.isna().any() or drivers.driverId.duplicated().any():
        raise ValueError("IDs de conductor invalidos.")
    if timesheet[["driverId","week",*MEASURES]].isna().any().any() or timesheet.duplicated(["driverId","week"]).any():
        raise ValueError("Registros semanales invalidos.")
    if not timesheet.driverId.isin(drivers.driverId).all():
        raise ValueError("Conductor desconocido.")
    if (timesheet[MEASURES]<0).any().any():
        raise ValueError("Medidas negativas.")
    totals=timesheet.groupby("driverId",as_index=False)[MEASURES].sum()
    certified=drivers.loc[drivers.certified.eq("Y"),["driverId","name"]]
    return certified.merge(totals,on="driverId",validate="one_to_one").sort_values("driverId").reset_index(drop=True)


def main():
    result=certified_driver_totals(pd.read_csv(ACTIVITY/"data/drivers.csv"),
                                   pd.read_csv(ACTIVITY/"data/timesheet.csv"))
    out=ACTIVITY/"submission"
    out.mkdir(parents=True,exist_ok=True)
    result.to_csv(out/"certified_driver_totals.csv",index=False)
    print(f"{len(result)} conductores certificados; sin SSN ni direcciones")
    return result


if __name__=="__main__":
    main()
