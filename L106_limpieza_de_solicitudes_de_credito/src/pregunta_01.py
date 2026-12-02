"""Normaliza solicitudes conservando faltantes validos de comuna."""
from pathlib import Path
import pandas as pd

ACTIVITY = Path(__file__).resolve().parents[1]
COLUMNS = ["sexo", "tipo_de_emprendimiento", "idea_negocio", "barrio", "estrato",
           "comuna_ciudadano", "fecha_de_beneficio", "monto_del_credito", "línea_credito"]


def clean_applications(raw):
    data = raw[COLUMNS].copy()
    for col in ["sexo", "tipo_de_emprendimiento", "idea_negocio", "barrio", "línea_credito"]:
        data[col] = (data[col].astype("string").str.lower()
                     .str.replace(r"[-_]", " ", regex=True)
                     .str.replace(r"\s+", " ", regex=True).str.strip().replace("", pd.NA))
    data["estrato"] = pd.to_numeric(data.estrato, errors="coerce").astype("Int64")
    money = (data.monto_del_credito.astype("string").str.replace(r"[\s\$,]", "", regex=True)
             .str.replace(r"\.00$", "", regex=True).str.replace(".", "", regex=False))
    data["monto_del_credito"] = pd.to_numeric(money, errors="coerce").astype("Int64")
    dates = pd.Series(pd.NaT, index=data.index, dtype="datetime64[ns]")
    for fmt in ("%d/%m/%Y", "%Y/%m/%d", "%Y-%m-%d"):
        dates = dates.fillna(pd.to_datetime(data.fecha_de_beneficio, format=fmt, errors="coerce"))
    data["fecha_de_beneficio"] = dates.dt.strftime("%Y-%m-%d")
    data = data.dropna(subset=[c for c in COLUMNS if c != "comuna_ciudadano"])
    return data.drop_duplicates(ignore_index=True)


def pregunta_01():
    raw = pd.read_csv(ACTIVITY / "data/solicitudes_de_credito.csv.gz", sep=";")
    result = clean_applications(raw)
    output = ACTIVITY / "submission"
    output.mkdir(parents=True, exist_ok=True)
    result.to_csv(output / "solicitudes_de_credito.csv", sep=";", index=False)
