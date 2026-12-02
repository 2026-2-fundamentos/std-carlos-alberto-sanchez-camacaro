"""Resume tiempos de PQRS incluyendo pendientes y dias habiles sin festivos."""
from pathlib import Path
import numpy as np
import pandas as pd

ACTIVITY = Path(__file__).resolve().parents[1]
WEEK = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def add_response_times(data):
    result = data.copy()
    result["in_date"] = pd.to_datetime(result.in_date, format="%Y-%m-%d", errors="raise")
    result["out_date"] = pd.to_datetime(result.out_date, format="%Y-%m-%d", errors="raise")
    result["answered"] = result.out_date.notna()
    result["pending"] = ~result.answered
    if (result.out_date.dropna() < result.loc[result.answered, "in_date"]).any():
        raise ValueError("Respuesta anterior a la entrada.")
    result["calendar_days"] = (result.out_date - result.in_date).dt.days
    result["business_days"] = np.nan
    answered = result.answered
    # busday_count excluye el extremo derecho: sumar un dia a ambos extremos
    # permite excluir la entrada e incluir la respuesta.
    start = (result.loc[answered, "in_date"] + pd.Timedelta(days=1)).to_numpy(dtype="datetime64[D]")
    end = (result.loc[answered, "out_date"] + pd.Timedelta(days=1)).to_numpy(dtype="datetime64[D]")
    result.loc[answered, "business_days"] = np.busday_count(start, end)
    result["on_time"] = result.answered & result.business_days.le(15)
    result["year"] = result.in_date.dt.year
    return result


def pregunta_01() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    channels = []
    for channel in ["letter", "web"]:
        data = pd.read_csv(ACTIVITY / f"data/historical_requests_{channel}.csv.gz")
        # Mantener solicitudes sin ID; deduplicar todas las columnas originales.
        channels.append(data.drop_duplicates().assign(channel=channel))
    data = add_response_times(pd.concat(channels, ignore_index=True))
    channel_summary = data.groupby("channel", as_index=False, sort=True).agg(
        requests=("channel", "size"), answered=("answered", "sum"), pending=("pending", "sum"),
        median_business_days=("business_days", "median"), on_time_rate=("on_time", "mean"),
    )
    yearly = data.groupby(["year", "channel"], as_index=False, sort=True).agg(
        requests=("channel", "size"), pending=("pending", "sum"), on_time_rate=("on_time", "mean"),
    )
    entry = data.groupby("day_name").agg(
        requests=("channel", "size"), median_calendar_days=("calendar_days", "median"),
        median_business_days=("business_days", "median"),
    ).reindex(WEEK).reset_index()
    output = ACTIVITY / "submission"
    output.mkdir(parents=True, exist_ok=True)
    for name, table in [("channel_summary", channel_summary), ("yearly_summary", yearly), ("entry_day_summary", entry)]:
        table.to_csv(output / f"{name}.csv", index=False)
    return channel_summary, yearly, entry
