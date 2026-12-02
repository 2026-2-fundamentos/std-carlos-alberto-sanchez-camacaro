"""Compara tasas crudas con demoras esperadas segun mezcla de horarios."""
from pathlib import Path
import pandas as pd

ACTIVITY = Path(__file__).resolve().parents[1]
COUNTS = ["operated_flights", "delayed_departure_15_flights"]
HOUR = "scheduled_departure_hour"


def pregunta_01() -> tuple[pd.DataFrame, pd.DataFrame]:
    raw = pd.read_csv(ACTIVITY / "data/flights_by_carrier_day_hour.csv.gz")
    hourly = raw.groupby(HOUR, as_index=False, sort=True)[COUNTS].sum()
    hourly[COUNTS] = hourly[COUNTS].astype("int64")
    hourly["delay_rate"] = hourly.delayed_departure_15_flights / hourly.operated_flights
    by_hour = raw.groupby(["reporting_airline", HOUR], as_index=False)[COUNTS].sum()
    by_hour = by_hour.merge(hourly[[HOUR, "delay_rate"]], on=HOUR, validate="many_to_one")
    by_hour["expected_delayed_flights"] = by_hour.operated_flights * by_hour.delay_rate
    carriers = by_hour.groupby("reporting_airline", as_index=False)[COUNTS + ["expected_delayed_flights"]].sum()
    carriers = carriers.loc[carriers.operated_flights.ge(100000)].copy()
    carriers[COUNTS] = carriers[COUNTS].astype("int64")
    carriers["delay_rate"] = carriers.delayed_departure_15_flights / carriers.operated_flights
    carriers["observed_to_expected_ratio"] = carriers.delayed_departure_15_flights / carriers.expected_delayed_flights
    carriers["crude_rank"] = carriers.delay_rate.rank(ascending=False, method="min").astype(int)
    carriers["adjusted_rank"] = carriers.observed_to_expected_ratio.rank(ascending=False, method="min").astype(int)
    carriers = carriers[[
        "reporting_airline", *COUNTS, "delay_rate", "expected_delayed_flights",
        "observed_to_expected_ratio", "crude_rank", "adjusted_rank",
    ]].sort_values(["adjusted_rank", "reporting_airline"]).reset_index(drop=True)
    output = ACTIVITY / "submission"
    output.mkdir(parents=True, exist_ok=True)
    hourly.to_csv(output / "hourly_delay_rates.csv", index=False)
    carriers.to_csv(output / "carrier_adjusted_delays.csv", index=False)
    return hourly, carriers
