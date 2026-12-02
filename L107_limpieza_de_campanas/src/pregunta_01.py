"""Integra los archivos comprimidos y separa las tablas de campana."""
import calendar
from pathlib import Path
import pandas as pd

ACTIVITY = Path(__file__).resolve().parents[1]


def clean_campaign_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    files = sorted((ACTIVITY / "data").glob("bank-marketing-campaing-*.csv.gz"))
    if not files:
        raise FileNotFoundError("No se encontraron archivos de campana.")
    raw = pd.concat([pd.read_csv(file) for file in files], ignore_index=True)
    raw = raw.sort_values("client_id").reset_index(drop=True)
    if raw.client_id.isna().any() or not raw.client_id.is_unique:
        raise ValueError("Identificadores de cliente ausentes o repetidos.")
    client = raw[["client_id", "age", "job", "marital", "education", "credit_default", "mortgage"]].copy()
    client["job"] = client.job.str.replace(".", "", regex=False).str.replace("-", "_", regex=False)
    client["education"] = client.education.str.replace(".", "_", regex=False).replace("unknown", pd.NA)
    for col in ["credit_default", "mortgage"]:
        client[col] = client[col].eq("yes").astype(int)
    campaign = raw[["client_id", "number_contacts", "contact_duration", "previous_campaign_contacts", "previous_outcome", "campaign_outcome"]].copy()
    campaign["previous_outcome"] = campaign.previous_outcome.eq("success").astype(int)
    campaign["campaign_outcome"] = campaign.campaign_outcome.eq("yes").astype(int)
    months = {name.lower(): number for number, name in enumerate(calendar.month_abbr) if number}
    campaign["last_contact_date"] = pd.to_datetime(
        {"year": 2022, "month": raw.month.map(months), "day": raw.day}, errors="raise"
    ).dt.strftime("%Y-%m-%d")
    economics = raw[["client_id", "cons_price_idx", "euribor_three_months"]].copy()
    output = ACTIVITY / "submission"
    output.mkdir(parents=True, exist_ok=True)
    for name, table in [("client", client), ("campaign", campaign), ("economics", economics)]:
        table.to_csv(output / f"{name}.csv", index=False)
    return client, campaign, economics
