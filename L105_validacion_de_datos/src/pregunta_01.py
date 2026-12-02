"""Diagnostica datos sin alterar las celdas originales."""
import json
from pathlib import Path
import pandas as pd

ACTIVITY = Path(__file__).resolve().parents[1]
REQUIRED = ["supplier_id", "supplier", "country", "city", "purchase_date",
            "amount", "discount", "weight", "units", "unit_price", "contact_email"]


def main():
    data = pd.read_csv(ACTIVITY / "data/ventas.csv.gz", dtype=str, keep_default_na=False)
    data.columns = ["_".join(c.replace("\ufeff", "").strip().lower().split()) for c in data]
    missing = data.apply(lambda column: column.isin(["", "N/A"]))
    units = pd.to_numeric(data.units.mask(missing.units), errors="coerce")
    report = {
        "row_count": len(data), "column_count": len(data.columns),
        "missing_required_columns": sorted(set(REQUIRED) - set(data)),
        "unexpected_columns": sorted(set(data) - set(REQUIRED)),
        "duplicate_row_count": int(data.duplicated().sum()),
        "duplicate_supplier_id_row_count": int(data.supplier_id.duplicated(keep=False).sum()),
        "missing_value_count_by_column": {col: int(missing[col].sum()) for col in data},
        "invalid_email_count": int((~data.contact_email.str.fullmatch(r"[^\s@]+@[^\s@]+\.[^\s@]+")).sum()),
        "invalid_unit_count": int((units.notna() & ((units <= 0) | (units % 1 != 0))).sum()),
        "country_values": sorted(data.country.unique().tolist()),
    }
    output = ACTIVITY / "submission"
    output.mkdir(parents=True, exist_ok=True)
    (output / "data_quality_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    return report
