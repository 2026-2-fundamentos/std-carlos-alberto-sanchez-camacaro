"""Resume rentabilidad, descuentos y concentracion de perdidas."""
from pathlib import Path
import numpy as np
import pandas as pd

ACTIVITY = Path(__file__).resolve().parents[1]


def summarize(data):
    sales = float(data.Sales.sum())
    profit = float(data.Profit.sum())
    return {
        "lines": len(data), "sales": sales, "profit": profit,
        "profit_margin": profit / sales if sales else np.nan,
        "loss_line_rate": float(data.Profit.lt(0).mean()),
        "lost_profit": float(-data.loc[data.Profit.lt(0), "Profit"].sum()),
    }


def pregunta_01() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    data = pd.read_csv(ACTIVITY / "data/superstore_orders.csv.gz", sep=";", decimal=",", encoding="utf-8-sig")
    values = summarize(data)
    summary = pd.DataFrame([{
        "lines": values["lines"], "orders": data["Order ID"].nunique(),
        "sales": values["sales"], "profit": values["profit"],
        "profit_margin": values["profit_margin"],
        "loss_lines": int(data.Profit.lt(0).sum()),
        "loss_line_rate": values["loss_line_rate"], "lost_profit": values["lost_profit"],
    }])
    bands = ["0%", "1%-5%", "6%-10%", "más de 10%"]
    data["discount_band"] = np.select(
        [data.Discount.eq(0), data.Discount.le(0.05), data.Discount.le(0.10)],
        bands[:3], default=bands[3],
    )
    discounts = pd.DataFrame([
        {"discount_band": band, **summarize(data[data.discount_band.eq(band)])}
        for band in bands
    ])
    segments = []
    keys = ["Customer Segment", "Product Category"]
    for names, group in data.groupby(keys, sort=True):
        if len(group) >= 100:
            metrics = summarize(group)
            metrics.pop("loss_line_rate")
            segments.append(dict(zip(keys, names)) | metrics)
    priorities = (pd.DataFrame(segments).sort_values(
        ["lost_profit", *keys], ascending=[False, True, True]).head(5).reset_index(drop=True))
    output = ACTIVITY / "submission"
    output.mkdir(parents=True, exist_ok=True)
    for name, table in [
        ("profitability_summary", summary), ("discount_summary", discounts),
        ("priority_segments", priorities),
    ]:
        table.to_csv(output / f"{name}.csv", index=False)
    return summary, discounts, priorities
