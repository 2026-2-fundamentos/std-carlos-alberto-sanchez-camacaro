"""Retencion mensual por cohorte y mapa con periodos no observados vacios."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ACTIVITY = Path(__file__).resolve().parents[1]


def build_cohort_analysis() -> pd.DataFrame:
    sales = pd.read_csv(ACTIVITY / "data/sales.csv.gz", usecols=["CustomerID", "OrderDate"])
    sales["month"] = pd.to_datetime(sales.OrderDate, errors="raise").dt.to_period("M")
    sales["cohort"] = sales.groupby("CustomerID").month.transform("min")
    sales["period_index"] = ((sales.month.dt.year - sales.cohort.dt.year) * 12
                              + sales.month.dt.month - sales.cohort.dt.month)
    result = sales.groupby(["cohort", "period_index"], as_index=False).CustomerID.nunique()
    result = result.rename(columns={"CustomerID": "active_customers"})
    sizes = result.loc[result.period_index.eq(0)].set_index("cohort").active_customers
    result["cohort_size"] = result.cohort.map(sizes)
    result["retention_rate"] = result.active_customers / result.cohort_size
    result = result.rename(columns={"cohort": "cohort_month"})
    result["cohort_month"] = result.cohort_month.astype(str)
    result = result.sort_values(["cohort_month", "period_index"]).reset_index(drop=True)
    output = ACTIVITY / "submission"
    output.mkdir(parents=True, exist_ok=True)
    result.to_csv(output / "cohort_retention.csv", index=False)

    grid = result.pivot(index="cohort_month", columns="period_index", values="retention_rate")
    values = np.ma.masked_invalid(grid.to_numpy())
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = plt.get_cmap("Blues").copy()
    colors.set_bad("white")
    image = ax.imshow(values, vmin=0, vmax=1, cmap=colors, aspect="auto")
    ax.set(xticks=range(len(grid.columns)), xticklabels=grid.columns,
           yticks=range(len(grid.index)), yticklabels=grid.index,
           xlabel="Meses desde primera compra", ylabel="Cohorte", title="Retencion mensual de clientes")
    for (row, column), value in np.ndenumerate(grid.to_numpy()):
        if np.isfinite(value):
            ax.text(column, row, f"{value:.0%}", ha="center", va="center",
                    color="white" if value > 0.6 else "black")
    fig.colorbar(image, ax=ax, label="Proporcion retenida")
    fig.tight_layout()
    fig.savefig(output / "cohort_retention_heatmap.png", dpi=150)
    plt.close(fig)
    return result
