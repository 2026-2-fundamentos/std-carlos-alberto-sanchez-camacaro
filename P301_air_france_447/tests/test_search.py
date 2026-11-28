import runpy
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]


def test_budget_and_bayesian_update():
    module=runpy.run_path(str(ROOT/"src/main.py"))
    cells=pd.read_csv(ROOT/"data/search_cells.csv")
    rounds=pd.read_csv(ROOT/"data/search_rounds.csv")
    plan,comparison=module["plan_search"](cells,rounds)
    for _,r in rounds.iterrows():
        chosen=plan[plan.round_id.eq(r.round_id)]
        assert len(chosen)==r.budget_units and chosen.cell_id.is_unique
    first=plan[plan.round_id.eq(rounds.round_id.iloc[0])]
    posterior=cells.set_index("cell_id").prior_probability.copy()
    posterior.loc[first.cell_id]*=1-cells.set_index("cell_id").loc[first.cell_id,"detection_probability"]
    posterior/=posterior.sum()
    second=plan[plan.round_id.eq(rounds.round_id.iloc[1])]
    np.testing.assert_allclose(second.prior_or_posterior,posterior.loc[second.cell_id])
    for _,group in comparison.groupby("round_id"):
        assert group.loc[group.strategy.eq("probability_times_detection"),"detection_probability"].iloc[0]>=group.detection_probability.max()-1e-12
