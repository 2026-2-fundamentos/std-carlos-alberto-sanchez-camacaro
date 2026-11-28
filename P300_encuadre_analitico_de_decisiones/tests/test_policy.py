from pathlib import Path
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]


def test_recommendation_is_best_feasible_option():
    result=pd.read_csv(ROOT/"submission/decision_brief.csv")
    chosen=result[result.recommended]
    assert len(chosen)==1 and chosen.feasible.all()
    assert chosen.expected_net_value.iloc[0]==result.loc[result.feasible,"expected_net_value"].max()
    assert not result.loc[result.contacts>result.capacity_limit,"recommended"].any()
