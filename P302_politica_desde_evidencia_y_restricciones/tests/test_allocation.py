from pathlib import Path
import json
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]


def test_contract_matches_optimal_feasible_alternative():
    table=pd.read_csv(ROOT/"submission/policy_assessment.csv")
    selected=pd.read_csv(ROOT/"submission/policy_recommendation.csv")
    contract=json.loads((ROOT/"submission/policy_contract.json").read_text(encoding="utf-8"))
    assert len(selected)==1 and selected.feasible.all()
    assert selected.expected_value.iloc[0]==table.loc[table.feasible,"expected_value"].max()
    assert sum(contract["allocation"].values())==contract["total_slots"]
    assert min(contract["allocation"].values())>=contract["min_slots_per_grade"]
    assert contract["policy_id"]==selected.policy_id.iloc[0]
