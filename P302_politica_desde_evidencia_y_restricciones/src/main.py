"""Compara asignaciones hipoteticas de cupos bajo restricciones."""
import json
from pathlib import Path
import pandas as pd

ACTIVITY=Path(__file__).resolve().parents[1]


def assess(options):
    result=options.copy()
    slots=[f"grade_{i}_slots" for i in range(1,4)]
    result["allocated_slots"]=result[slots].sum(axis=1)
    result["expected_value"]=sum(result[f"grade_{i}_slots"]*result[f"value_grade_{i}"] for i in range(1,4))
    result["feasible"]=result.allocated_slots.eq(result.total_slots)&result[slots].ge(result.min_slots_per_grade,axis=0).all(axis=1)
    return result


def main():
    source=json.loads((ACTIVITY/"data/source.json").read_text(encoding="utf-8"))
    result=assess(pd.read_csv(ACTIVITY/"data/policy_options.csv"))
    feasible=result[result.feasible].sort_values(["expected_value","policy_id"],ascending=[False,True])
    if feasible.empty:
        raise ValueError("No hay asignacion factible.")
    best=feasible.iloc[0]
    result["recommended"]=result.policy_id.eq(best.policy_id)
    contract={
        "policy_id":best.policy_id,"decision_owner":"Coordinacion academica",
        "decision_cadence":"Antes de asignar los cupos del periodo",
        "execution_mode":"Revision humana",
        "objective":"Mayor valor hipotetico entre alternativas con piso por grado",
        "total_slots":int(best.total_slots),"min_slots_per_grade":int(best.min_slots_per_grade),
        "allocation":{str(i):int(best[f"grade_{i}_slots"]) for i in range(1,4)},
        "exception_rule":"Suspender y recalcular si cambia capacidad o el piso",
        "review_trigger":"Nuevas estimaciones, capacidad o resultados de implementacion",
        "outcome_metric":"Cupos ejecutados y resultados educativos por grado",
        "evidence_status":source["data_status"],
        "limitation":"No estima efectos reales de Project STAR; usa parametros hipoteticos del taller",
    }
    out=ACTIVITY/"submission"
    out.mkdir(parents=True,exist_ok=True)
    result.to_csv(out/"policy_assessment.csv",index=False)
    result[result.recommended].to_csv(out/"policy_recommendation.csv",index=False)
    (out/"policy_contract.json").write_text(json.dumps(contract,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(f"{best.policy_id}: valor hipotetico {best.expected_value}")
    return result


if __name__=="__main__":
    main()
