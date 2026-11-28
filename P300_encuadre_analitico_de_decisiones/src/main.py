"""Compara politicas de contacto bajo restricciones explicitas."""
from pathlib import Path
import pandas as pd

ACTIVITY=Path(__file__).resolve().parents[1]


def assess(options):
    result=options.copy()
    result["expected_conversions"]=result.contacts*result.expected_conversion
    result["expected_net_value"]=result.expected_conversions*result.net_value_per_conversion-result.contacts*result.contact_cost
    result["feasible"]=(result.contacts<=result.capacity_limit)&(result.high_contact_share<=result.max_high_contact_share)
    return result


def main():
    options=assess(pd.read_csv(ACTIVITY/"data/policy_options.csv"))
    eligible=options[options.feasible].sort_values(["expected_net_value","policy_id"],ascending=[False,True])
    if eligible.empty:
        raise ValueError("No hay alternativas factibles.")
    best=eligible.iloc[0]
    options["recommended"]=options.policy_id.eq(best.policy_id)
    contract=pd.DataFrame([{
        "policy_id":best.policy_id,"decision_owner":"Responsable de campana",
        "decision_cadence":"Antes de cada campana",
        "execution_mode":"Aprobacion humana y ejecucion por lotes",
        "objective":"Maximizar valor neto esperado sujeto a capacidad y exposicion",
        "capacity_constraint":f"contacts <= {best.capacity_limit}",
        "exposure_safeguard":f"high_contact_share <= {best.max_high_contact_share}",
        "exception_rule":"No ejecutar si se exceden limites; volver a politica sin contacto",
        "review_trigger":"Revisar al cambiar costes, capacidad, conversion o exposicion",
        "outcome_metric":"Conversion observada y valor neto; controlar exposicion y bajas",
    }])
    out=ACTIVITY/"submission"
    out.mkdir(parents=True,exist_ok=True)
    options.to_csv(out/"decision_brief.csv",index=False)
    contract.to_csv(out/"policy_contract.csv",index=False)
    print(f"Politica {best.policy_id}; valor esperado {best.expected_net_value:.2f}")
    return options


if __name__=="__main__":
    main()
