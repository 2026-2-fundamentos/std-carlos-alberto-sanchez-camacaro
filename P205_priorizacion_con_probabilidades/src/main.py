"""Auditoria agregada de probabilidades; no ejecuta decisiones crediticias."""
from pathlib import Path
import numpy as np
import pandas as pd

ACTIVITY=Path(__file__).resolve().parents[1]


def threshold_metrics(data,threshold):
    actual=data.observed_default.eq(1)
    selected=data.default_probability.ge(threshold)
    tp=int((selected&actual).sum())
    fp=int((selected&~actual).sum())
    fn=int((~selected&actual).sum())
    tn=int((~selected&~actual).sum())
    return {"threshold":threshold,"selected":int(selected.sum()),"selection_rate":float(selected.mean()),
            "tp":tp,"fp":fp,"fn":fn,"tn":tn,
            "precision":tp/(tp+fp) if tp+fp else 0.,
            "recall":tp/(tp+fn) if tp+fn else 0.,
            "false_positive_rate":fp/(fp+tn) if fp+tn else 0.}


def main():
    data=pd.read_csv(ACTIVITY/"data/risk_predictions.csv")
    if data.isna().any().any() or not data.application_id.is_unique:
        raise ValueError("Datos ausentes o IDs repetidos.")
    if not data.default_probability.between(0,1).all() or not data.observed_default.isin([0,1]).all():
        raise ValueError("Probabilidades o resultados invalidos.")
    binned=data.assign(probability_bin=pd.cut(data.default_probability,np.linspace(0,1,11),include_lowest=True))
    calibration=binned.groupby("probability_bin",observed=True).agg(
        count=("application_id","size"),mean_probability=("default_probability","mean"),
        observed_rate=("observed_default","mean")).reset_index()
    calibration["gap"]=calibration.mean_probability-calibration.observed_rate
    groups=[]
    for group,items in data.groupby("sex"):
        row=threshold_metrics(items,0.5)
        row.update(sex=group,count=len(items),mean_probability=items.default_probability.mean(),
                   observed_rate=items.observed_default.mean())
        groups.append(row)
    tradeoff=pd.DataFrame([threshold_metrics(data,float(t)) for t in np.linspace(0,1,21)])
    out=ACTIVITY/"submission"
    out.mkdir(parents=True,exist_ok=True)
    calibration.to_csv(out/"calibration_summary.csv",index=False)
    pd.DataFrame(groups).to_csv(out/"group_review.csv",index=False)
    tradeoff.to_csv(out/"threshold_tradeoff.csv",index=False)
    print(f"{len(data)} solicitudes; solo agregados, sin identificadores de personas")
    return tradeoff


if __name__=="__main__":
    main()
