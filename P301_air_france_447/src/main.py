"""Planificacion bayesiana de un caso de busqueda pedagogico."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ACTIVITY=Path(__file__).resolve().parents[1]


def plan_search(cells,rounds):
    cells=cells.copy()
    p=cells.prior_probability.to_numpy(float)
    detection=cells.detection_probability.to_numpy(float)
    if not np.isclose(p.sum(),1) or not ((p>=0)&(p<=1)&(detection>=0)&(detection<=1)).all():
        raise ValueError("Probabilidades invalidas.")
    plan,comparison=[],[]
    for _,round_ in rounds.iterrows():
        budget=int(round_.budget_units)
        if budget!=round_.budget_units or not 0<budget<=len(cells):
            raise ValueError("Presupuesto invalido.")
        gains=p*detection
        ordering=np.lexsort((cells.cell_id.to_numpy(),-gains))
        selected=ordering[:budget]
        for rank,index in enumerate(selected,1):
            plan.append({"round_id":int(round_.round_id),"rank":rank,"cell_id":cells.cell_id.iloc[index],
                         "prior_or_posterior":p[index],"detection_probability":detection[index],
                         "expected_detection_gain":gains[index],"search_outcome":round_.search_outcome})
        strategies={
            "probability_times_detection":selected,
            "prior_only":np.lexsort((cells.cell_id.to_numpy(),-p))[:budget],
            "cell_id_order":np.argsort(cells.cell_id.to_numpy())[:budget],
        }
        for name,indices in strategies.items():
            comparison.append({"round_id":int(round_.round_id),"strategy":name,
                               "budget_units":budget,"detection_probability":float(gains[indices].sum())})
        if round_.search_outcome=="unsuccessful":
            likelihood=np.ones(len(cells))
            likelihood[selected]=1-detection[selected]
            p=p*likelihood
            if p.sum()<=0:
                raise ValueError("El resultado observado es imposible bajo el modelo.")
            p=p/p.sum()
        elif round_.search_outcome!="not_executed":
            raise ValueError("Resultado de ronda desconocido.")
    return pd.DataFrame(plan),pd.DataFrame(comparison)


def main():
    cells=pd.read_csv(ACTIVITY/"data/search_cells.csv")
    rounds=pd.read_csv(ACTIVITY/"data/search_rounds.csv")
    plan,comparison=plan_search(cells,rounds)
    out=ACTIVITY/"submission"
    out.mkdir(parents=True,exist_ok=True)
    plan.to_csv(out/"search_plan.csv",index=False)
    comparison.to_csv(out/"plan_comparison.csv",index=False)
    pd.DataFrame([{
        "scope":"Caso pedagogico: no reconstruye la busqueda historica real",
        "decision_owner":"Coordinacion de busqueda","objective":"Maximizar probabilidad de deteccion",
        "capacity_rule":"Una unidad por celda; sin repeticiones dentro de una ronda",
        "update_rule":"Tras resultado negativo: posterior proporcional a prior por probabilidad de no deteccion",
        "contingency":"Recalcular despues de cada ronda; no ejecutar siguiente ronda con informacion desactualizada",
        "limitations":"Sin tiempo de viaje, costes heterogeneos ni dependencia entre detecciones",
    }]).to_csv(out/"decision_boundary.csv",index=False)
    fig,axes=plt.subplots(1,len(rounds),figsize=(6*len(rounds),5),squeeze=False)
    for ax,round_id in zip(axes[0],rounds.round_id):
        chosen=plan[plan.round_id.eq(round_id)]
        points=ax.scatter(cells.x_km,cells.y_km,c=cells.prior_probability,cmap="Blues",s=500,edgecolor="gray")
        for _,row in cells.iterrows():
            rank=chosen.loc[chosen.cell_id.eq(row.cell_id),"rank"]
            label=f"{row.cell_id}" + (f" [{int(rank.iloc[0])}]" if len(rank) else "")
            ax.annotate(label,(row.x_km,row.y_km),ha="center",va="center",fontsize=8)
        ax.set(title=f"Ronda {round_id}: numeros entre corchetes = orden",xlabel="x (km)",ylabel="y (km)")
        fig.colorbar(points,ax=ax,label="Probabilidad inicial")
    fig.tight_layout()
    fig.savefig(out/"search_planning_map.png",dpi=150)
    plt.close(fig)
    print(comparison.to_string(index=False))
    return comparison


if __name__=="__main__":
    main()
