"""Evalua k-anonimato, supresion y diversidad del atributo sensible."""
import json
from pathlib import Path
import pandas as pd

ACTIVITY = Path(__file__).resolve().parents[1]
K = 5
ORIGINAL_QI = ["age", "sex", "bmi", "children", "region"]
SCHEMES = {
    "with_children": ["age_group", "sex", "bmi_group", "children_group", "region"],
    "without_children": ["age_group", "sex", "bmi_group", "region"],
}


def evaluate_scheme(data, columns):
    groups = data.groupby(columns, observed=True, dropna=False)
    sizes = groups.size()
    mask = groups["smoker"].transform("size").ge(K)
    published = data.loc[mask]
    kept = published.groupby(columns, observed=True, dropna=False)
    kept_sizes = kept.size()
    homogeneous = kept["smoker"].nunique().eq(1)
    return {
        "quasi_identifiers": columns,
        "equivalence_classes": len(sizes),
        "k_before_suppression": int(sizes.min()),
        "suppressed_records": int((~mask).sum()),
        "published_records": len(published),
        "published_classes": len(kept_sizes),
        "classes_without_smoker_diversity": int(homogeneous.sum()),
        "records_without_smoker_diversity": int(kept_sizes[homogeneous].sum()),
    }, published


def pregunta_01():
    raw = pd.read_csv(ACTIVITY / "data/insurance.csv.gz")
    if raw.isna().any().any():
        raise ValueError("Los datos originales contienen faltantes.")
    original_sizes = raw.groupby(ORIGINAL_QI, dropna=False).size()
    data = raw.assign(
        age_group=pd.cut(raw.age, [18, 30, 40, 50, 65], right=False,
                         labels=["18-29", "30-39", "40-49", "50-64"]).astype("string"),
        bmi_group=pd.cut(raw.bmi, [0, 18.5, 25, 30, float("inf")], right=False,
                         labels=["bajo peso", "normal", "sobrepeso", "obesidad"]).astype("string"),
        children_group=pd.cut(raw.children, [-1, 0, 2, float("inf")],
                              labels=["0", "1-2", "3+"]).astype("string"),
    )
    results = {name: evaluate_scheme(data, columns) for name, columns in SCHEMES.items()}
    selected = min(results, key=lambda name: (results[name][0]["suppressed_records"], name))
    published = results[selected][1][SCHEMES[selected] + ["smoker", "charges"]]
    report = {
        "original_k": int(original_sizes.min()),
        "original_unique_records": int(original_sizes.eq(1).sum()),
        "schemes": {name: result[0] for name, result in results.items()},
        "selected_scheme": selected,
        "mean_charges_original": float(raw.charges.mean()),
        "mean_charges_published": float(published.charges.mean()),
        "smoker_rate_original": float(raw.smoker.eq("yes").mean()),
        "smoker_rate_published": float(published.smoker.eq("yes").mean()),
    }
    output = ACTIVITY / "submission"
    output.mkdir(parents=True, exist_ok=True)
    (output / "privacy_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    published.to_csv(output / "insurance_published.csv", index=False)
    return report
