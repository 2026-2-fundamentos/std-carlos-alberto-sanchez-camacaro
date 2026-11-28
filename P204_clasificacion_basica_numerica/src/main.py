"""Clasificacion numerica reproducible, sin usar el ID como predictor."""
import json
from pathlib import Path
import joblib
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ACTIVITY=Path(__file__).resolve().parents[1]


def load_split():
    data=pd.read_csv(ACTIVITY/"data/wisc_bc_data.csv")
    if not data.id.is_unique:
        raise ValueError("Identificadores repetidos.")
    return train_test_split(data.drop(columns=["id","diagnosis"]),data.diagnosis.eq("M").astype(int),
                            test_size=0.2,stratify=data.diagnosis,random_state=42)


def main():
    x_train,x_test,y_train,y_test=load_split()
    estimators={
        "base_estimator":make_pipeline(SimpleImputer(strategy="median"),StandardScaler(),
                                        LogisticRegression(max_iter=2000,random_state=42)),
        "flexible_estimator":make_pipeline(SimpleImputer(strategy="median"),StandardScaler(),
                                            SVC(C=1,probability=True,random_state=42)),
    }
    output=ACTIVITY/"submission"
    output.mkdir(parents=True,exist_ok=True)
    metrics={"positive_class":"M", "seed":42,"train_size":len(y_train),"test_size":len(y_test),"models":{}}
    comparison=[]
    for name,model in estimators.items():
        model.fit(x_train,y_train)
        predicted=model.predict(x_test)
        score={"accuracy":accuracy_score(y_test,predicted),"f1":f1_score(y_test,predicted),
               "roc_auc":roc_auc_score(y_test,model.predict_proba(x_test)[:,1]),
               "confusion_matrix":confusion_matrix(y_test,predicted).tolist(),
               "report":classification_report(y_test,predicted,output_dict=True)}
        metrics["models"][name]=score
        comparison.append({"model":name,**{k:score[k] for k in ["accuracy","f1","roc_auc"]}})
        joblib.dump(model,output/f"{name}.pkl")
    pd.DataFrame(comparison).to_csv(output/"model_comparison.csv",index=False)
    (output/"metrics.json").write_text(json.dumps(metrics,indent=2)+"\n",encoding="utf-8")
    print(pd.DataFrame(comparison).to_string(index=False))
    return metrics


if __name__=="__main__":
    main()
