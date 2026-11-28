import json
import runpy
from pathlib import Path
import joblib
import numpy as np
from sklearn.metrics import accuracy_score

ROOT=Path(__file__).resolve().parents[1]


def test_saved_models_reproduce_test_accuracy():
    m=runpy.run_path(str(ROOT/"src/main.py"))
    train,test,_,target=m["load_split"]()
    assert set(train.index).isdisjoint(test.index)
    assert "id" not in test.columns and "diagnosis" not in test.columns
    metrics=json.loads((ROOT/"submission/metrics.json").read_text())
    for name in ["base_estimator","flexible_estimator"]:
        model=joblib.load(ROOT/f"submission/{name}.pkl")
        np.testing.assert_allclose(accuracy_score(target,model.predict(test)),metrics["models"][name]["accuracy"])
