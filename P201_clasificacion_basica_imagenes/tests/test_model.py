import json
import runpy
from pathlib import Path
import joblib
import numpy as np
from sklearn.metrics import accuracy_score

ROOT = Path(__file__).resolve().parents[1]


def test_saved_pipeline_reproduces_accuracy():
    module = runpy.run_path(str(ROOT / "src/main.py"))
    x_train, x_test, y_train, y_test = module["load_split"]()
    assert set(map(tuple, x_train)).isdisjoint(set(map(tuple, x_test)))
    model = joblib.load(ROOT / "submission/estimator.pkl")
    predicted = model.predict(x_test)
    metrics = json.loads((ROOT / "submission/metrics.json").read_text())
    np.testing.assert_allclose(accuracy_score(y_test, predicted), metrics["accuracy"])
    assert set(predicted) <= set(range(10))
