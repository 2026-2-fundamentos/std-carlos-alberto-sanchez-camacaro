"""Clasificacion reproducible de imagenes de digitos 8x8."""
import json
from pathlib import Path

import joblib
from sklearn.datasets import load_digits
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ACTIVITY = Path(__file__).resolve().parents[1]


def load_split():
    data = load_digits()
    return train_test_split(data.data, data.target, test_size=0.2, stratify=data.target, random_state=42)


def main():
    x_train, x_test, y_train, y_test = load_split()
    estimator = make_pipeline(StandardScaler(), SVC(C=10, gamma="scale"))
    estimator.fit(x_train, y_train)
    predicted = estimator.predict(x_test)
    metrics = {
        "dataset": "sklearn.datasets.load_digits (8x8)",
        "random_state": 42, "train_size": len(y_train), "test_size": len(y_test),
        "accuracy": accuracy_score(y_test, predicted),
        "f1_macro": f1_score(y_test, predicted, average="macro"),
        "confusion_matrix": confusion_matrix(y_test, predicted).tolist(),
        "classification_report": classification_report(y_test, predicted, output_dict=True),
    }
    output = ACTIVITY / "submission"
    output.mkdir(parents=True, exist_ok=True)
    joblib.dump(estimator, output / "estimator.pkl")
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2)+"\n", encoding="utf-8")
    print(f"Accuracy={metrics['accuracy']:.4f}; F1 macro={metrics['f1_macro']:.4f}")
    return metrics


if __name__ == "__main__":
    main()
