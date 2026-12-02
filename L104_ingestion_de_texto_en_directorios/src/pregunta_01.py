"""Construye datasets con recorrido estable de los archivos de texto."""
from pathlib import Path
import pandas as pd

ACTIVITY = Path(__file__).resolve().parents[1]


def read_split(split: str) -> pd.DataFrame:
    rows = []
    for directory in sorted((ACTIVITY / "data" / split).iterdir()):
        if directory.is_dir():
            for file in sorted(directory.glob("*.txt")):
                rows.append({"phrase": file.read_text(encoding="utf-8").strip(),
                             "target": directory.name})
    return pd.DataFrame(rows, columns=["phrase", "target"])


def pregunta_01():
    output = ACTIVITY / "submission"
    output.mkdir(parents=True, exist_ok=True)
    for split in ("train", "test"):
        read_split(split).to_csv(output / f"{split}_dataset.csv", index=False)
