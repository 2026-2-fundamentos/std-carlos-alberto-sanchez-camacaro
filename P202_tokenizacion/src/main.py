"""Tokenizacion de resumenes y matriz dispersa de conteos."""
import json
from pathlib import Path
import pandas as pd
from scipy.sparse import save_npz
from sklearn.feature_extraction.text import CountVectorizer

ACTIVITY = Path(__file__).resolve().parents[1]


def main():
    data = pd.read_csv(ACTIVITY / "data/scopus_abstracts.csv.gz")
    if data.abstract.isna().any() or not data.scopus_record_id.is_unique:
        raise ValueError("Resumenes ausentes o identificadores repetidos.")
    vectorizer = CountVectorizer(lowercase=True, strip_accents="unicode",
                                 stop_words="english", token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z]+\b")
    matrix = vectorizer.fit_transform(data.abstract)
    analyzer = vectorizer.build_analyzer()
    tokens = data[["scopus_record_id"]].copy()
    tokens["tokens"] = data.abstract.map(lambda text: json.dumps(analyzer(text)))
    names = vectorizer.get_feature_names_out()
    vocabulary = pd.DataFrame({
        "column_index": range(len(names)), "term": names,
        "total_count": matrix.sum(axis=0).A1,
        "document_frequency": (matrix > 0).sum(axis=0).A1,
    })
    output = ACTIVITY / "submission"
    output.mkdir(parents=True, exist_ok=True)
    tokens.to_csv(output / "tokenized_abstracts.csv", index=False)
    vocabulary.to_csv(output / "vocabulary.csv", index=False)
    save_npz(output / "document_term_matrix.npz", matrix)
    metadata = {
        "shape": list(matrix.shape), "nnz": matrix.nnz, "weighting": "raw counts",
        "row_record_ids": data.scopus_record_id.tolist(),
        "tokenization": "alphabetic tokens of length >=2, lowercase, unicode accents stripped",
        "stop_words": "scikit-learn english",
    }
    (output / "matrix_metadata.json").write_text(json.dumps(metadata, indent=2)+"\n", encoding="utf-8")
    print(f"{matrix.shape[0]} documentos; {matrix.shape[1]} terminos; {matrix.nnz} celdas no nulas")
    return metadata


if __name__ == "__main__":
    main()
