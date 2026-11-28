import json
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.sparse import load_npz

ROOT=Path(__file__).resolve().parents[1]


def test_matrix_matches_tokens_and_vocabulary():
    output=ROOT/"submission"
    tokens=pd.read_csv(output/"tokenized_abstracts.csv")
    vocab=pd.read_csv(output/"vocabulary.csv")
    matrix=load_npz(output/"document_term_matrix.npz")
    meta=json.loads((output/"matrix_metadata.json").read_text())
    assert list(matrix.shape)==meta["shape"]==[len(tokens),len(vocab)]
    assert vocab.column_index.tolist()==list(range(len(vocab)))
    assert tokens.scopus_record_id.tolist()==meta["row_record_ids"]
    for i, row in tokens.iterrows():
        counts=Counter(json.loads(row.tokens))
        actual={vocab.term.iloc[j]: int(matrix[i,j]) for j in matrix[i].indices}
        assert actual==counts
    np.testing.assert_array_equal(matrix.sum(axis=0).A1,vocab.total_count)
