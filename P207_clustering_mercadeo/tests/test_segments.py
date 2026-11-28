from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]


def test_segments_preserve_rows_and_reconcile():
    raw=pd.read_csv(ROOT/"data/snsdata.csv")
    result=pd.read_csv(ROOT/"submission/segmented.csv")
    pd.testing.assert_frame_equal(raw,result[raw.columns])
    sizes=pd.read_csv(ROOT/"submission/cluster_sizes.csv").set_index("cluster")
    assert sizes["count"].sum()==len(raw)
    profiles=pd.read_csv(ROOT/"submission/cluster_profiles.csv").set_index("cluster")
    pd.testing.assert_frame_equal(result.groupby("cluster")[profiles.columns].mean(),profiles)
    for file in ["gender_profiles.csv","gradyear_profiles.csv"]:
        groups=pd.read_csv(ROOT/"submission"/file)
        assert groups["count"].sum()==len(raw)
        np.testing.assert_allclose(groups.groupby("cluster").share_within_cluster.sum(),1)
