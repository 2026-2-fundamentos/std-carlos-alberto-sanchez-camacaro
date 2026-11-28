"""Segmentacion exploratoria usando solo menciones de intereses."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ACTIVITY=Path(__file__).resolve().parents[1]


def main():
    data=pd.read_csv(ACTIVITY/"data/snsdata.csv")
    interests=[c for c in data if c not in ["gradyear","gender","age","friends"]]
    counts=data[interests].apply(pd.to_numeric,errors="raise")
    if counts.isna().any().any() or (counts<0).any().any():
        raise ValueError("Conteos invalidos.")
    x=StandardScaler().fit_transform(np.log1p(counts))
    scores,models=[],{}
    with threadpool_limits(limits=1):
        for k in range(2,7):
            model=MiniBatchKMeans(n_clusters=k,random_state=42,n_init=10,batch_size=1024).fit(x)
            models[k]=model
            scores.append({"k":k,"silhouette":silhouette_score(x,model.labels_,sample_size=1500,random_state=42)})
    selection=pd.DataFrame(scores)
    k=int(selection.sort_values(["silhouette","k"],ascending=[False,True]).iloc[0].k)
    segmented=data.copy()
    segmented.insert(0,"record_id",np.arange(len(data)))
    segmented["cluster"]=models[k].labels_
    profiles=segmented.groupby("cluster")[interests].mean()
    sizes=segmented.groupby("cluster").size().rename("count").to_frame()
    sizes["share"]=sizes["count"]/len(data)
    top=[]
    for cluster,row in profiles.iterrows():
        for rank,(interest,value) in enumerate(row.nlargest(5).items(),1):
            top.append({"cluster":cluster,"rank":rank,"interest":interest,"mean_mentions":value})
    out=ACTIVITY/"submission"
    out.mkdir(parents=True,exist_ok=True)
    segmented.to_csv(out/"segmented.csv",index=False)
    profiles.to_csv(out/"cluster_profiles.csv")
    sizes.to_csv(out/"cluster_sizes.csv")
    pd.DataFrame(top).to_csv(out/"top_interests.csv",index=False)
    selection.assign(selected=lambda x:x.k.eq(k)).to_csv(out/"cluster_selection.csv",index=False)
    for col,filename in [("gender","gender_profiles.csv"),("gradyear","gradyear_profiles.csv")]:
        groups=segmented.assign(**{col:segmented[col].fillna("Unknown").astype(str)}).groupby(["cluster",col]).size().rename("count").reset_index()
        groups["share_within_cluster"]=groups["count"]/groups.cluster.map(sizes["count"])
        groups.to_csv(out/filename,index=False)
    print(f"{len(data)} perfiles; {k} grupos; silueta {selection.silhouette.max():.4f}")
    return selection


if __name__=="__main__":
    main()
