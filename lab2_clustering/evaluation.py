"""Step 4: metrics -> results/evaluation.csv"""
import numpy as np
import pandas as pd
from sklearn import metrics as m
from k_mean import load, SEED
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

def external(y_tr, c_tr, y, c):
    """แปลง cluster -> class ด้วยเสียงข้างมากของ train แล้ววัดผล"""
    table = pd.crosstab(c_tr, y_tr)
    mapping = table.idxmax(axis=1).to_dict()
    pred = np.array([mapping.get(i, 0) for i in c])
    return {
        "ARI": m.adjusted_rand_score(y, c),
        "NMI": m.normalized_mutual_info_score(y, c),
        "accuracy": m.accuracy_score(y, pred),
        "balanced_accuracy": m.balanced_accuracy_score(y, pred),
        "macro_f1": m.f1_score(y, pred, average="macro", zero_division=0),
    }, pred

def main():
    res = pd.read_csv("results/cluster_result.csv")
    _, X, tr = load()
    Z = StandardScaler().fit(X[tr]).transform(X)
    P = PCA(n_components=0.95, svd_solver="full").fit(Z[tr]).transform(Z)
    rows = []
    for split in ("train", "test"):
        i = (res["split"] == split).to_numpy()
        y, c = res["label"][i].to_numpy(), res["cluster"][i].to_numpy()
        scores, pred = external(res["label"][tr], res["cluster"][tr], y, c)
        s = np.random.RandomState(SEED).choice(i.sum(), 10000, replace=False)
        rows.append({
            "split": split,
            "silhouette": m.silhouette_score(P[i][s], c[s]),
            "davies_bouldin": m.davies_bouldin_score(P[i], c),
            "calinski_harabasz": m.calinski_harabasz_score(P[i], c),
            **scores,
            "baseline_accuracy_all_N": float((y == 0).mean()),
        })
    out = pd.DataFrame(rows)
    out.to_csv("results/evaluation.csv", index=False)
    print(out.T)

if __name__ == "__main__":
    main()
