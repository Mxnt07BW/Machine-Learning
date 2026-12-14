"""Step 5: fine-tune -> results/tuning_*.csv
เลือกค่าที่ดีที่สุดด้วย NMI บน train (ใช้ label ช่วยเลือกพารามิเตอร์) แล้วรายงานผลบน test
"""
import itertools
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn import metrics as m
from k_mean import load, SEED
from evaluation import external

def main():
    df, X, tr = load()
    y = df["label"].to_numpy()
    names = df.drop(columns=["split", "label"]).columns
    wave = names.str.match(r"w\d+")
    sets = {"all": slice(None), "waveform": wave, "stats": ~wave}
    scalers = {"standard": StandardScaler, "minmax": MinMaxScaler}

    rows, cache = [], {}
    for (fs, cols), (sn, sc), dim in itertools.product(sets.items(), scalers.items(), [5, 15]):
        A = X[:, cols]
        Z = sc().fit(A[tr]).transform(A)
        dim_ = min(dim, Z.shape[1])
        P = PCA(dim_, random_state=SEED).fit(Z[tr]).transform(Z)
        cache[(fs, sn, dim_)] = P
        for k in (5, 8, 12, 20, 30):
            c = KMeans(k, n_init=3, random_state=SEED).fit_predict(P[tr])
            scores, _ = external(y[tr], c, y[tr], c)
            rows.append({"features": fs, "scaler": sn, "pca_dim": dim_, "k": k, **scores})
    grid = pd.DataFrame(rows).sort_values("NMI", ascending=False)
    grid.to_csv("results/tuning_grid.csv", index=False)

    b = grid.iloc[0]
    P = cache[(b.features, b.scaler, b.pca_dim)]
    model = KMeans(int(b.k), n_init=20, random_state=SEED).fit(P[tr])
    c = model.predict(P)
    scores, pred = external(y[tr], c[tr], y[~tr], c[~tr])
    pd.DataFrame([{**b[["features", "scaler", "pca_dim", "k"]].to_dict(), **scores}]).to_csv("results/tuning_best_test.csv", index=False)
    pd.DataFrame(m.confusion_matrix(y[~tr], pred, labels=range(5))).to_csv("results/tuning_confusion_test.csv", index=False)
    pd.crosstab(c[~tr], y[~tr]).to_csv("results/tuning_cluster_table_test.csv")
    print(grid.head(5).to_string(index=False))
    print("BEST on test:", scores)

if __name__ == "__main__":
    main()
