"""Step 3: elbow + K-Means + PCA -> results/cluster_result.csv
fit ด้วย train เท่านั้น แล้ว predict test (ไม่ใช้ label ในการ fit)
"""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

SEED = 42

def load():
    df = pd.read_csv("results/ecg_features.csv")
    X = df.drop(columns=["split", "label"]).to_numpy(np.float32)
    return df, X, (df["split"] == "train").to_numpy()

def find_elbow(ks, sse):
    # จุดที่ห่างจากเส้นตรง (จุดแรก-จุดสุดท้าย) มากที่สุด
    x = (np.array(ks) - ks[0]) / (ks[-1] - ks[0])
    y = (np.array(sse) - sse[-1]) / (sse[0] - sse[-1])
    return ks[int(np.argmax(1 - x - y))]

def main():
    df, X, tr = load()
    scaler = StandardScaler().fit(X[tr])
    Z = scaler.transform(X)
    pca = PCA(n_components=0.95, svd_solver="full").fit(Z[tr])
    P = pca.transform(Z)

    ks = list(range(2, 16))
    sse = [KMeans(k, n_init=3, random_state=SEED).fit(P[tr]).inertia_ for k in ks]
    k = find_elbow(ks, sse)
    pd.DataFrame({"k": ks, "sse": sse, "selected": [i == k for i in ks]}).to_csv("results/elbow.csv", index=False)

    model = KMeans(k, n_init=10, random_state=SEED).fit(P[tr])
    pd.DataFrame({
        "split": df["split"], "label": df["label"], "cluster": model.predict(P),
        "pc1": P[:, 0], "pc2": P[:, 1],
    }).to_csv("results/cluster_result.csv", index=False)
    print(f"PCA {P.shape[1]} components, elbow k={k}")

if __name__ == "__main__":
    main()
