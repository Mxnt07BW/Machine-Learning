"""K-means clustering บนข้อมูล MIT-BIH (mitbih_train.csv)"""
import sys

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import (adjusted_rand_score, normalized_mutual_info_score,
                             silhouette_score)

SEED = 42
data = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else "mitbih_train.csv", header=None, dtype=np.float32).values
X, y = data[:, :-1], data[:, -1].astype(int)   # คอลัมน์สุดท้ายคือ label (ไม่ใช้ตอนเทรน)
# ค่าอยู่ในช่วง 0-1 อยู่แล้ว จึงไม่ scale เพิ่ม

# 1) ลองหลายค่า k
rows, models = [], {}
for k in range(2, 16):
    m = KMeans(n_clusters=k, n_init=5, random_state=SEED).fit(X)
    models[k] = m
    purity = sum(np.bincount(y[m.labels_ == c]).max() for c in range(k)) / len(y)
    rows.append(dict(
        k=k, inertia=m.inertia_,
        silhouette=silhouette_score(X, m.labels_, sample_size=10000, random_state=SEED),
        ARI=adjusted_rand_score(y, m.labels_),
        NMI=normalized_mutual_info_score(y, m.labels_),
        purity=purity))
    print(rows[-1], flush=True)
res = pd.DataFrame(rows)
res.to_csv("k_comparison.csv", index=False)

# 2) โมเดลหลัก k=5 (เท่าจำนวนคลาสจริง)
model = models[5]
joblib.dump(model, "kmeans_k5.joblib")
table = pd.crosstab(model.labels_, y, rownames=["cluster"], colnames=["class"])
print(table)

# 3) กราฟ
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for a, col, title in zip(ax, ["inertia", "silhouette"], ["Elbow (inertia)", "Silhouette"]):
    a.plot(res.k, res[col], marker="o"); a.set_title(title); a.set_xlabel("k")
plt.tight_layout(); plt.savefig("choose_k.png", dpi=130); plt.close()

fig, ax = plt.subplots(5, 1, figsize=(9, 11), sharex=True)
for c, a in enumerate(ax):
    a.plot(model.cluster_centers_[c])
    counts = table.loc[c]
    a.set_title(f"Cluster {c}: n={counts.sum():,}, majority class {counts.idxmax()} "
                f"({counts.max() / counts.sum():.0%})")
ax[-1].set_xlabel("time step")
plt.tight_layout(); plt.savefig("cluster_centers.png", dpi=130); plt.close()
