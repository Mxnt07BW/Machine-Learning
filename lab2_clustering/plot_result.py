"""Step 6: read csv -> figures/*.png"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from load_data import SIGNAL_COLS

CLASSES = ["N", "S", "V", "F", "Q"]

def save(name):
    plt.tight_layout()
    plt.savefig(f"figures/{name}.png", dpi=130)
    plt.close()

def main():
    e = pd.read_csv("results/elbow.csv")
    plt.figure(figsize=(7, 4))
    plt.plot(e.k, e.sse, "o-")
    plt.axvline(e.k[e.selected].iloc[0], ls="--", c="red")
    plt.xlabel("k"); plt.ylabel("SSE"); plt.title("Elbow method")
    save("elbow")

    r = pd.read_csv("results/cluster_result.csv")
    s = r[r.split == "test"].sample(6000, random_state=42)
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    for a, col, title in zip(ax, ["cluster", "label"], ["K-Means cluster", "True class"]):
        for v in sorted(s[col].unique()):
            q = s[s[col] == v]
            a.scatter(q.pc1, q.pc2, s=4, alpha=.5, label=CLASSES[v] if col == "label" else v)
        a.set(title=title, xlabel="PC1", ylabel="PC2"); a.legend(markerscale=3)
    save("pca_clusters")

    raw = pd.read_csv("results/ecg_raw.csv")
    X = raw[SIGNAL_COLS].to_numpy()
    ids = sorted(r.cluster.unique())
    fig, ax = plt.subplots(int(np.ceil(len(ids) / 3)), 3, figsize=(12, 2.8 * np.ceil(len(ids) / 3)), squeeze=False)
    for a in ax.flat:
        a.axis("off")
    for a, c in zip(ax.flat, ids):
        i = (r.cluster == c).to_numpy()
        a.axis("on"); a.plot(X[i].mean(0))
        a.set_title(f"cluster {c} (n={i.sum()}, N={100 * (r.label[i] == 0).mean():.0f}%)")
    save("cluster_mean_beats")

    cm = pd.read_csv("results/tuning_confusion_test.csv").to_numpy()
    norm = cm / cm.sum(1, keepdims=True)
    plt.figure(figsize=(5.5, 4.8))
    plt.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(5):
        for j in range(5):
            plt.text(j, i, cm[i, j], ha="center", va="center", color="white" if norm[i, j] > .5 else "black")
    plt.xticks(range(5), CLASSES); plt.yticks(range(5), CLASSES)
    plt.xlabel("Predicted"); plt.ylabel("True"); plt.title("Tuned K-Means (test)")
    save("confusion_tuned")
    print("figures saved")

if __name__ == "__main__":
    main()
