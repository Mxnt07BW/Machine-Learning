"""Step 1: MITBIH-Dataset/*.csv -> results/ecg_raw.csv"""
import numpy as np
import pandas as pd

N_SAMPLES = 187
SIGNAL_COLS = [f"s{i}" for i in range(N_SAMPLES)]

def main():
    parts = []
    for split in ("train", "test"):
        df = pd.read_csv(f"MITBIH-Dataset/mitbih_{split}.csv", header=None, dtype=np.float32)
        df.columns = SIGNAL_COLS + ["label"]
        df["label"] = df["label"].astype(int)
        df.insert(0, "split", split)
        parts.append(df)
    data = pd.concat(parts, ignore_index=True)
    data.to_csv("results/ecg_raw.csv", index=False, float_format="%.4f")
    print("loaded", data.shape)

if __name__ == "__main__":
    main()
