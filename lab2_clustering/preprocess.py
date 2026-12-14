"""Step 2: smoothing + features -> results/ecg_features.csv
ข้อมูลถูกตัดเป็นจังหวะและ normalize เป็น 0-1 มาแล้ว จึงแค่ลด noise เบาๆ
"""
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
from load_data import SIGNAL_COLS

def extract(X):
    # ความยาวจริงของจังหวะ (ตัด zero padding ท้ายสัญญาณ)
    length = X.shape[1] - np.argmax(X[:, ::-1] > 0, axis=1)
    S = savgol_filter(X, 7, 3, axis=1).astype(np.float32)
    mask = np.arange(X.shape[1]) < length[:, None]
    S = S * mask
    mean = S.sum(1) / length
    std = np.sqrt((((S - mean[:, None]) ** 2) * mask).sum(1) / length)
    d = np.diff(S, axis=1) * mask[:, 1:]
    feats = {
        "length": length,
        "mean": mean,
        "std": std,
        "energy": (S ** 2).sum(1) / length,
        "max_slope": d.max(1),
        "min_slope": d.min(1),
        "peak_pos": 10 + np.argmax(S[:, 10:], axis=1),   # ยอดที่สองหลังจุดเริ่ม
        "peak_amp": S[:, 10:].max(1),
    }
    # รูปคลื่นแบบย่อ: เก็บทุกๆ 3 จุด
    for i in range(0, X.shape[1], 3):
        feats[f"w{i}"] = S[:, i]
    return pd.DataFrame(feats)

def main():
    data = pd.read_csv("results/ecg_raw.csv")
    out = extract(data[SIGNAL_COLS].to_numpy(np.float32))
    out.insert(0, "label", data["label"])
    out.insert(0, "split", data["split"])
    out.to_csv("results/ecg_features.csv", index=False, float_format="%.5f")
    print("features", out.shape)

if __name__ == "__main__":
    main()
