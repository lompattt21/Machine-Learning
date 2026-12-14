# load_data.py
# Step 1: Load raw ECG heartbeats from the MIT-BIH Arrhythmia dataset (Kaggle: shayanfazeli/heartbeat)
# Each row in the CSV = 1 heartbeat (187 values, 125 Hz) + class label in the last column
# Output: results/ecg_raw.csv  (1 row = 1 heartbeat)

import os
import numpy as np
import pandas as pd

DATA_DIR = "ECG-Dataset"
OUT_DIR = "results"
CSV_FILE = "mitbih_train.csv"
N_PER_CLASS = 500      # take equal number per class so class N does not dominate
RANDOM_STATE = 42

# class number in the CSV -> [set name, description]
CLASS_INFO = {
    0: ["N", "Normal beat"],
    1: ["S", "Supraventricular ectopic beat"],
    2: ["V", "Ventricular ectopic beat"],
    3: ["F", "Fusion beat"],
    4: ["Q", "Unknown beat"],
}


def load_all_data():
    path = os.path.join(DATA_DIR, CSV_FILE)
    raw = pd.read_csv(path, header=None)      # no header row in this dataset

    n_points = raw.shape[1] - 1               # last column is the class label
    rows = []

    for class_id in CLASS_INFO:
        set_name = CLASS_INFO[class_id][0]
        sub = raw[raw[n_points] == class_id]
        n_take = min(N_PER_CLASS, len(sub))
        sub = sub.sample(n=n_take, random_state=RANDOM_STATE)

        for i, (_, r) in enumerate(sub.iterrows()):
            signal = r.iloc[:n_points].values
            file_name = CSV_FILE + "_row" + str(r.name)
            row = [file_name, str(class_id), set_name] + list(signal)
            rows.append(row)

        print("Loaded class", class_id, "(Set", set_name + ") :", n_take, "beats")

    columns = ["file", "folder", "label"] + ["x" + str(i) for i in range(n_points)]
    df = pd.DataFrame(rows, columns=columns)
    return df


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)

    df = load_all_data()
    print("Data shape:", df.shape)
    print(df["label"].value_counts().sort_index())

    df.to_csv(os.path.join(OUT_DIR, "ecg_raw.csv"), index=False)
    print("Saved ->", os.path.join(OUT_DIR, "ecg_raw.csv"))