from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parents[1]
FEATURES = [f"sample_{i}" for i in range(187)]
SEED = 42


def read_ecg(name):
    ## Read heartbeats. No header: 187 signal values followed by the label.
    path = ROOT / "_data" / name
    data = pd.read_csv(path, header=None, na_values=["?", ""])
    if data.shape[1] != len(FEATURES) + 1:
        raise ValueError(f"{name}: expected {len(FEATURES) + 1} columns, got {data.shape[1]}")
    data.columns = FEATURES + ["label"]
    return data.apply(pd.to_numeric, errors="coerce")


def assign_split(data, sizes):
    ## Stratified random split; sizes maps split name to number of rows.
    data["split"] = "train"
    rest = data.index
    for split, size in sizes.items():
        rest, chosen = train_test_split(rest, test_size=size, random_state=SEED,
                                        stratify=data.loc[rest, "label"])
        data.loc[chosen, "split"] = split
    return data


def prepare_data():
    for folder in ["_result", "_evaluation", "_plot_result"]:
        (ROOT / folder).mkdir(exist_ok=True)

    mit_train = read_ecg("mitbih_train.csv")
    mit_test = read_ecg("mitbih_test.csv")
    ptb = pd.concat([read_ecg("ptbdb_normal.csv"), read_ecg("ptbdb_abnormal.csv")],
                    ignore_index=True)
    raw = pd.concat([mit_train, mit_test, ptb], ignore_index=True)
    raw.isna().sum().rename("missing_rows").to_csv(ROOT / "_evaluation" / "missing_values.csv")

    ## Drop rows without a label. Missing signal values are imputed later from training data.
    mit_train = mit_train.dropna(subset=["label"]).reset_index(drop=True)
    mit_test = mit_test.dropna(subset=["label"]).reset_index(drop=True)
    ptb = ptb.dropna(subset=["label"]).reset_index(drop=True)

    ## MIT-BIH: keep the official test file; 20% of the train file is validation.
    mit_train = assign_split(mit_train, {"validation": int(np.ceil(len(mit_train) * 0.2))})
    mit_test["split"] = "test"
    mit = pd.concat([mit_train, mit_test], ignore_index=True)
    mit["source"] = "mitbih"

    ## PTB: no official split, so 60% train / 20% validation / 20% test.
    size = int(np.ceil(len(ptb) * 0.2))
    ptb = assign_split(ptb, {"test": size, "validation": size})
    ptb["source"] = "ptbdb"

    beats = pd.concat([mit, ptb], ignore_index=True)
    beats["label"] = beats["label"].astype(int)
    beats.index.name = "beat_id"
    beats[["source", "split", "label"]].to_csv(ROOT / "_result" / "beat_splits.csv")

    quality = {
        "raw_rows": len(raw), "rows_without_label": len(raw) - len(beats),
        "duplicate_rows_kept": int(raw.duplicated().sum()), "retained_rows": len(beats),
    }
    pd.Series(quality, name="value").to_csv(ROOT / "_evaluation" / "data_quality.csv")
    splits = beats.groupby(["source", "split"]).size().rename("rows")
    splits.to_csv(ROOT / "_evaluation" / "data_splits.csv")
    return beats