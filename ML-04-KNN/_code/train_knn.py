import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from prepare_data import FEATURES, ROOT


K_VALUES = [3, 5, 7, 11, 15, 21]


def run_experiments(beats):
    ## name: (source, class names, new class index for each original label)
    ## MIT-BIH labels 0..4 are N, S, V, F, Q. PTB labels are 0 normal, 1 abnormal.
    experiments = {
        "mitbih_five_classes": ("mitbih", ["N", "S", "V", "F", "Q"], [0, 1, 2, 3, 4]),
        "mitbih_three_groups": ("mitbih", ["N", "V", "Other"], [0, 2, 1, 2, 2]),
        "mitbih_binary": ("mitbih", ["Normal", "Abnormal"], [0, 1, 1, 1, 1]),
        "ptb_binary": ("ptbdb", ["Normal", "Abnormal"], [0, 1]),
    }
    results = []
    tuning = []
    mappings = []
    distributions = []
    predictions = beats.loc[beats["split"] == "test", ["source", "label"]].copy()
    matrices = {}

    for name, (source, classes, mapping) in experiments.items():
        data = beats.loc[beats["source"] == source]
        train = data.loc[data["split"] == "train"]
        validation = data.loc[data["split"] == "validation"]
        test = data.loc[data["split"] == "test"]

        labels = data["label"].map(lambda value: classes[mapping[value]])
        y_train = labels.loc[train.index]
        y_validation = labels.loc[validation.index]
        y_test = labels.loc[test.index]
        for original, new in enumerate(mapping):
            mappings.append({"experiment": name, "original_label": original, "class": classes[new]})
        for split in ["train", "validation", "test"]:
            counts = labels.loc[data["split"] == split].value_counts()
            for label in classes:
                distributions.append({"experiment": name, "split": split,
                                      "class": label, "count": counts.get(label, 0)})

        best_score = -1
        for k in K_VALUES:
            ## Fit preprocessing on training data only.
            model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                  KNeighborsClassifier(n_neighbors=k, weights="uniform",
                                                       metric="euclidean", n_jobs=-1))
            model.fit(train[FEATURES], y_train)
            guess = model.predict(validation[FEATURES])
            score = f1_score(y_validation, guess, labels=classes, average="macro", zero_division=0)
            tuning.append({"experiment": name, "k": k, "validation_macro_f1": score,
                           "validation_accuracy": accuracy_score(y_validation, guess)})
            print(f"{name}: K={k}, validation macro F1={score:.4f}", flush=True)
            if score > best_score:
                best_score, best_k, best_model = score, k, model

        ## Evaluate the selected training-only model once on the test set.
        guess = best_model.predict(test[FEATURES])
        baseline = DummyClassifier(strategy="most_frequent")
        baseline.fit(train[FEATURES], y_train)
        baseline_guess = baseline.predict(test[FEATURES])
        results.append({
            "experiment": name, "classes": len(classes), "best_k": best_k,
            "validation_macro_f1": best_score, "test_accuracy": accuracy_score(y_test, guess),
            "test_macro_f1": f1_score(y_test, guess, labels=classes, average="macro", zero_division=0),
            "test_weighted_f1": f1_score(y_test, guess, labels=classes, average="weighted", zero_division=0),
            "baseline_accuracy": accuracy_score(y_test, baseline_guess),
            "baseline_macro_f1": f1_score(y_test, baseline_guess, labels=classes, average="macro", zero_division=0),
        })
        report = classification_report(y_test, guess, labels=classes, output_dict=True, zero_division=0)
        pd.DataFrame(report).T.to_csv(ROOT / "_evaluation" / f"{name}_report.csv")
        matrix = confusion_matrix(y_test, guess, labels=classes)
        pd.DataFrame(matrix, index=classes, columns=classes).rename_axis("actual").to_csv(
            ROOT / "_evaluation" / f"{name}_confusion_matrix.csv")
        predictions.loc[test.index, f"{name}_actual"] = y_test
        predictions.loc[test.index, f"{name}_predicted"] = guess
        matrices[name] = (classes, matrix)
        print(f"{name}: K={best_k}, test accuracy={accuracy_score(y_test, guess):.4f}")

    results = pd.DataFrame(results)
    tuning = pd.DataFrame(tuning)
    distributions = pd.DataFrame(distributions)
    results.to_csv(ROOT / "_evaluation" / "experiment_summary.csv", index=False)
    tuning.to_csv(ROOT / "_evaluation" / "k_comparison.csv", index=False)
    pd.DataFrame(mappings).to_csv(ROOT / "_evaluation" / "label_mapping.csv", index=False)
    distributions.to_csv(ROOT / "_evaluation" / "class_distribution.csv", index=False)
    predictions.to_csv(ROOT / "_result" / "test_predictions.csv")
    return results, tuning, distributions, matrices