# ML-04-KNN

ECG Heartbeat Classification is a Python project that uses K-Nearest Neighbors (KNN) to classify ECG heartbeat segments from MIT-BIH and PTB data. It compares five-class, three-group and binary MIT-BIH tasks with a separate binary PTB task. The workflow prepares the data, tunes K on validation data, evaluates a majority-class baseline and exports CSV reports and plots.

## Dataset and Experiment Setup

| Setting | Value |
| --- | --- |
| Dataset download | [ECG Heartbeat Categorization Dataset on Kaggle](https://www.kaggle.com/datasets/shayanfazeli/heartbeat) |
| Input | Four headerless CSV files in `_data/`, each with 187 signal values and one label |
| Data size | 123,998 rows retained across both datasets |
| Data quality | No rows without labels; 7 duplicate rows retained |
| Features | 187 numeric ECG signal values per heartbeat |
| Missing values | No missing values in the recorded run; missing signal values are filled with training-set medians if needed |
| MIT-BIH split | Official test file held out; 80% / 20% stratified train / validation split of the training file |
| PTB split | Stratified 60% / 20% / 20% train / validation / test split |
| Random seed | 42 for stratified splits |
| Algorithm | KNeighborsClassifier, Euclidean distance, uniform voting |
| Baseline | DummyClassifier predicting the most frequent training class |
| Tuning | K = 3, 5, 7, 11, 15, 21; select by validation macro F1 |
| Metrics | Accuracy, macro and weighted F1, per-class precision, recall, F1 and confusion matrices |

The MIT-BIH five-class task uses N, S, V, F and Q. The three-group task keeps N and V separate and combines S, F and Q as Other. The binary task maps N to Normal and the remaining labels to Abnormal. PTB uses its own Normal and Abnormal labels.

### Data Splits

| Dataset | Train | Validation | Test |
| --- | ---: | ---: | ---: |
| MIT-BIH | 70,043 | 17,511 | 21,892 |
| PTB | 8,730 | 2,911 | 2,911 |

The PTB split and MIT-BIH validation split are made at the heartbeat-row level. Patient identities are not used to enforce separation, so results do not establish performance on unseen patients. The project is for educational experimentation and is not a clinical diagnostic system.

## Project Structure

```text
ML-04-KNN/
|-- KNN_main.py                 ## Runs the complete workflow
|-- _code/
|   |-- main.py                 ## Coordinates experiment steps
|   |-- prepare_data.py         ## Reads, checks and splits ECG data
|   |-- train_knn.py            ## Tunes K and evaluates each task
|   `-- plot_results.py         ## Generates figures and workflow diagram
|-- _data/                      ## Local raw CSV files, downloaded separately
|-- _evaluation/                ## Metrics, mappings and data checks
|-- _plot_result/               ## Generated PNG figures
|-- _result/                    ## Beat splits and test predictions
|-- requirements.txt           ## Python packages
`-- README.md
```

Run `KNN_main.py` to execute the complete workflow. The modules in `_code/` are called by the entry point. The project exports reports and predictions; it does not save trained model files.

<table>
  <tr>
    <td align="center"><img src="_plot_result/workflow.png" alt="ECG KNN workflow" width="420"></td>
    <td align="center"><img src="_plot_result/ecg_waveforms.png" alt="Mean MIT-BIH training waveforms by class"></td>
  </tr>
  <tr>
    <td align="center"><b>Workflow</b></td>
    <td align="center"><b>Mean training waveform by MIT-BIH class</b></td>
  </tr>
</table>

## Classification Performance

The following scores come from [experiment_summary.csv](_evaluation/experiment_summary.csv). Each selected model is evaluated on its corresponding test set. Scores range from 0 to 1.

| KNN experiment | Selected K | Accuracy | Macro F1 | Weighted F1 | Baseline accuracy | Baseline macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MIT-BIH, five classes | 3 | 0.9737 | 0.8640 | 0.9727 | 0.8276 | 0.1811 |
| MIT-BIH, three groups | 3 | 0.9741 | 0.9367 | 0.9736 | 0.8276 | 0.3019 |
| MIT-BIH, binary | 3 | 0.9776 | 0.9596 | 0.9773 | 0.8276 | 0.4528 |
| PTB, binary | 3 | 0.9172 | 0.8986 | 0.9179 | 0.7221 | 0.4193 |

All four selected models exceed their respective majority baselines on test macro F1. The tasks use different label definitions and, for PTB, a different dataset, so their scores should be interpreted separately.

### MIT-BIH Five-Class Results

| Class | Precision | Recall | F1 | Test support |
| --- | ---: | ---: | ---: | ---: |
| N | 0.9789 | 0.9940 | 0.9864 | 18,118 |
| S | 0.8894 | 0.6511 | 0.7518 | 556 |
| V | 0.9328 | 0.8916 | 0.9117 | 1,448 |
| F | 0.7279 | 0.6605 | 0.6926 | 162 |
| Q | 0.9942 | 0.9614 | 0.9776 | 1,608 |

The five-class model reaches 97.37% accuracy and 0.8640 macro F1. F has the lowest F1 (0.6926), and N accounts for most test examples. Macro F1 gives each class equal weight and helps reveal performance on the smaller classes.

<table>
  <tr>
    <td align="center"><img src="_plot_result/confusion_matrices.png" alt="Row-normalized test confusion matrices"></td>
  </tr>
  <tr>
    <td align="center"><b>Test Confusion Matrices (%)</b><br/>Each non-empty actual-class row totals 100%.</td>
  </tr>
</table>

### Fine-Tuning KNN Parameters

For each K, the pipeline fits a median imputer and StandardScaler on training data, then fits the KNN classifier. Validation macro F1 selects K. The selected training-only model is evaluated on the test set.

| Parameter | Values used |
| --- | --- |
| `n_neighbors` | 3, 5, 7, 11, 15, 21 |
| `weights` | `uniform` |
| `metric` | `euclidean` |
| Imputation | Training median |
| Scaling | StandardScaler fitted on training data |
| Selection metric | Validation macro F1 |

| K | MIT-BIH five | MIT-BIH three | MIT-BIH binary | PTB binary |
| ---: | ---: | ---: | ---: | ---: |
| 3 | **0.8767** | **0.9402** | **0.9601** | **0.9220** |
| 5 | 0.8737 | 0.9355 | 0.9575 | 0.9100 |
| 7 | 0.8657 | 0.9332 | 0.9554 | 0.8966 |
| 11 | 0.8533 | 0.9245 | 0.9508 | 0.8830 |
| 15 | 0.8443 | 0.9161 | 0.9442 | 0.8680 |
| 21 | 0.8391 | 0.9100 | 0.9406 | 0.8496 |

The table shows validation macro F1 from [k_comparison.csv](_evaluation/k_comparison.csv). K = 3 leads all four searches. Smaller K values were not tested, so this is the best value within the tested grid.

<table>
  <tr>
    <td align="center" width="50%"><img src="_plot_result/k_comparison.png" alt="Validation macro F1 by K"></td>
    <td align="center" width="50%"><img src="_plot_result/experiment_comparison.png" alt="Test macro F1 for KNN and baseline"></td>
  </tr>
  <tr>
    <td align="center"><b>K selection</b><br/>Validation macro F1 by number of neighbors.</td>
    <td align="center"><b>KNN and baseline</b><br/>Test macro F1 for each task.</td>
  </tr>
</table>

## Tech Stack

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge&logo=python&logoColor=white)

## Installation on Windows

### 1. Set Up

From the `ML-04-KNN` folder, create a virtual environment with Python 3.10 or a compatible newer version.

```powershell
py -3.10 --version
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
```

### 2. Install

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 3. Dataset

Download the [ECG Heartbeat Categorization Dataset](https://www.kaggle.com/datasets/shayanfazeli/heartbeat) and place the extracted CSV files in `_data/`:

```text
_data/
|-- mitbih_train.csv
|-- mitbih_test.csv
|-- ptbdb_normal.csv
`-- ptbdb_abnormal.csv
```

Raw data is kept outside the repository because of its size. The loader expects no header row and exactly 188 columns per file.

### 4. Run

```powershell
.\.venv\Scripts\python.exe KNN_main.py
```

With an existing environment that has the dependencies installed, use `python KNN_main.py`. The entry point creates output directories and overwrites generated reports and plots on each run. KNN searches on the full dataset may take time and substantial memory.

## Summary

KNN improves test macro F1 over the majority baseline in all four experiments. The MIT-BIH binary task reaches 97.76% accuracy and 0.9596 macro F1. The five-class task has 97.37% accuracy and 0.8640 macro F1, highlighting the challenge of less frequent classes. PTB binary classification reaches 91.72% accuracy and 0.8986 macro F1.

These results describe the supplied heartbeat segments and split strategy. Patient-level evaluation, external validation and additional K values would help assess generalization.

## References

- [ECG Heartbeat Categorization Dataset, Kaggle](https://www.kaggle.com/datasets/shayanfazeli/heartbeat)
- [MIT-BIH Arrhythmia Database, PhysioNet](https://physionet.org/content/mitdb/1.0.0/)
- [PTB Diagnostic ECG Database, PhysioNet](https://physionet.org/content/ptbdb/1.0.0/)
- [Experiment summary](_evaluation/experiment_summary.csv), [K selection results](_evaluation/k_comparison.csv) and [five-class report](_evaluation/mitbih_five_classes_report.csv)

---

Research | Teaching | Innovation
