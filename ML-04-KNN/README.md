# ML-04-KNN

K-nearest neighbors experiments for ECG heartbeat classification using MIT-BIH and PTB data.

## Project structure

- `KNN_main.py` — entry point
- `_code/` — data preparation, training, and plotting
- `_evaluation/` — evaluation reports and comparisons
- `_plot_result/` — generated figures
- `_result/` — generated splits and predictions

## Run locally

Install dependencies with `python -m pip install -r requirements.txt`.

Place the following headerless CSV files in `_data/` before running:

- `mitbih_train.csv`
- `mitbih_test.csv`
- `ptbdb_normal.csv`
- `ptbdb_abnormal.csv`

Each row contains 187 signal values followed by a label. The raw datasets are kept outside this repository because of their size.

Run `python KNN_main.py` from this folder to regenerate the results.
