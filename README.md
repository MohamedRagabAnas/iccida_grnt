# Hotel Booking Cancellation Benchmark

This project compares traditional machine learning, a multilayer perceptron (MLP), and graph neural networks (GNNs) for predicting hotel booking cancellations. It tests whether connecting similar bookings improves prediction on a later booking cohort. The target is `is_canceled`, where `1` means the booking was cancelled.

The full workflow and saved results are in [Hotel_Booking_Cancellation_GNN_Benchmark.ipynb](Hotel_Booking_Cancellation_GNN_Benchmark.ipynb). Cell 12 contains the final test evaluation.

## Run the notebook

From the repository root, create a virtual environment and start JupyterLab. The saved notebook uses Python 3.12.10. The benchmark is configured to run on CPU.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install jupyterlab numpy pandas matplotlib seaborn scipy scikit-learn joblib threadpoolctl torch torch-geometric xgboost
python -m jupyterlab Hotel_Booking_Cancellation_GNN_Benchmark.ipynb
```

Select the Python kernel from the virtual environment and run all 12 cells in order. Keep all four CSVs together in the repository root, `data/`, or `datasets/`. A fresh run trains the model configurations and runs the ablation and bootstrap analyses. Compatible checkpoints from earlier runs can be reused.

## Input data

| File | Rows | Contents |
| --- | ---: | --- |
| [hotel_bookings_with_booking_id.csv](hotel_bookings_with_booking_id.csv) | 119,390 | City and resort hotel reservations, with a unique booking ID and cancellation outcome |
| [lisbon_weather_2015_2017.csv](lisbon_weather_2015_2017.csv) | 793 | Daily weather observations for Lisbon |
| [algarve_weather_2015_2017.csv](algarve_weather_2015_2017.csv) | 793 | Daily weather observations for the Algarve |
| [lisbon_events_original_preserved.csv](lisbon_events_original_preserved.csv) | 3,133 | Lisbon event records before cleaning |

## Benchmark design

1. Clean and join weather and event records by scheduled arrival date and hotel location for exploratory analysis. The models use 16 booking-time predictors covering lead time, stay length, party size, calendar details, hotel, meal plan, and reserved room type. Historical weather, event records, and outcome fields are excluded from model inputs.
2. Split bookings chronologically by estimated booking date, calculated as arrival date minus lead time. Apply stay-based eligibility rules to allow outcomes to become available and leave a 180-day gap after the validation booking window. The resulting cohorts contain 39,312 training, 8,533 validation, and 17,769 test bookings. Fit preprocessing on the training cohort.
3. Compare logistic regression, decision tree, random forest, XGBoost, an MLP, and five GNNs (GCN, GraphSAGE, GAT, GIN, and GATv2). The GNNs use an inductive nearest-neighbour graph built from preprocessed booking features. Validation and test bookings receive edges from training neighbours. The GraphSAGE ablation compares random edges, no edges, and neighbourhood sizes of 3, 5, 10, and 15.
4. Select model configurations by validation ROC-AUC and classification thresholds by validation F1 across three seeds (42, 123, and 2027). Evaluate the selected models and thresholds on the test cohort and estimate uncertainty with 1,000 paired bootstrap resamples of booking weeks.

## Saved test results

These scores are means across the three seeds. F1 uses the thresholds selected on validation data.

| Model | ROC-AUC | Average precision | F1 |
| --- | ---: | ---: | ---: |
| XGBoost | 0.6606 | 0.3985 | 0.5208 |
| Random Forest | 0.6585 | 0.3976 | 0.5201 |
| Decision Tree | 0.6462 | 0.3819 | 0.5241 |
| MLP | 0.6333 | 0.3868 | 0.4923 |
| Logistic Regression | 0.6295 | 0.3787 | 0.4881 |
| GraphSAGE | 0.6221 | 0.3798 | 0.4874 |
| GCN | 0.6150 | 0.3721 | 0.4862 |
| GIN | 0.6098 | 0.3702 | 0.4760 |
| GATv2 | 0.6087 | 0.3701 | 0.4832 |
| GAT | 0.6072 | 0.3645 | 0.4760 |

XGBoost had the highest ROC-AUC and average precision, and the decision tree had the highest F1. The MLP scored higher than all five GNNs on each of these metrics. The notebook records prior inspection of the test cohort, which limits its use as an independent confirmation of these findings.

## Generated outputs

| Path | Contents |
| --- | --- |
| `hotel_benchmark_final/` | Cleaned and merged data, quality reports, exploratory figures, and feature audit |
| `hotel_benchmark_corrected/final_experiments/` | Cohort definitions, fitted preprocessing, graphs, trained models, checkpoints, and experiment logs |
| `hotel_benchmark_corrected/final_experiments/results/test_evaluation/` | Final metrics, ablation summaries, bootstrap intervals, and evaluation curves |
| `hotel_benchmark_corrected/final_experiments/predictions/test/` | Booking-level test predictions for the main benchmark and graph ablations |
