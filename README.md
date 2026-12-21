# Machine Failure Prediction

An end-to-end supervised machine learning project for industrial predictive maintenance.

**Samrudhi Katariya | Computer Engineering | Machine Learning**

## Problem statement

Unplanned machine failure can interrupt production. Can operating measurements help identify records associated with failure? This project investigates that binary classification problem using the synthetic AI4I predictive maintenance dataset. It is not a time-to-failure forecast or a production safety system.

## Dataset and methodology

- 10,000 machine-operation records with 339 failure labels (3.39%).
- Six inputs: air temperature, process temperature, rotational speed, torque, tool wear and product type.
- Leakage prevention: remove identifiers and failure-mode outcome flags.
- Stratified 80/20 train/test split; preprocessing inside scikit-learn pipelines.
- Compare a majority-class baseline with class-weighted Logistic Regression, Decision Tree and Random Forest using five-fold stratified cross-validation.
- Select by mean cross-validation F1; evaluate on the held-out set, with a confusion matrix, precision-recall curve and permutation importance.

Dataset: S. Matzka (2020), AI4I 2020 Predictive Maintenance Dataset, UCI Machine Learning Repository, [DOI: 10.24432/C5HS5C](https://doi.org/10.24432/C5HS5C), CC BY 4.0. See [dataset provenance and licensing](data/README.md).

## Results

The recorded evaluation used 2,000 held-out records, including 68 failures (seed 42).

| Classifier | Accuracy | Precision | Recall | F1 | Average precision |
| --- | ---: | ---: | ---: | ---: | ---: |
| Majority baseline | 0.966 | 0.000 | 0.000 | 0.000 | 0.034 |
| Logistic regression | 0.825 | 0.142 | 0.824 | 0.242 | 0.382 |
| Decision tree | 0.932 | 0.315 | 0.853 | 0.460 | 0.648 |
| Random forest | 0.980 | 0.745 | 0.603 | 0.667 | 0.713 |

Random Forest was selected using training-fold F1 (mean 0.607). Although its test accuracy was 97.95%, it correctly identified 41 of 68 failures and missed 27. The Decision Tree caught more failures but generated more false alarms. This is why accuracy alone is insufficient for predictive maintenance.

[Open the executed notebook](Machine_Failure_Prediction.ipynb) to see all code, outputs, charts and an example prediction. The exact evaluation numbers are also in [results](results/).

## Project structure

```text
Machine_Failure_Prediction/
├── Machine_Failure_Prediction.ipynb
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   ├── ai4i2020.csv
│   └── README.md
└── results/
    ├── cross_validation.csv
    ├── test_metrics.csv
    └── summary.json
```

## Run locally on Windows

Extract the entire project folder and open a terminal in that folder. If using an existing virtual environment in PyCharm, you can skip creating a new one.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m jupyterlab
```

Open the notebook in JupyterLab, choose the Python 3 kernel and select **Run > Run All Cells**. Keep the `data` folder alongside the notebook. No website, API key, or deployment is needed. The project was executed with Python 3.12.16 using scikit-learn 1.8.0, pandas 2.2.3, NumPy 2.3.5, Matplotlib 3.10.8 and Seaborn 0.13.2; exact results can vary across dependency versions.

## Limitations

The records are synthetic. The random holdout does not measure future performance on new machinery. Failure scores are not calibrated, and the model was not validated on real sensor streams. A real maintenance system would require cost-sensitive threshold selection, equipment/time-based validation, monitoring, and engineering review. This is an educational classification project, not a deployable maintenance decision system.

## Technologies

Python, Pandas, NumPy, Matplotlib, Seaborn, scikit-learn, Jupyter Notebook.
