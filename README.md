# Breast Cancer Classification

An educational comparison of Logistic Regression and RBF-kernel SVM for classifying Wisconsin Diagnostic Breast Cancer records as benign or malignant.

**Python · scikit-learn · PCA · SVM**

## Dataset

The WDBC dataset contains 569 observations and 30 numeric cell-nucleus features. Malignant is the positive class. Files: `wdbc.data` and `wdbc.names`.

## Methodology

1. Inspect data quality, class distributions and feature correlations.
2. Perform a stratified 80/20 train/test split (seed 42).
3. Estimate the number of PCA components needed for 95% explained variance using training data.
4. Compare pipelines consisting of StandardScaler, PCA and a class-balanced classifier.
5. Report five-fold stratified cross-validation recall on training data and held-out accuracy, precision, recall and confusion matrices.

## Run locally

```bash
python -m pip install -r requirements.txt
python breast_cancer_classification.py
```

Run from the repository root. The script displays a PCA variance plot and prints evaluation results.

## Limitations and next steps

- Compare performance with and without PCA.
- Use PCA(n_components=0.95) inside cross-validation so component selection occurs separately in each fold.
- Add ROC-AUC, confidence intervals and a saved evaluation report.

**Research and learning only.** This model has not been clinically validated and is not a diagnostic tool.

Dataset reference: [UCI Breast Cancer Wisconsin (Diagnostic)](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic).
