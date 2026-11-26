# Machine-Learning-Projects-
This repository is my machine learning portfolio. I use it to share projects that show how I explore data, build and evaluate models, and explain what the results mean.

## German Credit Risk Classification

I used 1,000 historical German credit records to compare three classifiers: Logistic Regression, Random Forest, and XGBoost. The goal was to see how well each model distinguished records labelled good risk from those labelled bad risk.

### What I did

- Explored the data and kept missing account information in an `unknown` category.
- Built preprocessing pipelines and tuned the models using five-fold stratified cross-validation.
- Evaluated the models on 200 held-out records using ROC-AUC, recall, confusion matrices, and bootstrap confidence intervals.
- Used permutation importance and grouped SHAP plots to examine how features contributed to the models’ predictions.

### What I found

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.715 | 0.517 | 0.750 | 0.612 | 0.771 |
| Random Forest | 0.710 | 0.512 | 0.700 | 0.592 | 0.784 |
| XGBoost | 0.690 | 0.489 | 0.717 | 0.581 | 0.764 |
| Predict “good” for everyone | 0.700 | — | 0.000 | — | — |

The baseline reached 70.0% accuracy by predicting “good” for every record and missed all 60 bad-risk cases. At their default thresholds, the three models identified 42–45 of those 60 cases. This is why I reported bad-risk recall alongside accuracy.

Test ROC-AUC ranged from 0.764 to 0.784. The 95% bootstrap intervals overlapped substantially, so the results gave little basis for ranking the models on this test set.

Shuffling `Checking account` caused the largest drop in test ROC-AUC for all three models. The meaning of missing checking account values remains unconfirmed.

Dashes indicate baseline metrics that I did not report.
### Notebook and data

- [View the project notebook](german_credit_risk.ipynb)
- [German Credit Risk — With Target, Kaggle](https://www.kaggle.com/datasets/kabure/german-credit-data-with-risk)
- [Original Statlog German Credit Data, UCI](https://doi.org/10.24432/C5NC77)

I built this project in Python using pandas, NumPy, scikit-learn, XGBoost, SHAP, Matplotlib, and Seaborn.
