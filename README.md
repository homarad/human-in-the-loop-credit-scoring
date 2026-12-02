# Human-in-the-Loop Credit Score Classification

Can a credit scoring model get better by asking humans about the cases it is unsure of? This project trains a Random Forest classifier, routes its low-confidence predictions to (simulated) human review, retrains on the reviewed data, and compares that against an active learning approach.

> Team project (Group Beta) for the Research Methods and Scientific Work module, MSc Data Science, AI and Digital Business, Gisma University of Applied Sciences, 2026. Notebook: `Credit_Score_Train_Model_Final.ipynb`.

## Why

In credit and risk decisions (KYC, lending, fraud), a wrong automated decision is costly, but reviewing every case by hand does not scale. Sending only uncertain cases to people is a common middle ground. This project measures what that buys, and also looks at **severe errors**: rating a *Good* customer as *Poor*, or the reverse.

## Data

[Credit Score Classification (Kaggle)](https://www.kaggle.com/datasets/parisrohan/credit-score-classification): 100,000 customer records with 27 columns and a three-class target, **Good, Standard, Poor**. The data is not included here. Download `train.csv` from Kaggle and update the path in the notebook.

## Approach

1. **Feature engineering:** added a `debt_to_income` ratio (outstanding debt ÷ annual income) and dropped identifiers and free-text columns.
2. **Preprocessing:** one-hot encoding for categorical features and standard scaling for numerical ones, in a scikit-learn `ColumnTransformer`.
3. **Split:** 60% train, 20% validation, 20% test.
4. **Baseline:** Random Forest (100 trees) trained on the training set.
5. **Confidence routing:** the model's confidence is its highest class probability. Validation predictions below **τ = 0.7** (6,778 of 20,000) go to a simulated human reviewer who is right 95% of the time; confident predictions keep the model's label.
6. **HITL model:** retrained on train + reviewed validation data.
7. **Active learning model:** retrained with the uncertain validation samples and their true labels.
8. **Evaluation:** accuracy, a custom *severe misclassification rate* (Good ↔ Poor), accuracy on low-confidence cases, and per-class precision, recall and F1.

## Results (test set, 20,000 records)

| Metric | Baseline | HITL | Active learning |
|---|---|---|---|
| Overall accuracy | 81.9% | 83.2% | **83.6%** |
| Severe misclassification rate | 0.29% | 0.32% | **0.25%** |
| Accuracy on low-confidence cases | 64.8% | 66.0% | **69.8%** |
| Severe misclassification, low-confidence cases | 0.90% | 1.16% | **0.76%** |

## Findings

- **Active learning worked best:** highest accuracy, and it cut severe Good ↔ Poor errors by about 14% overall and about 16% on hard cases.
- **HITL improved accuracy but slightly increased severe errors.** The confident model predictions that were fed back as labels add noise, which suggests human review should also sample some confident cases, not only uncertain ones.
- Accuracy alone hides the errors that matter most in credit decisions, so a cost-aware metric such as the severe misclassification rate is worth tracking alongside it.

## Next steps

- Plot accuracy against human review workload for different thresholds τ
- Calibrate probabilities before using them as confidence scores
- Weight severe errors in training (cost-sensitive learning)

## Tech stack

Python · pandas · NumPy · scikit-learn · Matplotlib · Seaborn · Google Colab
