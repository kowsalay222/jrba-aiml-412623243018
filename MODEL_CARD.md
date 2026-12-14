
# Model Card – Malligai Fibernet Customer Churn Prediction

## 1. What the Model Does

This project predicts whether a broadband customer is likely to leave Malligai Fibernet. It helps the company identify customers who may need retention support. Four machine learning models were compared: Dummy Classifier, Logistic Regression, Balanced Logistic Regression and Decision Tree. A separate leakage experiment was also performed.

## 2. Data

The model uses 600 cleaned customer records. The target column is churned, where 1 represents a customer who left and 0 represents a customer who stayed. Eight features are used: tenure, monthly fee, average speed, outages, support calls, late payments, plan and payment mode. Customer ID, area, area type and final bill raised are excluded from the normal model features. Missing numerical values are handled using median imputation inside the training pipeline.

## 3. Results

| Model | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Baseline | 0.733 | 0.000 | 0.000 | 0.000 |
| Logistic Regression | 0.800 | 0.750 | 0.375 | 0.500 |
| Balanced Logistic Regression | 0.680 | 0.429 | 0.600 | 0.500 |
| Decision Tree | 0.747 | 0.571 | 0.200 | 0.296 |
| Leakage experiment | 0.993 | 1.000 | 0.975 | 0.987 |

Balanced Logistic Regression achieved a cross-validation F1 score of 0.527 ± 0.055.

## 4. Fairness Check

The balanced logistic model was evaluated across rural and urban customers. Rural recall was 0.500, while urban recall was 0.682. This indicates that the model misses a larger proportion of actual rural churners. The difference needs further investigation before using the model for customer retention decisions.

## 5. Limitations and Safe Use

The model is trained on a limited dataset of 600 customers, so its predictions may not generalize to other customer populations. The leakage experiment achieved unusually high performance because final_bill_raised contains information related to the outcome. This feature must not be used in the real prediction model. The model should support human decision-making rather than automatically deciding customer offers. Performance and fairness should be monitored using new customer data.
