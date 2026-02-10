# 🔍 Fraud Detection System using Machine Learning

An end-to-end machine learning pipeline for detecting fraudulent transactions on the IEEE-CIS Fraud Detection dataset. The system processes 590K+ transactions with 202 features, trains and compares 8 classification models, and delivers a production-ready prediction pipeline achieving **0.954 ROC-AUC**.

![Python](https://img.shields.io/badge/Python-3.9+-blue?logo=python)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-orange?logo=scikit-learn)
![XGBoost](https://img.shields.io/badge/XGBoost-Optimized-green)
![License](https://img.shields.io/badge/License-MIT-green)

---

## Architecture

```
┌──────────────┐     ┌──────────────┐     ┌──────────────┐     ┌──────────────┐
│  Raw Dataset │────▶│  Preprocess   │────▶│   Feature    │────▶│    SMOTE     │
│  590K rows   │     │  8.7M NaNs    │     │ Engineering  │     │  Balancing   │
│  202 features│     │  fixed        │     │  15+ new     │     │  27:1 → 2:1  │
└──────────────┘     └──────────────┘     └──────────────┘     └──────┬───────┘
                                                                       │
┌──────────────┐     ┌──────────────┐     ┌──────────────┐     ┌──────▼───────┐
│  Prediction  │◀────│  Threshold   │◀────│ Hyperparameter│◀────│  Train 8     │
│  Pipeline    │     │  Tuning      │     │   Tuning     │     │  Models      │
└──────────────┘     └──────────────┘     └──────────────┘     └──────────────┘
```

---

## Results

### Model Comparison (8 Models)

| Rank | Model | ROC-AUC | F1-Score | Training Time |
|------|-------|---------|----------|---------------|
| 🥇 | **XGBoost (Tuned + FE)** | **0.9535** | **0.7024** | 69s |
| 🥈 | XGBoost (Tuned) | 0.9531 | 0.6852 | 43s |
| 🥉 | Random Forest | 0.9430 | 0.6709 | 117s |
| 4 | XGBoost (Default) | 0.9181 | 0.5992 | 17s |
| 5 | LightGBM | 0.8986 | 0.5186 | 13s |
| 6 | Gradient Boosting | 0.8687 | 0.4481 | 699s |
| 7 | AdaBoost | 0.8464 | 0.3453 | 304s |
| 8 | Logistic Regression | 0.8207 | 0.1680 | 191s |

### Final Model Performance (XGBoost Tuned + Feature Engineered)

| Metric | Default Threshold (0.5) | Optimized Threshold |
|--------|------------------------|-------------------- |
| **ROC-AUC** | 0.9535 | 0.9535 |
| **Recall** | 0.5732 | **0.6436** |
| **Precision** | 0.8528 | 0.7730 |
| **F1-Score** | 0.6856 | **0.7024** |
| **Accuracy** | 0.9816 | 0.9809 |

---

## Key Features

- **Comprehensive Preprocessing**: Resolved 8.7M hidden missing values caused by a pandas `float32` + `inplace=True` compatibility issue
- **Class Imbalance Handling**: SMOTE oversampling to address 27:1 class ratio
- **8 Model Comparison**: Logistic Regression, Random Forest, Gradient Boosting, XGBoost, LightGBM, AdaBoost, Naive Bayes, Decision Tree
- **Hyperparameter Tuning**: Memory-safe manual grid search for XGBoost optimization
- **Feature Engineering**: 15+ engineered features including frequency encoding, log transforms, aggregation statistics, and null count features
- **Threshold Optimization**: Precision-recall tradeoff analysis for optimal fraud detection threshold
- **Production Pipeline**: Saved model with `predict_fraud()` function returning probability, risk level, and allow/block recommendation

---

## Dataset

**IEEE-CIS Fraud Detection Dataset**

| Property | Value |
|----------|-------|
| Total Transactions | 590,528 |
| Features | 202 (original) → 150 (after engineering + correlation removal) |
| Fraud Rate | 3.5% (highly imbalanced) |
| Class Ratio | 27.58 : 1 |

### Feature Groups
- **Transaction features**: TransactionAmt, TransactionDT, ProductCD
- **Card features**: card1-card6 (card type, issuing bank, etc.)
- **Address features**: addr1, addr2
- **Email features**: P_emaildomain, R_emaildomain
- **Vesta features**: V1-V339 (engineered numeric features)
- **C features**: C1-C14 (counting features)
- **D features**: D1-D15 (timedelta features)

---

## Project Pipeline

### 1. Data Loading & EDA
- Loaded parquet dataset (590K rows, 202 columns)
- Identified target variable (`isFraud`)
- Analyzed class distribution, correlations, and feature distributions
- Visualized fraud vs non-fraud patterns

### 2. Data Preprocessing
- **Categorical Encoding**: Label encoded 5 categorical columns with NaN → "Missing" handling
- **Missing Value Imputation**: Fixed 8.7M NaN values using median imputation with reassignment (discovered `inplace=True` silently fails on `float32` columns)
- **Correlation Removal**: Dropped 62 features with >0.95 correlation

### 3. Feature Engineering
- **Log Transform**: Log-scaled transaction amount for better distribution
- **Binning**: Quantile-based bins for transaction amount
- **Frequency Encoding**: Card and email domain frequency features
- **Aggregation Features**: Mean, std, null counts for V, C, and D feature groups
- **Null Count Feature**: Total missing values per transaction as a fraud indicator

### 4. Class Imbalance Handling
- Applied SMOTE with `sampling_strategy=0.5`
- Fraud samples: 16,530 → 227,946 in training data

### 5. Model Training & Comparison
- Trained 8 classification models
- Evaluated using Accuracy, Precision, Recall, F1-Score, ROC-AUC
- Generated ROC curves and Precision-Recall curves for all models

### 6. Hyperparameter Tuning
- Memory-safe manual search (6 configurations)
- Best parameters: `max_depth=10, learning_rate=0.1, n_estimators=200, subsample=0.9`
- XGBoost improved from 0.918 to 0.953 ROC-AUC

### 7. Threshold Optimization
- Analyzed precision-recall tradeoff across all thresholds
- Selected optimal threshold maximizing F1-Score
- Recall improved from 57% to 64% with threshold tuning

### 8. Prediction Pipeline
- Exported model, scaler, and encoders as `.pkl` files
- Created `predict_fraud()` function for production use
- Returns: fraud probability, risk level (LOW/MEDIUM/HIGH/CRITICAL), recommendation (ALLOW/BLOCK)

---

## Prediction Pipeline

```python
import joblib

# Load saved model
model = joblib.load('fraud_detection_model.pkl')
scaler = joblib.load('fraud_detection_scaler.pkl')

# Example prediction
result = predict_fraud(transaction_data)

# Output:
# {
#     "is_fraud": False,
#     "fraud_probability": 0.0094,
#     "risk_level": "LOW",
#     "threshold_used": 0.35,
#     "recommendation": "ALLOW"
# }
```

---

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Language | Python 3.9+ |
| ML Framework | scikit-learn, XGBoost, LightGBM |
| Data Processing | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn, Plotly |
| Imbalanced Learning | imbalanced-learn (SMOTE) |
| Model Persistence | Joblib |

---

## Setup & Usage

### Prerequisites
```bash
pip install pandas numpy scikit-learn xgboost lightgbm imbalanced-learn matplotlib seaborn plotly joblib
```

### Run the Notebook
```bash
jupyter notebook fraud_detection.ipynb
```

### Use the Prediction Pipeline
```python
from fraud_pipeline import predict_fraud

transaction = {
    "TransactionAmt": 150.00,
    "card1": 1234,
    "card2": 321,
    # ... other features
}

result = predict_fraud(transaction)
print(f"Fraud Risk: {result['risk_level']}")
print(f"Probability: {result['fraud_probability']:.2%}")
print(f"Action: {result['recommendation']}")
```

---

## Project Structure

```
fraud-detection-ml/
├── fraud_detection.ipynb           # Main notebook (full pipeline)
├── fraud_detection_model.pkl       # Trained XGBoost model
├── fraud_detection_scaler.pkl      # RobustScaler
├── fraud_detection_encoders.pkl    # Label encoders
├── README.md
├── .gitignore
└── ieee_fraud_detection.parquet    # Dataset (not included)
```

---

## Key Learnings & Challenges

1. **Silent Preprocessing Failure**: Discovered that `pandas.fillna(inplace=True)` silently fails on `float32` columns — 8.7M NaN values passed through undetected. Fixed by using reassignment (`df[col] = df[col].fillna(val)`) instead.

2. **Memory Constraints**: SMOTE expanded training data to 683K rows, causing `MemoryError` during cross-validation. Solved with memory-safe manual hyperparameter search.

3. **Threshold Matters**: Default 0.5 threshold is suboptimal for imbalanced fraud detection. Tuning the threshold improved recall from 57% to 64% with acceptable precision trade-off.

4. **Feature Engineering Impact**: Engineered features (frequency encoding, aggregations, null counts) provided marginal but consistent improvement, confirming the base Vesta features were already well-engineered.

---

## Future Improvements

- [ ] DynamoDB/PostgreSQL for storing predictions
- [ ] REST API wrapper (FastAPI/Flask) for real-time predictions
- [ ] Cost-based evaluation (weight errors by transaction amount)
- [ ] Ensemble/stacking of top 3 models
- [ ] SHAP explainability for individual predictions
- [ ] Real-time monitoring dashboard
- [ ] A/B testing framework for threshold optimization

---

## License

MIT License
