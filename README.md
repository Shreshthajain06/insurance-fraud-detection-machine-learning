# Auto Insurance Fraud Detection Web App

A complete end-to-end machine learning project for **auto insurance fraud detection** with:
- dataset download helper
- preprocessing pipeline
- model comparison (Logistic Regression, KNN, SVM, Decision Tree, Random Forest, Gradient Boosting, AdaBoost, Extra Trees)
- model evaluation reports
- best model selection and saving
- beautiful Flask web interface inspired by modern dark insurance dashboards

## Project Structure

```text
insurance_fraud_project/
│
├── app.py
├── requirements.txt
├── README.md
├── artifacts/
│   ├── best_model.joblib
│   ├── model_comparison.csv
│   └── metrics_summary.json
│
├── src/
│   ├── config.py
│   ├── data_download.py
│   ├── train.py
│   └── predict.py
│
├── templates/
│   └── index.html
│
└── static/
    ├── css/
    │   └── style.css
    └── js/
        └── main.js
```

## Dataset
This project is designed around a popular public auto insurance fraud dataset from Kaggle with fields such as:
- policy information
- insured information
- incident details
- vehicle information
- claim amounts
- target column: `fraud_reported`

Recommended dataset:
- **Vehicle Insurance Claim Fraud Detection** on Kaggle. citeturn0search0
- Related public versions of the same/very similar auto insurance claims dataset also appear on Kaggle and in research discussions. citeturn0search2turn0search6

## How to Run

### 1. Create virtual environment
```bash
python -m venv venv
```

### 2. Activate environment
**Windows**
```bash
venv\Scripts\activate
```

**Mac/Linux**
```bash
source venv/bin/activate
```

### 3. Install packages
```bash
pip install -r requirements.txt
```

### 4. Download dataset
You can either:
- manually download the CSV from Kaggle and place it inside `data/`
- or use the helper script in `src/data_download.py`

### 5. Train all models
```bash
python src/train.py --data data/insurance_claims.csv
```

### 6. Start the website
```bash
python app.py
```

Then open:
```text
http://127.0.0.1:5000
```

## Notes
- Accuracy above 80% is often achievable on this dataset with tree-based ensembles, but the exact score depends on the dataset version, preprocessing, and train/test split.
- For imbalanced fraud data, do not judge only by accuracy. Also check **precision, recall, F1-score, and ROC-AUC**.

## Suggested Submission Flow
1. Download dataset
2. Train all models
3. Compare models
4. Save best model
5. Run Flask app
6. Show prediction demo in your PPT/video

