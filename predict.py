#!/usr/bin/env python3
"""
predict.py
Loads model.pkl and makes predictions for a small sample.
"""
import joblib
import pandas as pd
import numpy as np

if not os.path.exists("model.pkl"):
    print("model.pkl not found. Run train_model.py first.")
    raise SystemExit(1)

model = joblib.load("model.pkl")

# Create sample inputs (3 rows)
sample = pd.DataFrame([
    {
        "gender":"Male","SeniorCitizen":0,"Partner":"No","Dependents":"No","tenure":2,"PhoneService":"Yes",
        "MultipleLines":"No","InternetService":"Fiber optic","OnlineSecurity":"No","OnlineBackup":"No",
        "DeviceProtection":"No","TechSupport":"No","StreamingTV":"Yes","StreamingMovies":"Yes",
        "Contract":"Month-to-month","PaperlessBilling":"Yes","PaymentMethod":"Electronic check",
        "MonthlyCharges":89.10,"TotalCharges":178.2
    },
    {
        "gender":"Female","SeniorCitizen":0,"Partner":"Yes","Dependents":"Yes","tenure":24,"PhoneService":"Yes",
        "MultipleLines":"Yes","InternetService":"DSL","OnlineSecurity":"Yes","OnlineBackup":"Yes",
        "DeviceProtection":"Yes","TechSupport":"Yes","StreamingTV":"No","StreamingMovies":"No",
        "Contract":"Two year","PaperlessBilling":"No","PaymentMethod":"Credit card (automatic)",
        "MonthlyCharges":49.5,"TotalCharges":1188.0
    },
    {
        "gender":"Male","SeniorCitizen":1,"Partner":"No","Dependents":"No","tenure":0,"PhoneService":"No",
        "MultipleLines":"No phone service","InternetService":"No","OnlineSecurity":"No internet service","OnlineBackup":"No internet service",
        "DeviceProtection":"No internet service","TechSupport":"No internet service","StreamingTV":"No internet service","StreamingMovies":"No internet service",
        "Contract":"Month-to-month","PaperlessBilling":"Yes","PaymentMethod":"Mailed check",
        "MonthlyCharges":0.0,"TotalCharges":0.0
    }
])

pred = model.predict(sample)
probs = model.predict_proba(sample)[:,1]
out = sample.copy()
out["churn_pred"] = pred
out["churn_prob"] = probs
print(out[["tenure","MonthlyCharges","Contract","churn_pred","churn_prob"]])
