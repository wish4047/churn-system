#!/usr/bin/env python3
"""
data_generation.py
Generates a synthetic Telco-like customer churn CSV named data.csv
"""
import numpy as np
import pandas as pd

np.random.seed(42)

n = 5000

customerID = [f"CUST{100000+i}" for i in range(n)]
gender = np.random.choice(["Male","Female"], size=n)
SeniorCitizen = np.random.choice([0,1], size=n, p=[0.85,0.15])
Partner = np.random.choice(["Yes","No"], size=n, p=[0.4,0.6])
Dependents = np.random.choice(["Yes","No"], size=n, p=[0.3,0.7])
tenure = np.random.randint(0,72,size=n)  # months
PhoneService = np.random.choice(["Yes","No"], size=n, p=[0.9,0.1])
MultipleLines = np.random.choice(["Yes","No","No phone service"], size=n, p=[0.2,0.7,0.1])
InternetService = np.random.choice(["DSL","Fiber optic","No"], size=n, p=[0.4,0.45,0.15])
OnlineSecurity = np.random.choice(["Yes","No","No internet service"], size=n, p=[0.25,0.6,0.15])
OnlineBackup = np.random.choice(["Yes","No","No internet service"], size=n, p=[0.25,0.6,0.15])
DeviceProtection = np.random.choice(["Yes","No","No internet service"], size=n, p=[0.25,0.6,0.15])
TechSupport = np.random.choice(["Yes","No","No internet service"], size=n, p=[0.2,0.65,0.15])
StreamingTV = np.random.choice(["Yes","No","No internet service"], size=n, p=[0.3,0.55,0.15])
StreamingMovies = np.random.choice(["Yes","No","No internet service"], size=n, p=[0.3,0.55,0.15])
Contract = np.random.choice(["Month-to-month","One year","Two year"], size=n, p=[0.55,0.25,0.2])
PaperlessBilling = np.random.choice(["Yes","No"], size=n, p=[0.6,0.4])
PaymentMethod = np.random.choice(["Electronic check","Mailed check","Bank transfer (automatic)","Credit card (automatic)"], size=n)

MonthlyCharges = np.round(np.random.uniform(20,120,size=n) + (InternetService=="Fiber optic")*10,2)
TotalCharges = np.round(MonthlyCharges * tenure + np.random.uniform(-10,100,size=n),2)
TotalCharges = np.where(tenure==0, 0.0, TotalCharges)

# Generate churn probability influenced by tenure, contract, MonthlyCharges, internetservice
churn_prob = (
    0.3*(Contract=="Month-to-month").astype(float) +
    0.2*(tenure<6).astype(float) +
    0.15*(InternetService=="Fiber optic").astype(float) +
    0.0008*(MonthlyCharges) +
    np.random.normal(0,0.05,size=n)
)
churn_prob = 1/(1+np.exp(- (churn_prob*3 - 1.5)))  # sigmoid transform to 0-1
Churn = np.where(np.random.rand(n) < churn_prob, "Yes", "No")

df = pd.DataFrame({
    "customerID": customerID,
    "gender": gender,
    "SeniorCitizen": SeniorCitizen,
    "Partner": Partner,
    "Dependents": Dependents,
    "tenure": tenure,
    "PhoneService": PhoneService,
    "MultipleLines": MultipleLines,
    "InternetService": InternetService,
    "OnlineSecurity": OnlineSecurity,
    "OnlineBackup": OnlineBackup,
    "DeviceProtection": DeviceProtection,
    "TechSupport": TechSupport,
    "StreamingTV": StreamingTV,
    "StreamingMovies": StreamingMovies,
    "Contract": Contract,
    "PaperlessBilling": PaperlessBilling,
    "PaymentMethod": PaymentMethod,
    "MonthlyCharges": MonthlyCharges,
    "TotalCharges": TotalCharges,
    "Churn": Churn
})

df.to_csv("data.csv", index=False)
print("Saved synthetic dataset to data.csv (rows=%d)"%len(df))
