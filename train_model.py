#!/usr/bin/env python3
"""
train_model.py
Trains a RandomForestClassifier on data.csv and saves model.pkl and metrics.json
"""
import os, json
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, accuracy_score
import joblib

DATA_PATH = "data.csv"

if not os.path.exists(DATA_PATH):
    print("data.csv not found. Run data_generation.py to create a synthetic dataset.")
    raise SystemExit(1)

df = pd.read_csv(DATA_PATH)
# Basic preprocessing: drop customerID, fill missing
if "customerID" in df.columns:
    df = df.drop(columns=["customerID"])
df = df.fillna(0)

# target
y = (df["Churn"] == "Yes").astype(int)
X = df.drop(columns=["Churn"])

# identify numeric and categorical
num_cols = X.select_dtypes(include=["int64","float64"]).columns.tolist()
cat_cols = X.select_dtypes(include=["object","category"]).columns.tolist()

# build pipeline
preprocessor = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore", sparse=False), cat_cols)
], remainder="passthrough")

clf = Pipeline([
    ("pre", preprocessor),
    ("model", RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1))
])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)

acc = accuracy_score(y_test, y_pred)
report = classification_report(y_test, y_pred, output_dict=True)

print(f"Accuracy on test set: {acc:.4f}")
with open("metrics.json","w") as f:
    json.dump({"accuracy": acc, "report": report}, f, indent=2)

joblib.dump(clf, "model.pkl")
print("Saved model to model.pkl and metrics to metrics.json")
