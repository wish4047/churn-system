
# Customer Churn Prediction - SIP Ready Repo

This is a ready-to-run Data Science mini-project aimed to serve as a Summer Internship Project (SIP).
It trains a basic churn prediction model on a synthetic Telco-like dataset (auto-generated if real data is not provided).
Designed to be quick to run so you can get back to CDS/AFCAT study quickly.

## Contents
- `data_generation.py` : Generates a synthetic telco-like dataset (`data.csv`) if you don't have a real one.
- `train_model.py` : Trains a RandomForest model on `data.csv` and saves `model.pkl`.
- `predict.py` : Loads `model.pkl` and shows sample predictions.
- `notebook.ipynb` : Starter Jupyter notebook (basic steps documented).
- `SIP_report_template.md` : 20-point SIP report template you can copy into your college report.
- `requirements.txt` : Python dependencies.

## Quick start
1. Create virtualenv:
   ```bash
   python -m venv venv
   source venv/bin/activate    # on Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```

2. Generate data (optional — generates `data.csv`):
   ```bash
   python data_generation.py
   ```

3. Train model:
   ```bash
   python train_model.py
   ```
   This creates `model.pkl` and `metrics.json`.

4. Run a demo prediction:
   ```bash
   python predict.py
   ```

## Notes
- If you already have the Telco Customer Churn CSV from Kaggle, place it as `data.csv` in the project root. The code will detect it and use it.
- The generated dataset is synthetic but realistic enough for demonstration and report-writing.
- Use `notebook.ipynb` to explore results visually.

Good luck with your SIP — and best of luck with CDS & AFCAT prep. If you want, I can also:
- Push this to a real GitHub repo (I can't on your behalf) — I will give you `git` commands to run.
- Expand the notebook with EDA and plots.
