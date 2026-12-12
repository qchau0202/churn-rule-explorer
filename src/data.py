"""Dataset loading and preparation (mirrors the notebook, Section 2)."""
from pathlib import Path
import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
ADDON = ["MultipleLines", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
         "TechSupport", "StreamingTV", "StreamingMovies"]

DATASETS = {
    "Telco": "IBM Telco sample data (fictional provider, 7,043 customers)",
    "mlc_churn": "Telecom usage data (artificial, 5,000 customers)",
    "Bank": "Bank customer data (unverified origin, 10,000 customers)",
}


def _prep(df, target, pos, drop=()):
    y = (df[target].astype(str) == pos).values.astype(int)
    return df.drop(columns=[target, *drop]).copy(), y


def load(name: str):
    """Return (X, y) with y = 1 for churners."""
    if name == "Telco":
        t = pd.read_csv(DATA_DIR / "telco.csv")
        t["TotalCharges"] = pd.to_numeric(t.TotalCharges, errors="coerce").fillna(0)
        for c in ADDON:
            t[c] = t[c].replace({"No internet service": "No", "No phone service": "No"})
        t["SeniorCitizen"] = t.SeniorCitizen.map({0: "No", 1: "Yes"})
        return _prep(t, "Churn", "Yes", ["customerID", "TotalCharges"])
    if name == "mlc_churn":
        m = pd.read_csv(DATA_DIR / "mlc_churn.csv")
        return _prep(m, "churn", "yes", [c for c in m if c.endswith("_charge")])
    if name == "Bank":
        return _prep(pd.read_csv(DATA_DIR / "bank.csv"), "Exited", "1")
    raise ValueError(name)
