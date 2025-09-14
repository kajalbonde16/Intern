from __future__ import annotations
import numpy as np
import pandas as pd

# Simple harmonic regression on fixed constituents
CONSTS = {
    "M2": 12.42, "S2": 12.00, "N2": 12.66, "K1": 23.93, "O1": 25.82, "K2": 11.97, "P1": 24.07
}

def design_matrix(t_hours: np.ndarray):
    Xs = [np.ones_like(t_hours)]
    for name, period in CONSTS.items():
        w = 2*np.pi/period
        Xs.append(np.sin(w*t_hours))
        Xs.append(np.cos(w*t_hours))
    return np.column_stack(Xs)

def fit(ts: pd.Series, y: pd.Series):
    t0 = ts.iloc[0]
    hours = (ts - t0).dt.total_seconds().values/3600.0
    X = design_matrix(hours)
    beta, *_ = np.linalg.lstsq(X, y.values, rcond=None)
    return {"t0": t0, "beta": beta}

def predict(model, ts: pd.Series):
    hours = (ts - model["t0"]).dt.total_seconds().values/3600.0
    X = design_matrix(hours)
    return X @ model["beta"]
