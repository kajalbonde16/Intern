from __future__ import annotations
import argparse, json, joblib, pandas as pd, numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error



FEATURES_PATH = "data/processed/tide_features.parquet"
MODEL_DIR = "data/processed/models"

def evaluate():
    df = pd.read_parquet(FEATURES_PATH)
    meta = json.load(open(f"{MODEL_DIR}/meta.json"))
    split = meta["split_index"]
    test = df.iloc[split:]
    gbm = joblib.load(f"{MODEL_DIR}/gbm_residual.joblib")
    base = joblib.load(f"{MODEL_DIR}/harmonics.pkl")
    from . import harmonics
    base_pred = harmonics.predict(base, test["datetime"])
    X = test[meta["features"]].values
    yhat = base_pred + gbm.predict(X)
    rmse = mean_squared_error(test["y"].values, yhat, squared=False)
    mae = mean_absolute_error(test["y"].values, yhat)
    print(f"[EVAL] RMSE={rmse:.3f}  MAE={mae:.3f}")
    # Export a 72h forecast from last timestamp
    horizon = 72
    last = df["datetime"].iloc[-1]
    future_times = pd.date_range(last, periods=horizon+1, freq="H")[1:]
    # For simplicity, reuse last known exogenous features (hold) — replace with real forecast drivers
    last_row = df.iloc[-1]
    Xf = np.tile(last_row[meta["features"]].values, (horizon,1))
    y_base = harmonics.predict(base, future_times)
    y_ml = gbm.predict(Xf)
    fc = pd.DataFrame({"datetime": future_times, "wl_p50": y_base + y_ml})
    fc.to_csv("data/processed/forecast_72h.csv", index=False)
    print("[OK] wrote data/processed/forecast_72h.csv")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--evaluate", action="store_true")
    args = ap.parse_args()
    if args.evaluate:
        evaluate()
