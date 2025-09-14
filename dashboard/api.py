from __future__ import annotations
from fastapi import FastAPI
import pandas as pd, json, joblib
from tides import harmonics

app = FastAPI(title="CoastGuard API")

@app.get("/health")
def health():
    return {"status":"ok"}

@app.get("/tide/{station_id}")
def tide(station_id: str, horizon: int = 72):
    # Load artifacts
    meta = json.load(open("data/processed/models/meta.json"))
    gbm = joblib.load("data/processed/models/gbm_residual.joblib")
    base = joblib.load("data/processed/models/harmonics.pkl")
    df = pd.read_parquet("data/processed/tide_features.parquet")
    last = df["datetime"].iloc[-1]
    times = pd.date_range(last, periods=horizon+1, freq="H")[1:]
    X_last = df.iloc[-1][meta["features"]].values
    Xf = pd.DataFrame([X_last]*horizon, columns=meta["features"]).values
    y = harmonics.predict(base, times) + gbm.predict(Xf)
    out = [{"datetime": str(t), "wl_p50": float(v)} for t, v in zip(times, y)]
    return {"station_id": station_id, "forecast": out}
