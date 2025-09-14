from __future__ import annotations
import pandas as pd
import numpy as np
import argparse, os, yaml, math

RAW = "data/raw/tide_gauge_sample.csv"
PROC = "data/processed/tide_features.parquet"

def lunar_features(dt: pd.Series):
    # simple proxy: lunar synodic cycle ~ 29.53 days
    hours = (dt - dt.min()).dt.total_seconds() / 3600
    phase = 2*np.pi*hours/(24*29.53)
    return np.sin(phase), np.cos(phase)

def calendar_features(dt: pd.Series):
    hour = dt.dt.hour
    doy = dt.dt.dayofyear
    hour_sin = np.sin(2*np.pi*hour/24)
    hour_cos = np.cos(2*np.pi*hour/24)
    doy_sin = np.sin(2*np.pi*doy/365.25)
    doy_cos = np.cos(2*np.pi*doy/365.25)
    return hour_sin, hour_cos, doy_sin, doy_cos

def make_features(raw_csv: str = RAW, out_path: str = PROC):
    df = pd.read_csv(raw_csv, parse_dates=["datetime"])
    df = df.sort_values("datetime").reset_index(drop=True)
    # Merge engineered features
    ls, lc = lunar_features(df["datetime"])
    hs, hc, dys, dyc = calendar_features(df["datetime"])
    df["lunar_sin"], df["lunar_cos"] = ls, lc
    df["hour_sin"], df["hour_cos"] = hs, hc
    df["doy_sin"], df["doy_cos"] = dys, dyc
    # derive u/v winds from speed/dir if missing
    spd = df.get("wind_speed", pd.Series([0]*len(df)))
    dir_deg = df.get("wind_dir", pd.Series([0]*len(df))) # meteorological
    rad = np.deg2rad(dir_deg)
    # meteorological dir -> convert so that 0° = eastward u positive (approx)
    df["wind_u"] = spd * np.sin(rad)
    df["wind_v"] = spd * np.cos(rad)
    # pressure tendency
    df["pressure"] = df.get("air_pressure_hpa", 1013)
    df["pressure_tendency"] = df["pressure"].diff().fillna(0)
    # crude surge index
    df["surge_idx"] = -0.001*(df["pressure"]-1013) + 0.005*df["wind_u"]
    # target
    df["y"] = df["water_level_m"]
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    df.to_parquet(out_path, index=False)
    print(f"[OK] wrote features -> {out_path}  rows={len(df)}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--make-features", action="store_true")
    args = ap.parse_args()
    if args.make_features:
        make_features()
