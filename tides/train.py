from __future__ import annotations
import argparse, os, yaml, numpy as np, pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from . import harmonics
from coastguard.src.utils.carbon import track_emissions
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

 


FEATURES_PATH = "data/processed/tide_features.parquet"
MODEL_DIR = "data/processed/models"

def make_X(df: pd.DataFrame, feat_cols):
    return df[feat_cols].values

def train(config_path: str = "configs/model_tides.yaml"):
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)
    os.makedirs(MODEL_DIR, exist_ok=True)
    df = pd.read_parquet(FEATURES_PATH)
    # split 80/20 by time
    n = len(df)
    split = int(n*0.8)
    train_df, test_df = df.iloc[:split], df.iloc[split:]
    # harmonic baseline on train
    base_model = harmonics.fit(train_df["datetime"], train_df["y"])
    base_train = harmonics.predict(base_model, train_df["datetime"])
    base_test = harmonics.predict(base_model, test_df["datetime"])
    resid = train_df["y"].values - base_train
    feat_cols = [c for c in df.columns if c in [
        "hour_sin","hour_cos","doy_sin","doy_cos",
        "lunar_sin","lunar_cos","wind_u","wind_v","pressure","pressure_tendency","surge_idx"
    ]]
    X_tr = make_X(train_df, feat_cols)
    X_te = make_X(test_df, feat_cols)
    params = cfg["model"]
    with track_emissions("coastguard-train"):
        gbm = GradientBoostingRegressor(
            learning_rate=params.get("learning_rate", 0.05),
            n_estimators=params.get("n_estimators", 400),
            max_depth=params.get("max_depth", 5),
            random_state=42
        )
        gbm.fit(X_tr, resid)
    # Save artifacts
    import joblib, json
    joblib.dump(gbm, f"{MODEL_DIR}/gbm_residual.joblib")
    joblib.dump(base_model, f"{MODEL_DIR}/harmonics.pkl")
    meta = {"features": feat_cols, "split_index": split}
    with open(f"{MODEL_DIR}/meta.json","w") as f:
        json.dump(meta, f, indent=2)
    # quick metrics
    from sklearn.metrics import mean_squared_error, mean_absolute_error
    resid_pred = gbm.predict(X_te)
    yhat = base_test + resid_pred
    rmse = mean_squared_error(test_df["y"].values, yhat, squared=False)
    mae = mean_absolute_error(test_df["y"].values, yhat)
    print(f"[METRIC] RMSE={rmse:.3f}  MAE={mae:.3f}")
    print(f"[OK] models saved under {MODEL_DIR}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", action="store_true")
    args = ap.parse_args()
    if args.train:
        train()
print("✅ Training finished successfully!")
