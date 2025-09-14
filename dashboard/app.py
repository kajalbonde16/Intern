import streamlit as st
import pandas as pd
from pathlib import Path

st.set_page_config(page_title="CoastGuard Dashboard", layout="wide")

st.title("CoastGuard — Coastal Erosion & Tide Prediction")
st.caption("Green‑AI starter dashboard. Replace synthetic data with your gauges & coast.")

col1, col2 = st.columns(2)
with col1:
    st.subheader("Latest 72h Tide Forecast (DEMO001)")
    fc_path = Path("data/processed/forecast_72h.csv")
    if fc_path.exists():
        df = pd.read_csv(fc_path, parse_dates=["datetime"])
        st.line_chart(df.set_index("datetime")["wl_p50"])
    else:
        st.info("Run `make train_tides && make eval_tides` to generate a forecast.")

with col2:
    st.subheader("Shoreline Example (Synthetic)")
    img_path = Path("data/processed/shoreline_example.png")
    if img_path.exists():
        st.image(str(img_path))
    else:
        st.info("Run `make data` to generate a synthetic shoreline image.")

st.divider()
st.markdown("""**Next steps**
- Connect to real tide gauges and weather drivers.- Replace shoreline synthetic with Sentinel‑2 / Sentinel‑1 processing.- Publish CRI map tiles and add a Leaflet layer.""")
