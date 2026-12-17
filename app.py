"""
Customer Segmentation Dashboard - Streamlit app.
Run:  streamlit run app.py   (after running `python train.py` once)
"""
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Customer Segmentation Dashboard", page_icon="📊", layout="wide")

MODEL_PATH = Path("models/segmentation_model.joblib")
DATA_PATH = Path("outputs/customers_segmented.csv")
PROFILE_PATH = Path("outputs/segment_profiles.csv")
REPORTS = Path("reports")

st.title("📊 Customer Segmentation Dashboard")
st.caption("K-Means clustering with PCA visualisation. Explore segments, compare profiles and classify a new customer.")

if not (MODEL_PATH.exists() and DATA_PATH.exists() and PROFILE_PATH.exists()):
    st.error("Model files not found. Run `python train.py` first.")
    st.stop()


@st.cache_resource
def load_bundle():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_tables():
    return pd.read_csv(DATA_PATH), pd.read_csv(PROFILE_PATH)


bundle = load_bundle()
df, profile = load_tables()
features = bundle["features"]
segments = sorted(df["segment"].unique())

# ---------------- sidebar ----------------
st.sidebar.header("Filters")
chosen = st.sidebar.multiselect("Segments", segments, default=segments)
view = df[df["segment"].isin(chosen)]
st.sidebar.markdown("---")
st.sidebar.write(f"**Clusters (k):** {bundle['k']}")
st.sidebar.write(f"**Silhouette score:** {bundle['silhouette']:.2f}")
st.sidebar.write(f"**PCA variance explained:** {sum(bundle['explained_variance']):.0%}")

# ---------------- KPIs ----------------
k1, k2, k3 = st.columns(3)
k1.metric("Customers shown", f"{len(view):,}", f"of {len(df):,}")
k2.metric("Segments shown", len(chosen))
if len(view):
    k3.metric(f"Avg {features[-1]}", f"{view[features[-1]].mean():.1f}")

tab1, tab2, tab3, tab4 = st.tabs(["Overview", "Segment profiles", "Explore data", "Classify a customer"])

# ---------------- tab 1 ----------------
with tab1:
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Segments in PCA space")
        if len(view):
            st.scatter_chart(view, x="PC1", y="PC2", color="segment", height=420)
    with c2:
        inc = next((f for f in features if "income" in f.lower()), features[0])
        spend = next((f for f in features if "spend" in f.lower()), features[1])
        st.subheader(f"{inc} vs {spend}")
        if len(view):
            st.scatter_chart(view, x=inc, y=spend, color="segment", height=420)
    st.subheader("Segment sizes")
    st.bar_chart(view["segment"].value_counts())
    with st.expander("How k was chosen (elbow + silhouette)"):
        if (REPORTS / "elbow_silhouette.png").exists():
            st.image(str(REPORTS / "elbow_silhouette.png"))

# ---------------- tab 2 ----------------
with tab2:
    st.subheader("Average profile per segment")
    show = profile[profile["segment"].isin(chosen)].drop(columns=["cluster", "recommendation"], errors="ignore")
    st.dataframe(show.round(1), hide_index=True, use_container_width=True)
    st.subheader("Recommended marketing action")
    for _, r in profile[profile["segment"].isin(chosen)].iterrows():
        st.markdown(f"**{r['segment']}** ({int(r['customers'])} customers): {r['recommendation']}")
    avg = view.groupby("segment")[features].mean()
    st.subheader("Feature averages by segment")
    st.bar_chart(avg)

# ---------------- tab 3 ----------------
with tab3:
    st.subheader("Segmented customer data")
    cols = [c for c in view.columns if c not in ("PC1", "PC2", "cluster")]
    st.dataframe(view[cols], hide_index=True, use_container_width=True)
    st.download_button("Download segmented data (CSV)", view[cols].to_csv(index=False), "customers_segmented.csv", "text/csv")

# ---------------- tab 4 ----------------
with tab4:
    st.subheader("Which segment does a new customer belong to?")
    stats = bundle["feature_stats"]
    values = {}
    cols = st.columns(len(features))
    for col, f in zip(cols, features):
        lo, med, hi = float(stats[f]["min"]), float(stats[f]["50%"]), float(stats[f]["max"])
        values[f] = col.number_input(f, min_value=lo, max_value=hi, value=med)
    if st.button("Classify customer", type="primary"):
        row = pd.DataFrame([values])[features]
        cid = int(bundle["kmeans"].predict(bundle["scaler"].transform(row))[0])
        st.success(f"Segment: **{bundle['names'][cid]}**")
        st.info(bundle["recommendations"][cid])
