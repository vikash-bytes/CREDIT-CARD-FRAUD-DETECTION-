import pandas as pd
import streamlit as st
from model import FEATURES, compare, score, synthetic_transactions, train

st.set_page_config(page_title="Fraud Detection Lab", layout="wide")
st.title("Credit Card Fraud Detection")
st.caption("Compare two models on synthetic data. This demo uses transaction features only. Use fictional examples without card numbers or personal information.")
models, clusters, test_x, test_y = st.cache_resource(train)()
threshold = st.slider("Probability threshold for a flag", 0.05, 0.95, 0.30, 0.05)
evaluation, scoring, exploration = st.tabs(["Model comparison", "Score transactions", "Explore clusters"])

with evaluation:
    summary, matrices = compare(models, test_x, test_y, threshold)
    st.write(f"Both models use the same held-out set of {len(test_y):,} synthetic transactions, including {int(test_y.sum())} labeled as fraud.")
    st.dataframe(summary, hide_index=True)
    for name, matrix in matrices.items():
        st.subheader(name)
        st.dataframe(matrix)

with scoring:
    single, batch = st.tabs(["Single transaction", "CSV batch"])
    with single:
        with st.form("single_transaction"):
            amount = st.number_input("Amount", min_value=0.0, value=50.0)
            hour = st.number_input("Hour of day", 0, 23, 12)
            count = st.number_input("Transactions in the last hour", min_value=0, value=1)
            distance = st.number_input("Distance from usual location (km)", min_value=0.0, value=10.0)
            online = st.checkbox("Online purchase")
            submitted = st.form_submit_button("Score transaction")
        if submitted:
            frame = pd.DataFrame([[amount, hour, count, distance, int(online)]], columns=FEATURES)
            st.dataframe(score(frame, models, threshold), hide_index=True)
    with batch:
        example = synthetic_transactions(count=10)[FEATURES]
        st.download_button("Download a fictional CSV example", example.to_csv(index=False), "sample.csv", "text/csv")
        uploaded = st.file_uploader("Upload a CSV with the five transaction fields", type=["csv"])
        if uploaded is not None:
            try:
                if uploaded.size > 2_000_000:
                    raise ValueError("Use a CSV smaller than 2 MB.")
                data = pd.read_csv(uploaded, nrows=10001)
                result = score(data, models, threshold)
            except (ValueError, UnicodeError) as error:
                st.error(str(error))
            else:
                st.dataframe(result, hide_index=True)
                st.download_button("Download scores", result.to_csv(index=False), "scores.csv", "text/csv")

with exploration:
    st.write("K-Means groups similar transactions. Cluster membership is for exploration.")
    points = test_x.assign(cluster=clusters.predict(test_x).astype(str))
    st.scatter_chart(points, x="amount", y="distance_km", color="cluster")
    st.dataframe(points.groupby("cluster")[FEATURES].mean().round(2))
