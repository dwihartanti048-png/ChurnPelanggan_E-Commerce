import streamlit as st
import pandas as pd
import plotly.express as px

import streamlit as st

def load_css():

    with open("assets/style.css") as f:

        st.markdown(

            f"<style>{f.read()}</style>",

            unsafe_allow_html=True

        )

load_css()


st.set_page_config(
    page_title="Dashboard Analytics",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Customer Churn Analytics Dashboard")

st.divider()

# =====================================================
# DATASET
# =====================================================

if "processed_dataset" not in st.session_state:
    st.error("Silakan lakukan preprocessing terlebih dahulu.")
    st.stop()

df = st.session_state["processed_dataset"]

# =====================================================
# KPI
# =====================================================

total_customer = len(df)

total_churn = int(df["Churn"].sum())

total_non_churn = total_customer - total_churn

accuracy = 0
auc = 0

if "evaluation" in st.session_state:

    accuracy = st.session_state["evaluation"]["accuracy"]

    auc = st.session_state["evaluation"]["auc"]

c1,c2,c3,c4,c5 = st.columns(5)

c1.metric("Customer", total_customer)

c2.metric("Churn", total_churn)

c3.metric("Non Churn", total_non_churn)

c4.metric("Accuracy", f"{accuracy:.2%}")

c5.metric("ROC AUC", f"{auc:.4f}")

st.divider()

# =====================================================
# DISTRIBUSI CHURN
# =====================================================

st.subheader("Target Distribution")

dist = df["Churn"].value_counts().reset_index()

dist.columns=["Churn","Total"]

fig = px.pie(

    dist,

    names="Churn",

    values="Total",

    hole=0.5

)

st.plotly_chart(fig,use_container_width=True)

st.divider()

# =====================================================
# FEATURE IMPORTANCE
# =====================================================

if "model" in st.session_state:

    model = st.session_state["model"]

    importance = pd.DataFrame({

        "Feature":df.drop(columns=["Churn"]).columns,

        "Importance":model.feature_importances_

    })

    importance = importance.sort_values(

        by="Importance",

        ascending=False

    )

    st.subheader("Top 10 Feature Importance")

    fig = px.bar(

        importance.head(10),

        x="Importance",

        y="Feature",

        orientation="h"

    )

    st.plotly_chart(

        fig,

        use_container_width=True

    )

st.divider()

# =====================================================
# LAST PREDICTION
# =====================================================

if "prediction" in st.session_state:

    st.subheader("Latest Prediction")

    c1,c2 = st.columns(2)

    prediction = st.session_state["prediction"]

    probability = st.session_state["probability"]

    c1.metric(

        "Prediction",

        "CHURN" if prediction==1 else "NON CHURN"

    )

    c2.metric(

        "Probability",

        f"{probability:.2%}"

    )

st.divider()

st.success("Dashboard Analytics berhasil dibuat.")