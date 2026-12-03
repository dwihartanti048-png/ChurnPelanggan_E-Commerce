
import streamlit as st
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split


# ==========================================================
# 1. PAGE CONFIG
# ==========================================================

st.set_page_config(
    page_title="Train Test Split",
    page_icon="✂️",
    layout="wide"
)


# ==========================================================
# 2. CSS STYLING
# ==========================================================

st.markdown("""
<style>

.stApp {
    background-color: #F5F7FA;
}

.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2rem;
}

/* HEADER */

.header {
    background: linear-gradient(120deg, #103B65, #1976C9);
    padding: 25px 30px;
    border-radius: 14px;
    margin-bottom: 25px;
}

.header h1 {
    color: white !important;
    font-size: 29px;
    margin: 0;
}

.header p {
    color: #EAF3FC !important;
    font-size: 14px;
    margin-top: 8px;
    margin-bottom: 0;
}

/* METRIC */

.metric-card {
    background: white;
    border: 1px solid #E5E7EB;
    border-radius: 12px;
    padding: 16px;
    text-align: center;
}

.metric-card p {
    color: #6B7280;
    font-size: 13px;
    margin: 0;
}

.metric-card h2 {
    color: #174A78;
    margin: 5px 0;
}

/* INFO CARD */

.info-card {
    background: white;
    border: 1px solid #E5E7EB;
    border-radius: 12px;
    padding: 20px;
    margin-bottom: 12px;
}

.info-card h4 {
    color: #174A78 !important;
    margin-top: 0;
}

.info-card p {
    color: #4B5563;
    font-size: 14px;
    line-height: 1.8;
}

/* FOOTER */

.footer {
    text-align: center;
    color: #9CA3AF;
    font-size: 12px;
    margin-top: 35px;
    padding: 15px;
}

</style>
""", unsafe_allow_html=True)


# ==========================================================
# 3. HEADER
# ==========================================================

st.markdown("""
<div class="header">
<h1>✂️ Train Test Split</h1>
<p>
Pembagian dataset menjadi data training dan testing
sebelum proses optimasi dan pemodelan XGBoost.
</p>
</div>
""", unsafe_allow_html=True)


# ==========================================================
# 4. CHECK PREPROCESSING
# ==========================================================

if not st.session_state.get("preprocessing_done", False):

    st.warning(
        "Silakan selesaikan tahap Data Preprocessing terlebih dahulu."
    )

    st.stop()


# Mengambil hasil preprocessing

X = st.session_state["X"]

y = st.session_state["y"]


# ==========================================================
# 5. DATASET INFORMATION
# ==========================================================

st.markdown("### Informasi Dataset")

col1, col2, col3 = st.columns(3)

with col1:

    st.markdown(f"""
    <div class="metric-card">
    <p>Total Data</p>
    <h2>{len(X):,}</h2>
    </div>
    """, unsafe_allow_html=True)

with col2:

    st.markdown(f"""
    <div class="metric-card">
    <p>Jumlah Fitur</p>
    <h2>{X.shape[1]}</h2>
    </div>
    """, unsafe_allow_html=True)

with col3:

    st.markdown(f"""
    <div class="metric-card">
    <p>Target</p>
    <h2>Churn</h2>
    </div>
    """, unsafe_allow_html=True)


# ==========================================================
# 6. SPLIT CONFIGURATION
# ==========================================================

st.markdown("### Konfigurasi Pembagian Data")

col1, col2 = st.columns(2)

with col1:

    st.markdown("""
    <div class="info-card">
    <h4>🔵 Training Set</h4>
    <p>
    80% dari keseluruhan data digunakan
    untuk proses pelatihan dan optimasi model.
    </p>
    </div>
    """, unsafe_allow_html=True)

with col2:

    st.markdown("""
    <div class="info-card">
    <h4>🟢 Testing Set</h4>
    <p>
    20% dari keseluruhan data disimpan
    untuk evaluasi akhir model.
    </p>
    </div>
    """, unsafe_allow_html=True)


# ==========================================================
# 7. SPLIT SETTINGS
# ==========================================================

test_size = 0.20
random_state = 42

st.caption(
    "Metode: Stratified Train-Test Split | "
    "Rasio: 80:20 | Random State: 42"
)


# ==========================================================
# 8. EXECUTE TRAIN TEST SPLIT
# ==========================================================

if st.button(
    "🚀 Jalankan Train Test Split",
    type="primary",
    use_container_width=True
):

    try:

        # --------------------------------------------------
        # VALIDASI DISTRIBUSI TARGET
        # --------------------------------------------------

        class_counts = y.value_counts()

        if len(class_counts) != 2:

            raise ValueError(
                "Target Churn harus memiliki dua kelas."
            )

        if class_counts.min() < 2:

            raise ValueError(
                "Jumlah anggota salah satu kelas terlalu sedikit "
                "untuk melakukan stratified split."
            )


        # --------------------------------------------------
        # TRAIN TEST SPLIT
        # --------------------------------------------------

        X_train, X_test, y_train, y_test = train_test_split(

            X,
            y,

            test_size=test_size,

            stratify=y,

            random_state=random_state

        )


        # --------------------------------------------------
        # SAVE RESULTS
        # --------------------------------------------------

        st.session_state["X_train"] = X_train

        st.session_state["X_test"] = X_test

        st.session_state["y_train"] = y_train

        st.session_state["y_test"] = y_test

        st.session_state["split_done"] = True

        st.session_state["split_ratio"] = "80:20"

        st.session_state["split_random_state"] = random_state


        # Hapus hasil pemodelan lama jika pembagian diulang

        downstream_keys = [
            "grid_search",
            "best_model",
            "best_params",
            "evaluation_results",
            "shap_values"
        ]

        for key in downstream_keys:

            st.session_state.pop(key, None)


        st.success(
            "Train Test Split berhasil dilakukan!"
        )


    except Exception as e:

        st.session_state["split_done"] = False

        st.error(
            f"Terjadi kesalahan: {str(e)}"
        )


# ==========================================================
# 9. DISPLAY SPLIT RESULTS
# ==========================================================

if st.session_state.get("split_done", False):

    X_train = st.session_state["X_train"]

    X_test = st.session_state["X_test"]

    y_train = st.session_state["y_train"]

    y_test = st.session_state["y_test"]


    st.markdown("---")

    st.markdown("### Hasil Train Test Split")


    # ------------------------------------------------------
    # DATA SIZE
    # ------------------------------------------------------

    col1, col2 = st.columns(2)

    with col1:

        st.markdown(f"""
        <div class="metric-card">
        <p>Training Data (80%)</p>
        <h2>{len(X_train):,}</h2>
        </div>
        """, unsafe_allow_html=True)

    with col2:

        st.markdown(f"""
        <div class="metric-card">
        <p>Testing Data (20%)</p>
        <h2>{len(X_test):,}</h2>
        </div>
        """, unsafe_allow_html=True)


    # ------------------------------------------------------
    # CLASS DISTRIBUTION
    # ------------------------------------------------------

    st.markdown("### Distribusi Kelas")

    distribution = pd.DataFrame({

        "Training": y_train.value_counts().reindex(
            [0, 1], fill_value=0
        ),

        "Testing": y_test.value_counts().reindex(
            [0, 1], fill_value=0
        )

    })

    distribution.index = [
        "Not Churn (0)",
        "Churn (1)"
    ]

    st.dataframe(
        distribution,
        use_container_width=True
    )


    # ------------------------------------------------------
    # CLASS PROPORTION
    # ------------------------------------------------------

    st.markdown("### Proporsi Kelas")

    proportion = pd.DataFrame({

        "Training (%)": (
            y_train.value_counts(normalize=True)
            .reindex([0, 1], fill_value=0) * 100
        ),

        "Testing (%)": (
            y_test.value_counts(normalize=True)
            .reindex([0, 1], fill_value=0) * 100
        )

    })

    proportion.index = [
        "Not Churn (0)",
        "Churn (1)"
    ]

    st.dataframe(
        proportion.round(2),
        use_container_width=True
    )


    # ------------------------------------------------------
    # VISUALIZATION
    # ------------------------------------------------------

    st.markdown("### Visualisasi Pembagian Data")

    split_chart = pd.DataFrame({

        "Jumlah Data": [
            len(X_train),
            len(X_test)
        ]

    }, index=[
        "Training Set",
        "Testing Set"
    ])

    st.bar_chart(
        split_chart,
        horizontal=True
    )


    # ------------------------------------------------------
    # FINAL INFORMATION
    # ------------------------------------------------------

    st.success(
        "Pembagian data berhasil. Training set siap digunakan "
        "untuk GridSearchCV dan testing set disimpan "
        "untuk evaluasi akhir."
    )

    st.info(
        "Testing set tidak digunakan dalam proses "
        "GridSearchCV, SMOTE, maupun pemilihan hyperparameter."
    )

    # ------------------------------------------------------
    # DATA PREVIEW
    # ------------------------------------------------------

    with st.expander("Lihat Preview Training Data"):

        preview_train = X_train.copy()

        preview_train["Churn"] = y_train

        st.dataframe(
            preview_train.head(10),
            use_container_width=True
        )

    with st.expander("Lihat Preview Testing Data"):

        preview_test = X_test.copy()

        preview_test["Churn"] = y_test

        st.dataframe(
            preview_test.head(10),
            use_container_width=True
        )


# ==========================================================
# 10. FOOTER
# ==========================================================

st.markdown("""
<div class="footer">
<hr>
<b>Customer Churn Prediction System</b><br>
© 2026 All Rights Reserved | XGBoost + SHAP
</div>
""", unsafe_allow_html=True)
