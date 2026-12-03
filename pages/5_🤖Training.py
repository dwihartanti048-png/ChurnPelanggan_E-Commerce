
import streamlit as st
import pandas as pd
import numpy as np
import time

from sklearn.base import clone


# ==========================================================
# 1. PAGE CONFIG
# ==========================================================

st.set_page_config(
    page_title="XGBoost Model Training",
    page_icon="👁️",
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
<h1>👁️ XGBoost Model Training</h1>
<p>
Pelatihan model final XGBoost menggunakan
hyperparameter terbaik hasil GridSearchCV.
</p>
</div>
""", unsafe_allow_html=True)


# ==========================================================
# 4. CHECK PREVIOUS PROCESS
# ==========================================================

if not st.session_state.get("preprocessing_done", False):

    st.warning(
        "Selesaikan Data Preprocessing terlebih dahulu."
    )

    st.stop()


if not st.session_state.get("split_done", False):

    st.warning(
        "Selesaikan Train Test Split terlebih dahulu."
    )

    st.stop()


if not st.session_state.get("hyperparameter_done", False):

    st.warning(
        "Selesaikan Hyperparameter Optimization terlebih dahulu."
    )

    st.stop()


# ==========================================================
# 5. LOAD TRAINING DATA
# ==========================================================

X_train = st.session_state["X_train"]

y_train = st.session_state["y_train"]

best_params = st.session_state["best_params"]

grid_search = st.session_state["grid_search"]


# ==========================================================
# 6. TRAINING INFORMATION
# ==========================================================

st.markdown("### Informasi Training")

col1, col2, col3 = st.columns(3)

with col1:

    st.markdown(f"""
    <div class="metric-card">
    <p>Training Data</p>
    <h2>{len(X_train):,}</h2>
    </div>
    """, unsafe_allow_html=True)

with col2:

    st.markdown(f"""
    <div class="metric-card">
    <p>Jumlah Fitur</p>
    <h2>{X_train.shape[1]}</h2>
    </div>
    """, unsafe_allow_html=True)

with col3:

    st.markdown("""
    <div class="metric-card">
    <p>Algoritma</p>
    <h2>XGBoost</h2>
    </div>
    """, unsafe_allow_html=True)


# ==========================================================
# 7. BEST HYPERPARAMETERS
# ==========================================================

st.markdown("### Best Hyperparameters")

params_table = pd.DataFrame({

    "Hyperparameter": [
        "n_estimators",
        "max_depth",
        "learning_rate",
        "subsample"
    ],

    "Best Value": [
        best_params["xgb__n_estimators"],
        best_params["xgb__max_depth"],
        best_params["xgb__learning_rate"],
        best_params["xgb__subsample"]
    ]

})

st.dataframe(
    params_table,
    use_container_width=True,
    hide_index=True
)


# ==========================================================
# 8. TRAINING PROCESS INFORMATION
# ==========================================================

st.markdown("### Proses Pelatihan Model")

col1, col2 = st.columns(2)

with col1:

    st.markdown("""
    <div class="info-card">
    <h4>⚙️ Preprocessing</h4>
    <p>
    • Median Imputation<br>
    • Min-Max Scaling<br>
    • Modus Imputation<br>
    • Ordinal Encoding
    </p>
    </div>
    """, unsafe_allow_html=True)

with col2:

    st.markdown("""
    <div class="info-card">
    <h4>🤖 Model Training</h4>
    <p>
    • SMOTE<br>
    • XGBoost<br>
    • Best Hyperparameters<br>
    • Training menggunakan seluruh training set
    </p>
    </div>
    """, unsafe_allow_html=True)


# ==========================================================
# 9. EXECUTE FINAL TRAINING
# ==========================================================

st.markdown("### Jalankan Final Training")

if st.button(
    "🚀 Mulai Training Model XGBoost",
    type="primary",
    use_container_width=True
):

    try:

        progress_bar = st.progress(0)

        status_text = st.empty()

        # --------------------------------------------------
        # A. LOAD BEST ESTIMATOR
        # --------------------------------------------------

        status_text.write(
            "Menyiapkan model dengan hyperparameter terbaik..."
        )

        progress_bar.progress(20)

        # Membuat salinan pipeline terbaik tanpa
        # membawa fitted state dari GridSearchCV.

        final_model = clone(
            grid_search.best_estimator_
        )


        # --------------------------------------------------
        # B. TRAIN FINAL MODEL
        # --------------------------------------------------

        status_text.write(
            "Menjalankan preprocessing, SMOTE, dan XGBoost..."
        )

        start_time = time.perf_counter()

        final_model.fit(
            X_train,
            y_train
        )

        training_time = time.perf_counter() - start_time

        progress_bar.progress(90)


        # --------------------------------------------------
        # C. SAVE FINAL MODEL
        # --------------------------------------------------

        st.session_state["final_model"] = final_model

        st.session_state["training_done"] = True

        st.session_state["training_time"] = training_time

        st.session_state["final_model_params"] = best_params.copy()


        # --------------------------------------------------
        # D. CLEAR OLD RESULTS
        # --------------------------------------------------

        for key in [
            "evaluation_results",
            "shap_values",
            "shap_explainer",
            "prediction_results"
        ]:

            st.session_state.pop(key, None)


        progress_bar.progress(100)

        status_text.success(
            "Final XGBoost berhasil dilatih!"
        )

    except Exception as e:

        st.session_state["training_done"] = False

        st.error(
            f"Training gagal: {str(e)}"
        )


# ==========================================================
# 10. DISPLAY TRAINING RESULTS
# ==========================================================

if st.session_state.get("training_done", False):

    st.markdown("---")

    st.markdown("### Hasil Final Training")

    final_model = st.session_state["final_model"]

    training_time = st.session_state["training_time"]


    # ------------------------------------------------------
    # TRAINING SUMMARY
    # ------------------------------------------------------

    col1, col2, col3 = st.columns(3)

    with col1:

        st.metric(
            "Jumlah Training Data",
            f"{len(X_train):,}"
        )

    with col2:

        st.metric(
            "Training Time",
            f"{training_time:.2f} detik"
        )

    with col3:

        st.metric(
            "Jumlah Estimator",
            best_params["xgb__n_estimators"]
        )


    # ------------------------------------------------------
    # MODEL INFORMATION
    # ------------------------------------------------------

    st.markdown("#### Konfigurasi Final XGBoost")

    xgb_model = final_model.named_steps["xgb"]

    model_information = pd.DataFrame({

        "Parameter": [
            "Algorithm",
            "n_estimators",
            "max_depth",
            "learning_rate",
            "subsample",
            "objective"
        ],

        "Value": [
            "XGBoost",
            xgb_model.n_estimators,
            xgb_model.max_depth,
            xgb_model.learning_rate,
            xgb_model.subsample,
            xgb_model.objective
        ]

    })

    st.dataframe(
        model_information,
        use_container_width=True,
        hide_index=True
    )


    # ------------------------------------------------------
    # MODEL STATUS
    # ------------------------------------------------------

    st.success(
        "Model final XGBoost berhasil dibangun "
        "menggunakan seluruh data training."
    )

    st.info(
        "Model final telah disimpan dan siap digunakan "
        "pada tahap Evaluation menggunakan testing set."
    )


# ==========================================================
# 11. FOOTER
import streamlit as st
import time

st.set_page_config(
    page_title="Model Training",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 Final Model Training")

if not st.session_state.get("hyperparameter_done", False):
    st.warning("Selesaikan Hyperparameter Tuning terlebih dahulu.")
    st.stop()

best_model = st.session_state.get("best_model")
selected_model = st.session_state.get("selected_model")
best_cv_f1 = st.session_state.get("best_cv_f1")

X_train = st.session_state.get("X_train")
y_train = st.session_state.get("y_train")

if best_model is None:
    st.error("Model terpilih tidak ditemukan.")
    st.stop()

st.subheader("Model Terpilih")

st.success(selected_model)

st.metric(
    "Mean F1-CV",
    f"{best_cv_f1:.4f}"
)

st.write(
    "Model terpilih dari proses Cross-Validation "
    "akan digunakan sebagai model final."
)

if st.button(
    "🚀 Jalankan Final Model Training",
    type="primary",
    use_container_width=True
):

    try:

        from sklearn.base import clone

        with st.spinner("Melatih model final..."):

            start_time = time.time()

            # Clone model terpilih
            final_model = clone(best_model)

            # Fit ulang hanya menggunakan seluruh data training
            final_model.fit(X_train, y_train)

            training_time = time.time() - start_time

        st.session_state["final_model"] = final_model
        st.session_state["training_done"] = True
        st.session_state["training_time"] = training_time
        st.session_state["final_model_params"] = (
            final_model.get_params()
        )

        # Hapus hasil evaluasi dan interpretasi model lama
        for key in [
            "evaluation_done",
            "evaluation_results",
            "shap_global_done",
            "shap_global_values",
            "shap_local_done",
            "prediction_done",
            "latest_prediction"
        ]:
            st.session_state.pop(key, None)

        st.success("Final model berhasil dilatih!")

        st.metric(
            "Waktu Training",
            f"{training_time:.2f} detik"
        )

    except Exception as e:

        st.error(
            f"Terjadi kesalahan saat training: {e}"
        )

if st.session_state.get("training_done", False):

    st.divider()

    st.subheader("Status Final Model")

    st.success(
        f"Model siap digunakan: "
        f"{st.session_state['selected_model']}"
    )

    st.metric(
        "Mean F1-CV",
        f"{st.session_state['best_cv_f1']:.4f}"
    )

st.divider()

st.markdown("""
<div style="text-align:center; color:gray;">
    Customer Churn Prediction using XGBoost and SHAP
    <br>
    © 2026
</div>
""", unsafe_allow_html=True)

# ==========================================================

st.markdown("""
<div class="footer">
<hr>
<b>Customer Churn Prediction System</b><br>
© 2026 All Rights Reserved | XGBoost + SHAP
</div>
""", unsafe_allow_html=True)
