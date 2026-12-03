
import streamlit as st
import pandas as pd
import numpy as np

from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import roc_auc_score

from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE

from xgboost import XGBClassifier


# ==========================================================
# 1. PAGE CONFIG
# ==========================================================

st.set_page_config(
    page_title="Hyperparameter Optimization",
    page_icon="🎯",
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
<h1>🎯 Hyperparameter Optimization</h1>
<p>
Optimasi parameter XGBoost menggunakan GridSearchCV
dan Stratified 5-Fold Cross-Validation.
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


# ==========================================================
# 5. LOAD TRAINING DATA
# ==========================================================

X_train = st.session_state["X_train"]

y_train = st.session_state["y_train"]

preprocessor = st.session_state["preprocessor"]


# ==========================================================
# 6. DATA INFORMATION
# ==========================================================

st.markdown("### Informasi Data Training")

col1, col2, col3 = st.columns(3)

with col1:

    st.markdown(f"""
    <div class="metric-card">
    <p>Jumlah Training Data</p>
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
    <p>Cross Validation</p>
    <h2>5-Fold</h2>
    </div>
    """, unsafe_allow_html=True)


# ==========================================================
# 7. OPTIMIZATION CONFIGURATION
# ==========================================================

st.markdown("### Konfigurasi Optimasi")

col1, col2 = st.columns(2)

with col1:

    st.markdown("""
    <div class="info-card">
    <h4>🔍 GridSearchCV</h4>
    <p>
    Menguji kombinasi hyperparameter XGBoost
    untuk memperoleh konfigurasi terbaik.
    </p>
    </div>
    """, unsafe_allow_html=True)

with col2:

    st.markdown("""
    <div class="info-card">
    <h4>📊 Stratified 5-Fold CV</h4>
    <p>
    Membagi training data menjadi lima fold
    dengan mempertahankan proporsi kelas.
    </p>
    </div>
    """, unsafe_allow_html=True)


# ==========================================================
# 8. DEFINE STRATIFIED 5-FOLD CV
# ==========================================================

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


# ==========================================================
# 9. DEFINE MODEL PIPELINE
# ==========================================================

model_pipeline = Pipeline(
    steps=[

        (
            "preprocessor",
            preprocessor
        ),

        (
            "smote",
            SMOTE(
                random_state=42,
                k_neighbors=5
            )
        ),

        (
            "xgb",
            XGBClassifier(
                objective="binary:logistic",
                eval_metric="logloss",
                random_state=42,
                n_jobs=1
            )
        )

    ]
)


# ==========================================================
# 10. HYPERPARAMETER GRID
# ==========================================================

param_grid = {

    "xgb__n_estimators": [
        100,
        200
    ],

    "xgb__max_depth": [
        3,
        5
    ],

    "xgb__learning_rate": [
        0.05,
        0.1
    ],

    "xgb__subsample": [
        0.8,
        1.0
    ]

}


# ==========================================================
# 11. GRID SEARCH INFORMATION
# ==========================================================

total_combinations = int(
    np.prod([
        len(values)
        for values in param_grid.values()
    ])
)

total_fits = total_combinations * 5

st.markdown("### Ruang Pencarian Hyperparameter")

grid_table = pd.DataFrame({

    "Hyperparameter": [
        "n_estimators",
        "max_depth",
        "learning_rate",
        "subsample"
    ],

    "Nilai yang Diuji": [
        "100, 200",
        "3, 5",
        "0.05, 0.1",
        "0.8, 1.0"
    ]

})

st.dataframe(
    grid_table,
    use_container_width=True,
    hide_index=True
)

col1, col2 = st.columns(2)

with col1:

    st.metric(
        "Kombinasi Hyperparameter",
        total_combinations
    )

with col2:

    st.metric(
        "Total Training-Validation",
        total_fits
    )


st.caption(
    "Setiap kombinasi hyperparameter dievaluasi "
    "menggunakan 5 fold."
)


# ==========================================================
# 12. EXECUTE GRIDSEARCHCV
# ==========================================================

st.markdown("### Proses Optimasi")

if st.button(
    "🚀 Jalankan GridSearchCV",
    type="primary",
    use_container_width=True
):

    try:

        # --------------------------------------------------
        # CHECK MINORITY CLASS
        # --------------------------------------------------

        class_counts = y_train.value_counts()

        smallest_training_fold = (
            class_counts.min()
            - int(np.ceil(class_counts.min() / 5))
        )

        if smallest_training_fold < 6:

            raise ValueError(
                "Jumlah kelas minoritas pada training fold "
                "tidak mencukupi untuk SMOTE k_neighbors=5."
            )


        # --------------------------------------------------
        # GRIDSEARCHCV
        # --------------------------------------------------

        grid_search = GridSearchCV(

            estimator=model_pipeline,

            param_grid=param_grid,

            scoring="roc_auc",

            cv=cv,

            n_jobs=-1,

            verbose=1,

            refit=True,

            return_train_score=True,

            error_score="raise"

        )


        # --------------------------------------------------
        # RUN OPTIMIZATION
        # --------------------------------------------------

        with st.spinner(
            "GridSearchCV sedang berjalan. Mohon tunggu..."
        ):

            grid_search.fit(
                X_train,
                y_train
            )


        # --------------------------------------------------
        # SAVE BEST MODEL
        # --------------------------------------------------

        best_model = grid_search.best_estimator_

        best_params = grid_search.best_params_

        best_score = grid_search.best_score_


        # --------------------------------------------------
        # SAVE SESSION STATE
        # --------------------------------------------------

        st.session_state["grid_search"] = grid_search

        st.session_state["best_model"] = best_model

        st.session_state["best_params"] = best_params

        st.session_state["best_cv_score"] = best_score

        st.session_state["cv_results"] = pd.DataFrame(
            grid_search.cv_results_
        )

        st.session_state["hyperparameter_done"] = True


        # Hapus hasil training dan evaluasi lama
        for key in [
            "final_model",
            "evaluation_results",
            "shap_values"
        ]:

            st.session_state.pop(key, None)


        st.success(
            "Optimasi hyperparameter berhasil diselesaikan!"
        )


    except Exception as e:

        st.session_state["hyperparameter_done"] = False

        st.error(
            f"Terjadi kesalahan: {str(e)}"
        )


# ==========================================================
# 13. DISPLAY OPTIMIZATION RESULTS
# ==========================================================

if st.session_state.get("hyperparameter_done", False):

    st.markdown("---")

    st.markdown("### Hasil Optimasi Hyperparameter")

    best_params = st.session_state["best_params"]

    best_score = st.session_state["best_cv_score"]


    # ------------------------------------------------------
    # BEST ROC AUC
    # ------------------------------------------------------

    st.markdown(f"""
    <div class="metric-card">
    <p>Best Mean Cross-Validation ROC-AUC</p>
    <h2>{best_score:.4f}</h2>
    </div>
    """, unsafe_allow_html=True)


    # ------------------------------------------------------
    # BEST PARAMETERS
    # ------------------------------------------------------

    st.markdown("#### Best Hyperparameters")

    best_params_table = pd.DataFrame({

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
        best_params_table,
        use_container_width=True,
        hide_index=True
    )


    # ------------------------------------------------------
    # TOP GRID SEARCH RESULTS
    # ------------------------------------------------------

    st.markdown("#### Perbandingan Hasil GridSearchCV")

    results = st.session_state["cv_results"].copy()

    results = results.sort_values(
        by="rank_test_score"
    )

    display_results = pd.DataFrame({

        "Rank": results["rank_test_score"],

        "n_estimators": results["param_xgb__n_estimators"],

        "max_depth": results["param_xgb__max_depth"],

        "learning_rate": results["param_xgb__learning_rate"],

        "subsample": results["param_xgb__subsample"],

        "Mean ROC-AUC": results["mean_test_score"],

        "Std ROC-AUC": results["std_test_score"]

    })

    st.dataframe(
        display_results.head(10).round(4),
        use_container_width=True,
        hide_index=True
    )


    # ------------------------------------------------------
    # FINAL INFORMATION
    # ------------------------------------------------------

    st.success(
        "Best hyperparameters berhasil diperoleh. "
        "Model terbaik telah disimpan untuk tahap Training."
    )

    st.info(
        "GridSearchCV melakukan refit otomatis terhadap "
        "kombinasi terbaik menggunakan seluruh training data. "
        "Test set tetap tidak digunakan."
    )


# ==========================================================
# 14. FOOTER
# ==========================================================

st.markdown("""
<div class="footer">
<hr>
<b>Customer Churn Prediction System</b><br>
© 2026 All Rights Reserved | XGBoost + SHAP
</div>
""", unsafe_allow_html=True)
