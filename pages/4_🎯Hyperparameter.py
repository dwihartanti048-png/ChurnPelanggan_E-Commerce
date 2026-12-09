
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import time

from sklearn.base import clone
from sklearn.pipeline import Pipeline as SklearnPipeline
from sklearn.model_selection import (
    StratifiedKFold,
    GridSearchCV,
    cross_validate,
    ParameterGrid
)

from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTENC
from xgboost import XGBClassifier

# =========================================================
# 1. KONFIGURASI HALAMAN
# =========================================================

st.set_page_config(
    page_title="Hyperparameter Tuning",
    page_icon="⚙️",
    layout="wide"
)

# =========================================================
# 2. HEADER
# =========================================================

st.markdown("""
<div style="
    background: linear-gradient(90deg, #123B68, #2874A6);
    padding: 22px;
    border-radius: 12px;
    margin-bottom: 20px;
">
    <h1 style="color:white; margin:0;">
        ⚙️ Hyperparameter Tuning & Model Selection
    </h1>
    <p style="color:#EAF2F8; margin:5px 0 0 0;">
        Perbandingan Baseline XGBoost, Optimized XGBoost
        tanpa SMOTENC, dan Optimized XGBoost dengan SMOTENC.
    </p>
</div>
""", unsafe_allow_html=True)

st.write("""
Tahap ini melakukan optimasi hyperparameter dan membandingkan
tiga kandidat model menggunakan Stratified 5-Fold
Cross-Validation. Model terbaik dipilih berdasarkan nilai
Mean F1-CV tertinggi.
""")

# =========================================================
# 3. CEK DATA DAN PREPROCESSING
# =========================================================

if not st.session_state.get("preprocessing_done", False):
    st.warning(
        "Silakan selesaikan Preprocessing terlebih dahulu."
    )
    st.stop()

if not st.session_state.get("split_done", False):
    st.warning(
        "Silakan lakukan Train-Test Split terlebih dahulu."
    )
    st.stop()

X_train = st.session_state.get("X_train")
y_train = st.session_state.get("y_train")

preprocessor = st.session_state.get("preprocessor")

# Mendukung dua kemungkinan nama variabel
# numeric_features dan numerical_features
numerical_features = st.session_state.get(
    "numerical_features",
    st.session_state.get("numeric_features")
)

categorical_features = st.session_state.get(
    "categorical_features"
)

if X_train is None or y_train is None:
    st.error("Data training tidak ditemukan.")
    st.stop()

if preprocessor is None:
    st.error("Preprocessor tidak ditemukan.")
    st.stop()

if numerical_features is None or categorical_features is None:
    st.error(
        "Daftar fitur numerik atau kategorikal tidak ditemukan. "
        "Periksa halaman Preprocessing."
    )
    st.stop()

if len(numerical_features) + len(categorical_features) != X_train.shape[1]:
    st.error(
        "Jumlah fitur numerik dan kategorikal tidak sesuai "
        "dengan jumlah kolom X_train."
    )
    st.stop()

# =========================================================
# 4. INFORMASI DATA TRAINING
# =========================================================

st.subheader("1. Informasi Data Training")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "Jumlah Data Training",
        f"{len(X_train):,}"
    )

with col2:
    st.metric(
        "Jumlah Fitur",
        X_train.shape[1]
    )

with col3:
    st.metric(
        "Jumlah Fold CV",
        5
    )

# Distribusi kelas
class_distribution = (
    pd.Series(np.asarray(y_train))
    .value_counts()
    .sort_index()
)

distribution_df = pd.DataFrame({
    "Kelas": class_distribution.index,
    "Jumlah": class_distribution.values
})

distribution_df["Kategori"] = distribution_df["Kelas"].map({
    0: "Not Churn",
    1: "Churn"
})

st.markdown("#### Distribusi Kelas Data Training")

st.dataframe(
    distribution_df[["Kategori", "Jumlah"]],
    use_container_width=True,
    hide_index=True
)

# =========================================================
# 5. STRATIFIED 5-FOLD CROSS VALIDATION
# =========================================================

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# =========================================================
# 6. INDEKS FITUR KATEGORIKAL UNTUK SMOTENC
# =========================================================

# Output ColumnTransformer notebook:
# 1. Numerical features
# 2. Categorical features

categorical_indices = list(
    range(
        len(numerical_features),
        len(numerical_features) + len(categorical_features)
    )
)

# =========================================================
# 7. HYPERPARAMETER SEARCH SPACE
# SESUAI PART 11 NOTEBOOK
# =========================================================

param_grid = {

    "xgb__n_estimators": [
        100, 200, 300
    ],

    "xgb__learning_rate": [
        0.05, 0.1, 0.2
    ],

    "xgb__max_depth": [
        4, 6, 8
    ],

    "xgb__min_child_weight": [
        1, 3
    ],

    "xgb__subsample": [
        0.8, 1.0
    ],

    "xgb__colsample_bytree": [
        0.8, 1.0
    ]
}

number_combinations = len(
    list(ParameterGrid(param_grid))
)

# =========================================================
# 8. KONFIGURASI PARAMETER
# =========================================================

st.divider()

st.subheader("2. Konfigurasi Hyperparameter")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "Kombinasi Parameter",
        number_combinations
    )

with col2:
    st.metric(
        "Jumlah Fold",
        5
    )

with col3:
    st.metric(
        "Fit per GridSearch",
        number_combinations * 5
    )

parameter_df = pd.DataFrame([
    {
        "Parameter": key.replace("xgb__", ""),
        "Nilai yang Diuji": str(value)
    }
    for key, value in param_grid.items()
])

st.dataframe(
    parameter_df,
    use_container_width=True,
    hide_index=True
)

st.caption(
    "Setiap GridSearchCV menguji 216 kombinasi parameter "
    "dengan lima fold, sehingga terdapat 1.080 proses fit "
    "untuk setiap skenario optimized."
)

# =========================================================
# 9. MEMBANGUN BASELINE XGBOOST
# SESUAI PART 8 NOTEBOOK
# =========================================================

baseline_pipeline = SklearnPipeline([

    (
        "preprocessor",
        clone(preprocessor)
    ),

    (
        "xgb",
        XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=42,
            n_jobs=1,
            tree_method="hist"
        )
    )
])

# =========================================================
# 10. PIPELINE SMOTENC
# SESUAI PART 10 NOTEBOOK
# =========================================================

pipeline_smote = Pipeline([

    (
        "preprocessor",
        clone(preprocessor)
    ),

    (
        "smote",
        SMOTENC(
            categorical_features=categorical_indices,
            sampling_strategy="auto",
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
            n_jobs=-1
        )
    )
])

# =========================================================
# 11. GRIDSEARCHCV TANPA SMOTENC
# SESUAI PART 12 NOTEBOOK
# =========================================================

scoring_metrics = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc"
}

pipeline_no_smote = Pipeline([

    (
        "preprocessor",
        clone(preprocessor)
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
])

grid_search_no_smote = GridSearchCV(

    estimator=pipeline_no_smote,

    param_grid=param_grid,

    scoring=scoring_metrics,

    cv=cv,

    n_jobs=-1,

    verbose=2,

    refit="f1",

    return_train_score=True
)

# =========================================================
# 12. GRIDSEARCHCV DENGAN SMOTENC
# SESUAI PART 12 NOTEBOOK
# =========================================================

grid_search_smote = GridSearchCV(

    estimator=clone(pipeline_smote),

    param_grid=param_grid,

    scoring=scoring_metrics,

    cv=cv,

    n_jobs=-1,

    verbose=2,

    refit="f1",

    return_train_score=True
)

# =========================================================
# 13. INFORMASI KANDIDAT MODEL
# =========================================================

st.divider()

st.subheader("3. Kandidat Model")

candidate_info = pd.DataFrame({

    "Kandidat Model": [
        "Baseline XGBoost",
        "Optimized XGBoost tanpa SMOTENC",
        "Optimized XGBoost dengan SMOTENC"
    ],

    "Preprocessing": [
        "Ya",
        "Ya",
        "Ya"
    ],

    "Hyperparameter Tuning": [
        "Tidak",
        "GridSearchCV",
        "GridSearchCV"
    ],

    "Penanganan Imbalance": [
        "Tidak",
        "Tidak",
        "SMOTENC"
    ]
})

st.dataframe(
    candidate_info,
    use_container_width=True,
    hide_index=True
)

# =========================================================
# 14. JALANKAN EKSPERIMEN
# =========================================================

st.divider()

st.subheader("4. Jalankan Eksperimen")

st.warning("""
Proses eksperimen mencakup:
1. Baseline XGBoost dengan Stratified 5-Fold CV.
2. GridSearchCV tanpa SMOTENC.
3. GridSearchCV dengan SMOTENC.

Proses GridSearchCV dapat memerlukan waktu komputasi cukup
lama karena masing-masing menguji 1.080 proses fit.
""")

if st.button(
    "🚀 Jalankan Eksperimen dan Pemilihan Model",
    type="primary",
    use_container_width=True
):

    progress = st.progress(0)

    status = st.empty()

    try:

        # -------------------------------------------------
        # A. BASELINE CROSS VALIDATION
        # -------------------------------------------------

        status.info(
            "Tahap 1/3: Evaluasi Baseline XGBoost..."
        )

        start_time = time.time()

        baseline_cv_results = cross_validate(

            estimator=baseline_pipeline,
            X=X_train,
            y=y_train,
            cv=cv,
            scoring="f1",
            n_jobs=-1,
            return_train_score=False
        )

        baseline_cv_mean = float(
            baseline_cv_results["test_score"].mean()
        )

        baseline_cv_std = float(
            baseline_cv_results["test_score"].std(ddof=0)
        )

        baseline_time = time.time() - start_time

        progress.progress(33)

        # -------------------------------------------------
        # B. GRIDSEARCHCV TANPA SMOTENC
        # -------------------------------------------------

        status.info(
            "Tahap 2/3: GridSearchCV tanpa SMOTENC..."
        )

        start_time = time.time()

        grid_search_no_smote.fit(
            X_train,
            y_train
        )

        time_no_smote = time.time() - start_time

        progress.progress(66)

        # -------------------------------------------------
        # C. GRIDSEARCHCV DENGAN SMOTENC
        # -------------------------------------------------

        status.info(
            "Tahap 3/3: GridSearchCV dengan SMOTENC..."
        )

        start_time = time.time()

        grid_search_smote.fit(
            X_train,
            y_train
        )

        time_smote = time.time() - start_time

        progress.progress(100)

        # -------------------------------------------------
        # D. PERBANDINGAN TIGA KANDIDAT
        # -------------------------------------------------

        candidate_scores = {

            "Baseline XGBoost":
                baseline_cv_mean,

            "Optimized XGBoost tanpa SMOTENC":
                float(grid_search_no_smote.best_score_),

            "Optimized XGBoost dengan SMOTENC":
                float(grid_search_smote.best_score_)
        }

        # -------------------------------------------------
        # E. TABEL PERBANDINGAN
        # -------------------------------------------------

        hasil_kandidat = pd.DataFrame([

            {
                "Model": "Baseline XGBoost",

                "Mean F1-CV": baseline_cv_mean,

                "Std F1-CV": baseline_cv_std,

                "Waktu (detik)": baseline_time
            },

            {
                "Model": "Optimized XGBoost tanpa SMOTENC",

                "Mean F1-CV":
                    grid_search_no_smote.best_score_,

                "Std F1-CV":
                    grid_search_no_smote.cv_results_[
                        "std_test_f1"
                    ][grid_search_no_smote.best_index_],

                "Waktu (detik)": time_no_smote
            },

            {
                "Model": "Optimized XGBoost dengan SMOTENC",

                "Mean F1-CV":
                    grid_search_smote.best_score_,

                "Std F1-CV":
                    grid_search_smote.cv_results_[
                        "std_test_f1"
                    ][grid_search_smote.best_index_],

                "Waktu (detik)": time_smote
            }

        ])

        hasil_kandidat = hasil_kandidat.sort_values(
            by="Mean F1-CV",
            ascending=False
        ).reset_index(drop=True)

        # -------------------------------------------------
        # F. FINAL MODEL SELECTION
        # SESUAI PART 13D NOTEBOOK
        # -------------------------------------------------

        selected_model = max(
            candidate_scores,
            key=candidate_scores.get
        )

        best_cv_f1 = candidate_scores[selected_model]

        if selected_model == "Baseline XGBoost":

            final_grid_search = None

            best_model = baseline_pipeline

        elif selected_model == "Optimized XGBoost tanpa SMOTENC":

            final_grid_search = grid_search_no_smote

            best_model = grid_search_no_smote.best_estimator_

        else:

            final_grid_search = grid_search_smote

            best_model = grid_search_smote.best_estimator_

        # -------------------------------------------------
        # G. BEST HYPERPARAMETERS
        # SESUAI PART 13E NOTEBOOK
        # -------------------------------------------------

        if final_grid_search is None:

            best_params = None

        else:

            best_params = final_grid_search.best_params_

        # -------------------------------------------------
        # H. SIMPAN HASIL KE SESSION STATE
        # -------------------------------------------------

        st.session_state["baseline_pipeline"] = baseline_pipeline

        st.session_state["baseline_cv_results"] = baseline_cv_results

        st.session_state["baseline_cv_mean"] = baseline_cv_mean

        st.session_state["baseline_cv_std"] = baseline_cv_std

        st.session_state["grid_search_no_smote"] = grid_search_no_smote

        st.session_state["grid_search_smote"] = grid_search_smote

        st.session_state["best_model_no_smote"] = (
            grid_search_no_smote.best_estimator_
        )

        st.session_state["best_model_smote"] = (
            grid_search_smote.best_estimator_
        )

        st.session_state["candidate_scores"] = candidate_scores

        st.session_state["candidate_summary"] = hasil_kandidat

        st.session_state["selected_model"] = selected_model

        st.session_state["best_cv_f1"] = best_cv_f1

        st.session_state["best_model"] = best_model

        st.session_state["final_grid_search"] = final_grid_search

        st.session_state["best_params"] = best_params

        st.session_state["hyperparameter_done"] = True

        # Kompatibilitas dengan halaman lama
        st.session_state["grid_search"] = final_grid_search

        # -------------------------------------------------
        # I. HAPUS HASIL LAMA
        # -------------------------------------------------

        downstream_keys = [
            "final_model",
            "training_done",
            "evaluation_done",
            "evaluation_results",
            "shap_global_done",
            "shap_global_values",
            "shap_global_data",
            "shap_global_features",
            "shap_local_done",
            "shap_local_values",
            "shap_local_features",
            "shap_local_data",
            "prediction_done",
            "latest_prediction"
        ]

        for key in downstream_keys:

            st.session_state.pop(key, None)

        status.success(
            "Seluruh eksperimen dan pemilihan model berhasil diselesaikan!"
        )

    except Exception as e:

        progress.empty()

        status.empty()

        st.error(
            f"Terjadi kesalahan saat eksperimen: {e}"
        )

# =========================================================
# 15. MENAMPILKAN HASIL EKSPERIMEN
# =========================================================

if st.session_state.get("hyperparameter_done", False):

    st.divider()

    st.subheader("5. Hasil Perbandingan Model")

    hasil_kandidat = st.session_state[
        "candidate_summary"
    ]

    st.dataframe(

        hasil_kandidat.style.format({

            "Mean F1-CV": "{:.4f}",

            "Std F1-CV": "{:.4f}",

            "Waktu (detik)": "{:.2f}"

        }),

        use_container_width=True,

        hide_index=True
    )

    # -----------------------------------------------------
    # VISUALISASI PERBANDINGAN
    # -----------------------------------------------------

    st.markdown("#### Visualisasi Mean F1-CV")

    plot_data = hasil_kandidat.sort_values(
        "Mean F1-CV",
        ascending=True
    )

    fig, ax = plt.subplots(figsize=(10, 5))

    bars = ax.barh(
        plot_data["Model"],
        plot_data["Mean F1-CV"]
    )

    ax.set_title(
        "Perbandingan Tiga Kandidat Model XGBoost",
        fontsize=14,
        fontweight="bold"
    )

    ax.set_xlabel("Mean F1-CV")

    ax.set_ylabel("Model")

    ax.set_xlim(
        0,
        max(1.0, plot_data["Mean F1-CV"].max() * 1.15)
    )

    ax.grid(
        axis="x",
        alpha=0.3
    )

    for bar in bars:

        width = bar.get_width()

        ax.text(
            width,
            bar.get_y() + bar.get_height() / 2,
            f" {width:.4f}",
            va="center"
        )

    plt.tight_layout()

    st.pyplot(fig)

    plt.close(fig)

    # -----------------------------------------------------
    # MODEL TERPILIH
    # -----------------------------------------------------

    st.divider()

    st.subheader("6. Final Model Selection")

    selected_model = st.session_state["selected_model"]

    best_cv_f1 = st.session_state["best_cv_f1"]

    best_params = st.session_state["best_params"]

    st.success(
        f"Model terpilih: {selected_model}"
    )

    st.metric(
        "Best Mean F1-CV",
        f"{best_cv_f1:.4f}"
    )

    # -----------------------------------------------------
    # BEST HYPERPARAMETERS
    # -----------------------------------------------------

    st.subheader("7. Best Hyperparameters")

    if best_params is not None:

        params_df = pd.DataFrame(

            list(best_params.items()),

            columns=["Parameter", "Nilai"]

        )

        st.dataframe(
            params_df,
            use_container_width=True,
            hide_index=True
        )

    else:

        st.info("""
        Model terpilih adalah Baseline XGBoost.
        Model baseline tidak menggunakan GridSearchCV,
        sehingga tidak memiliki best hyperparameters hasil tuning.
        """)

    st.caption("""
    Pemilihan model dilakukan berdasarkan Mean F1-CV pada data
    training. Data testing tidak digunakan dalam proses pemilihan
    model maupun optimasi hyperparameter.
    """)

else:

    st.info(
        "Eksperimen belum dijalankan. "
        "Klik tombol Jalankan Eksperimen untuk memulai."
    )

# =========================================================
# 16. FOOTER
# =========================================================

st.divider()

st.markdown("""
<div style="text-align:center; color:gray; padding:10px;">
    Customer Churn Prediction using XGBoost and SHAP
    <br>
    © 2026
</div>
""", unsafe_allow_html=True)
