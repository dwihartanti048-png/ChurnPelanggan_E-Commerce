
import time
import streamlit as st
import pandas as pd

from sklearn.base import clone
from sklearn.model_selection import (
    StratifiedKFold,
    GridSearchCV,
    ParameterGrid
)

from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTENC
from xgboost import XGBClassifier


# ======================================================
# PAGE CONFIG
# ======================================================

st.set_page_config(
    page_title="Hyperparameter Tuning",
    page_icon="🎯",
    layout="wide"
)


# ======================================================
# LOAD CSS
# ======================================================

def load_css():
    try:
        with open("assets/style.css", encoding="utf-8") as f:
            st.markdown(
                f"<style>{f.read()}</style>",
                unsafe_allow_html=True
            )
    except FileNotFoundError:
        pass


load_css()


# ======================================================
# CONFIGURATION
# ======================================================

NUMERICAL_FEATURES = [
    "Tenure",
    "CityTier",
    "WarehouseToHome",
    "HourSpendOnApp",
    "NumberOfDeviceRegistered",
    "SatisfactionScore",
    "NumberOfAddress",
    "Complain",
    "OrderAmountHikeFromlastYear",
    "CouponUsed",
    "OrderCount",
    "DaySinceLastOrder",
    "CashbackAmount"
]

CATEGORICAL_FEATURES = [
    "PreferredLoginDevice",
    "PreferredPaymentMode",
    "Gender",
    "PreferedOrderCat",
    "MaritalStatus"
]


# ======================================================
# HERO
# ======================================================

st.markdown("""
<div style="
background:linear-gradient(90deg,#0F4C81,#1565C0);
padding:35px;
border-radius:20px;
color:white;
margin-bottom:25px;
">
<h1>🎯 Hyperparameter Tuning</h1>
<p style="font-size:18px;">
Optimasi parameter XGBoost menggunakan GridSearchCV
dan Stratified 5-Fold Cross-Validation, dengan
perbandingan model tanpa SMOTENC dan dengan SMOTENC.
</p>
</div>
""", unsafe_allow_html=True)


# ======================================================
# CHECK TRAINING DATA
# ======================================================

required_keys = [
    "X_train",
    "y_train",
    "preprocessor_config"
]

missing_keys = [
    key for key in required_keys
    if key not in st.session_state
]

if missing_keys:
    st.warning(
        "Data training atau konfigurasi preprocessing "
        "belum tersedia. Selesaikan menu Dataset, "
        "Preprocessing, dan Train-Test Split terlebih dahulu."
    )
    st.stop()


X_train = st.session_state["X_train"].copy()
y_train = st.session_state["y_train"].copy()

preprocessor_config = st.session_state["preprocessor_config"]


# ======================================================
# VALIDATION
# ======================================================

if set(y_train.dropna().unique()) != {0, 1}:
    st.error("Target training harus menggunakan label 0 dan 1.")
    st.stop()

if y_train.isna().any():
    st.error("Target training mengandung missing value.")
    st.stop()

if len(X_train) <= 5:
    st.error("Jumlah data training terlalu sedikit untuk 5-fold CV.")
    st.stop()

if not X_train.index.equals(y_train.index):
    st.error(
        "Indeks X_train dan y_train tidak sesuai. "
        "Periksa kembali proses Train-Test Split."
    )
    st.stop()

if X_train[NUMERICAL_FEATURES].isna().all().any():
    st.error(
        "Terdapat fitur numerik yang seluruh nilainya kosong."
    )
    st.stop()

if X_train[CATEGORICAL_FEATURES].isna().all().any():
    st.error(
        "Terdapat fitur kategorikal yang seluruh nilainya kosong."
    )
    st.stop()


# ======================================================
# SEARCH CONFIGURATION
# ======================================================

param_grid = {
    "xgb__n_estimators": [100, 200, 300],
    "xgb__learning_rate": [0.05, 0.1, 0.2],
    "xgb__max_depth": [4, 6, 8],
    "xgb__min_child_weight": [1, 3],
    "xgb__subsample": [0.8, 1.0],
    "xgb__colsample_bytree": [0.8, 1.0]
}

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

scoring_metrics = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc"
}

categorical_indices = list(
    range(
        len(NUMERICAL_FEATURES),
        len(NUMERICAL_FEATURES) + len(CATEGORICAL_FEATURES)
    )
)


# ======================================================
# DISPLAY CONFIGURATION
# ======================================================

st.markdown("## ⚙️ Konfigurasi Eksperimen")

c1, c2, c3, c4 = st.columns(4)

c1.metric("Data Training", f"{len(X_train):,}")
c2.metric("Jumlah Fitur", X_train.shape[1])
c3.metric("Cross-Validation", "5-Fold")
c4.metric(
    "Kombinasi Parameter",
    f"{len(list(ParameterGrid(param_grid))):,}"
)

st.info(
    "Parameter pemilihan model: rata-rata F1-score "
    "cross-validation. Data testing tidak digunakan "
    "dalam proses pencarian parameter."
)


# ======================================================
# SEARCH SPACE TABLE
# ======================================================

st.markdown("### 📋 Kandidat Hyperparameter")

parameter_table = pd.DataFrame([
    {
        "Hyperparameter": "n_estimators",
        "Kandidat": "100, 200, 300"
    },
    {
        "Hyperparameter": "learning_rate",
        "Kandidat": "0.05, 0.1, 0.2"
    },
    {
        "Hyperparameter": "max_depth",
        "Kandidat": "4, 6, 8"
    },
    {
        "Hyperparameter": "min_child_weight",
        "Kandidat": "1, 3"
    },
    {
        "Hyperparameter": "subsample",
        "Kandidat": "0.8, 1.0"
    },
    {
        "Hyperparameter": "colsample_bytree",
        "Kandidat": "0.8, 1.0"
    }
])

st.dataframe(
    parameter_table,
    use_container_width=True,
    hide_index=True
)


# ======================================================
# MODEL PIPELINES
# ======================================================

def create_xgb():
    return XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=42,
        n_jobs=1
    )


# Model A: preprocessing + XGBoost
pipeline_no_smote = Pipeline([
    ("preprocessor", clone(preprocessor_config)),
    ("xgb", create_xgb())
])


# Model B: preprocessing + SMOTENC + XGBoost
pipeline_smotenc = Pipeline([
    ("preprocessor", clone(preprocessor_config)),
    (
        "smote",
        SMOTENC(
            categorical_features=categorical_indices,
            sampling_strategy="auto",
            random_state=42,
            k_neighbors=5
        )
    ),
    ("xgb", create_xgb())
])


# ======================================================
# GRID SEARCH
# ======================================================

st.markdown("---")
st.markdown("## 🚀 Jalankan GridSearchCV")

st.warning(
    "Pencarian mencakup 216 kombinasi parameter untuk "
    "setiap skenario, masing-masing dengan 5-fold CV. "
    "Proses dapat memerlukan waktu cukup lama."
)

if st.button(
    "🚀 Mulai Optimasi Hyperparameter",
    use_container_width=True
):

    grid_no_smote = GridSearchCV(
        estimator=pipeline_no_smote,
        param_grid=param_grid,
        scoring=scoring_metrics,
        cv=cv,
        n_jobs=-1,
        verbose=1,
        refit="f1",
        return_train_score=True,
        error_score="raise"
    )

    grid_smote = GridSearchCV(
        estimator=pipeline_smotenc,
        param_grid=param_grid,
        scoring=scoring_metrics,
        cv=cv,
        n_jobs=-1,
        verbose=1,
        refit="f1",
        return_train_score=True,
        error_score="raise"
    )

    try:
        progress = st.progress(0)
        status = st.empty()

        start = time.time()

        status.info(
            "Tahap 1/2: GridSearchCV tanpa SMOTENC sedang berjalan."
        )

        grid_no_smote.fit(X_train, y_train)

        progress.progress(50)

        status.info(
            "Tahap 2/2: GridSearchCV dengan SMOTENC sedang berjalan."
        )

        grid_smote.fit(X_train, y_train)

        progress.progress(100)

        elapsed = time.time() - start

        # Pemilihan final berdasarkan F1-score CV
        if grid_no_smote.best_score_ >= grid_smote.best_score_:
            final_grid = grid_no_smote
            selected_model = "XGBoost tanpa SMOTENC"
        else:
            final_grid = grid_smote
            selected_model = "XGBoost dengan SMOTENC"

        # Simpan hasil eksperimen
        st.session_state["grid_search_no_smote"] = grid_no_smote
        st.session_state["grid_search_smote"] = grid_smote
        st.session_state["final_grid_search"] = final_grid
        st.session_state["selected_model"] = selected_model
        st.session_state["best_params"] = final_grid.best_params_
        st.session_state["best_cv_f1"] = final_grid.best_score_
        st.session_state["tuning_time"] = elapsed

        # Invalidasi model dan hasil lama
        for key in [
            "best_model",
            "final_model",
            "evaluation_results",
            "shap_values"
        ]:
            st.session_state.pop(key, None)

        status.success(
            f"Optimasi selesai dalam {elapsed:.1f} detik."
        )

    except Exception as e:
        st.error(
            f"Optimasi gagal: {e}"
        )
        st.stop()


# ======================================================
# DISPLAY RESULTS
# ======================================================

if "final_grid_search" in st.session_state:

    grid_no_smote = st.session_state["grid_search_no_smote"]
    grid_smote = st.session_state["grid_search_smote"]

    st.markdown("---")
    st.markdown("## 📊 Hasil Optimasi")

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "F1-CV Tanpa SMOTENC",
        f"{grid_no_smote.best_score_:.4f}"
    )

    c2.metric(
        "F1-CV Dengan SMOTENC",
        f"{grid_smote.best_score_:.4f}"
    )

    c3.metric(
        "Waktu Optimasi",
        f"{st.session_state['tuning_time']:.1f} detik"
    )

    comparison = pd.DataFrame([
        {
            "Model": "XGBoost tanpa SMOTENC",
            "Mean F1-CV": grid_no_smote.best_score_,
            "Std F1-CV": grid_no_smote.cv_results_[
                "std_test_f1"
            ][grid_no_smote.best_index_],
            "Mean Accuracy": grid_no_smote.cv_results_[
                "mean_test_accuracy"
            ][grid_no_smote.best_index_],
            "Mean Precision": grid_no_smote.cv_results_[
                "mean_test_precision"
            ][grid_no_smote.best_index_],
            "Mean Recall": grid_no_smote.cv_results_[
                "mean_test_recall"
            ][grid_no_smote.best_index_],
            "Mean ROC-AUC": grid_no_smote.cv_results_[
                "mean_test_roc_auc"
            ][grid_no_smote.best_index_]
        },
        {
            "Model": "XGBoost dengan SMOTENC",
            "Mean F1-CV": grid_smote.best_score_,
            "Std F1-CV": grid_smote.cv_results_[
                "std_test_f1"
            ][grid_smote.best_index_],
            "Mean Accuracy": grid_smote.cv_results_[
                "mean_test_accuracy"
            ][grid_smote.best_index_],
            "Mean Precision": grid_smote.cv_results_[
                "mean_test_precision"
            ][grid_smote.best_index_],
            "Mean Recall": grid_smote.cv_results_[
                "mean_test_recall"
            ][grid_smote.best_index_],
            "Mean ROC-AUC": grid_smote.cv_results_[
                "mean_test_roc_auc"
            ][grid_smote.best_index_]
        }
    ])

    comparison = comparison.sort_values(
        "Mean F1-CV",
        ascending=False
    ).reset_index(drop=True)

    st.markdown("### Perbandingan Model")

    st.dataframe(
        comparison.round(4),
        use_container_width=True,
        hide_index=True
    )

    st.markdown("### 🏆 Model Terpilih")

    st.success(
        f"Model terpilih: {st.session_state['selected_model']}"
    )

    st.write(
        "Pemilihan dilakukan berdasarkan nilai rata-rata "
        "F1-score cross-validation tertinggi."
    )

    final_grid = st.session_state["final_grid_search"]

    st.markdown("### Hyperparameter Terbaik")

    best_params_df = pd.DataFrame(
        list(final_grid.best_params_.items()),
        columns=["Hyperparameter", "Nilai Terbaik"]
    )

    st.dataframe(
        best_params_df,
        use_container_width=True,
        hide_index=True
    )

    st.metric(
        "Best F1-Score CV",
        f"{final_grid.best_score_:.4f}"
    )

    # Detail kombinasi terbaik
    st.markdown("### 🔎 Ringkasan Kandidat Terbaik")

    results_df = pd.DataFrame(final_grid.cv_results_)

    results_df = results_df.sort_values(
        by="rank_test_f1"
    )

    display_columns = [
        "rank_test_f1",
        "mean_test_f1",
        "std_test_f1",
        "mean_test_accuracy",
        "mean_test_precision",
        "mean_test_recall",
        "mean_test_roc_auc",
        "params"
    ]

    st.dataframe(
        results_df[display_columns].head(10).round(4),
        use_container_width=True,
        hide_index=True
    )

    # Unduh hasil eksperimen
    st.download_button(
        "📥 Download Hasil Perbandingan CSV",
        data=comparison.to_csv(index=False).encode("utf-8"),
        file_name="perbandingan_hyperparameter.csv",
        mime="text/csv"
    )

    st.download_button(
        "📥 Download Seluruh Hasil GridSearchCV",
        data=results_df.to_csv(index=False).encode("utf-8"),
        file_name="gridsearchcv_results.csv",
        mime="text/csv"
    )

    st.info(
        "Tahap berikutnya: buka menu Training untuk menggunakan "
        "best_estimator_ dari model yang terpilih. "
        "Jangan memilih ulang model berdasarkan data testing."
    )
