
import streamlit as st
import pandas as pd
import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler, OrdinalEncoder

# ==========================================================
# 1. PAGE CONFIG
# ==========================================================

st.set_page_config(
    page_title="Data Preprocessing",
    page_icon="⚙️",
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
    <h1>⚙️ Data Preprocessing</h1>
    <p>
        Persiapan dan konfigurasi data pelanggan
        sebelum proses pemodelan XGBoost.
    </p>
</div>
""", unsafe_allow_html=True)

# ==========================================================
# 4. CHECK DATASET
# ==========================================================

if "dataset" not in st.session_state:
    st.warning(
        "Silakan upload dataset terlebih dahulu "
        "pada halaman Dataset Management."
    )
    st.stop()

df = st.session_state["dataset"].copy()

TARGET = "Churn"

# Bersihkan nama kolom sebelum validasi
df.columns = df.columns.astype(str).str.strip()

# ==========================================================
# 5. VALIDASI DATASET
# ==========================================================

st.markdown("### Validasi Dataset")

if TARGET not in df.columns:
    st.error(
        "Kolom target 'Churn' tidak ditemukan. "
        "Periksa kembali dataset Anda."
    )
    st.stop()

if df.empty:
    st.error("Dataset tidak memiliki baris data.")
    st.stop()

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown(f"""
    <div class="metric-card">
        <p>Jumlah Data</p>
        <h2>{df.shape[0]:,}</h2>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown(f"""
    <div class="metric-card">
        <p>Jumlah Kolom</p>
        <h2>{df.shape[1]}</h2>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown(f"""
    <div class="metric-card">
        <p>Data Duplikat</p>
        <h2>{df.duplicated().sum():,}</h2>
    </div>
    """, unsafe_allow_html=True)

# ==========================================================
# 6. METODE PREPROCESSING
# ==========================================================

st.markdown("### Metode Preprocessing")

col1, col2 = st.columns(2)

with col1:
    st.markdown("""
    <div class="info-card">
        <h4>🔢 Fitur Numerik</h4>
        <p>
            • Missing Value: Median Imputation<br>
            • Scaling: Min-Max Scaling
        </p>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="info-card">
        <h4>📝 Fitur Kategorikal</h4>
        <p>
            • Missing Value: Most Frequent Imputation<br>
            • Encoding: Ordinal Encoding
        </p>
    </div>
    """, unsafe_allow_html=True)

st.caption(
    "Imputasi, scaling, dan encoding akan dipelajari "
    "dari data training di dalam pipeline Cross-Validation "
    "untuk menghindari data leakage."
)

# ==========================================================
# 7. PREPROCESSING BUTTON
# ==========================================================

st.markdown("### Persiapan Data")

process_button = st.button(
    "🚀 Jalankan Preprocessing",
    type="primary",
    use_container_width=True
)

if process_button:

    try:

        # --------------------------------------------------
        # A. DATA CLEANING
        # --------------------------------------------------

        data = df.copy()

        jumlah_awal = len(data)

        # Menghapus data duplikat
        data = data.drop_duplicates().copy()

        jumlah_duplikat = jumlah_awal - len(data)

        # Membersihkan nama kolom
        data.columns = data.columns.astype(str).str.strip()

        # Membersihkan spasi pada data kategorikal
        object_columns = data.select_dtypes(
            include=["object", "category"]
        ).columns

        for column in object_columns:

            data[column] = (
                data[column]
                .astype("object")
                .apply(
                    lambda x: x.strip()
                    if isinstance(x, str)
                    else x
                )
            )

            data[column] = data[column].replace(
                r"^\s*$",
                np.nan,
                regex=True
            )

        # --------------------------------------------------
        # B. VALIDASI TARGET
        # --------------------------------------------------

        if TARGET not in data.columns:
            raise ValueError(
                "Kolom target Churn tidak ditemukan."
            )

        y = data[TARGET].copy()

        if y.isnull().any():
            raise ValueError(
                "Target Churn memiliki missing value. "
                "Periksa data target terlebih dahulu."
            )

        # Mengubah target menjadi 0 dan 1
        if (
            pd.api.types.is_object_dtype(y)
            or isinstance(y.dtype, pd.CategoricalDtype)
        ):

            y = y.astype(str).str.strip().str.lower()

            mapping = {
                "yes": 1,
                "no": 0,
                "churn": 1,
                "not churn": 0,
                "true": 1,
                "false": 0,
                "1": 1,
                "0": 0
            }

            y = y.map(mapping)

            if y.isnull().any():
                raise ValueError(
                    "Nilai target Churn tidak dikenali. "
                    "Gunakan Yes/No atau 0/1."
                )

        else:

            if not set(y.unique()).issubset({0, 1}):
                raise ValueError(
                    "Target Churn harus bernilai 0 dan 1."
                )

        y = y.astype(int)

        if y.nunique() != 2:
            raise ValueError(
                "Target Churn harus memiliki dua kelas."
            )

        # --------------------------------------------------
        # C. FEATURE SELECTION
        # --------------------------------------------------

        drop_columns = [TARGET]

        # CustomerID bukan fitur prediktor
        if "CustomerID" in data.columns:
            drop_columns.append("CustomerID")

        X = data.drop(
            columns=drop_columns
        ).copy()

        if X.shape[1] == 0:
            raise ValueError(
                "Tidak ditemukan fitur prediktor."
            )

        # --------------------------------------------------
        # D. REMOVE FULLY EMPTY FEATURES
        # --------------------------------------------------

        empty_columns = X.columns[
            X.isna().all()
        ].tolist()

        if empty_columns:
            X = X.drop(columns=empty_columns)

        if X.shape[1] == 0:
            raise ValueError(
                "Seluruh fitur memiliki nilai kosong."
            )

        # --------------------------------------------------
        # E. IDENTIFY FEATURE TYPES
        # --------------------------------------------------

        numeric_features = X.select_dtypes(
            include=["number"]
        ).columns.tolist()

        categorical_features = X.select_dtypes(
            exclude=["number"]
        ).columns.tolist()

        if not numeric_features and not categorical_features:
            raise ValueError(
                "Tidak ditemukan fitur numerik maupun kategorikal."
            )

        # Pastikan semua fitur terklasifikasi
        if (
            len(numeric_features) + len(categorical_features)
            != X.shape[1]
        ):
            raise ValueError(
                "Terdapat fitur yang belum terklasifikasi."
            )

        # --------------------------------------------------
        # F. NUMERICAL PREPROCESSING
        # --------------------------------------------------

        numeric_transformer = Pipeline(
            steps=[
                (
                    "imputer",
                    SimpleImputer(
                        strategy="median"
                    )
                ),
                (
                    "scaler",
                    MinMaxScaler()
                )
            ]
        )

        # --------------------------------------------------
        # G. CATEGORICAL PREPROCESSING
        # --------------------------------------------------

        categorical_transformer = Pipeline(
            steps=[
                (
                    "imputer",
                    SimpleImputer(
                        strategy="most_frequent"
                    )
                ),
                (
                    "encoder",
                    OrdinalEncoder(
                        handle_unknown="use_encoded_value",
                        unknown_value=-1
                    )
                )
            ]
        )

        # --------------------------------------------------
        # H. COLUMN TRANSFORMER
        # --------------------------------------------------

        transformers = []

        if numeric_features:

            transformers.append(
                (
                    "num",
                    numeric_transformer,
                    numeric_features
                )
            )

        if categorical_features:

            transformers.append(
                (
                    "cat",
                    categorical_transformer,
                    categorical_features
                )
            )

        preprocessor = ColumnTransformer(
            transformers=transformers,
            remainder="drop"
        )

        # --------------------------------------------------
        # I. VALIDASI FITUR SMOTENC
        # --------------------------------------------------

        # Karena urutan ColumnTransformer adalah numerik
        # kemudian kategorikal, indeks kategorikal dimulai
        # setelah seluruh fitur numerik.

        categorical_indices = list(
            range(
                len(numeric_features),
                len(numeric_features) + len(categorical_features)
            )
        )

        # --------------------------------------------------
        # J. SAVE PREPROCESSING RESULTS
        # --------------------------------------------------

        st.session_state["dataset_clean"] = data

        st.session_state["X"] = X

        st.session_state["y"] = y

        st.session_state["preprocessor"] = preprocessor

        st.session_state["numeric_features"] = numeric_features

        # Alias untuk kompatibilitas dengan kode Hyperparameter
        st.session_state["numerical_features"] = numeric_features

        st.session_state["categorical_features"] = categorical_features

        st.session_state["categorical_indices"] = categorical_indices

        st.session_state["empty_columns"] = empty_columns

        st.session_state["jumlah_duplikat"] = jumlah_duplikat

        st.session_state["preprocessing_done"] = True

        # --------------------------------------------------
        # K. RESET HASIL PROSES LAMA
        # --------------------------------------------------

        downstream_keys = [

            # Train-Test Split
            "X_train",
            "X_test",
            "y_train",
            "y_test",
            "split_done",

            # Hyperparameter
            "baseline_pipeline",
            "baseline_cv_results",
            "baseline_cv_mean",
            "baseline_cv_std",
            "grid_search",
            "grid_search_no_smote",
            "grid_search_smote",
            "best_model_no_smote",
            "best_model_smote",
            "candidate_scores",
            "candidate_summary",
            "selected_model",
            "best_cv_f1",
            "best_model",
            "final_grid_search",
            "best_params",
            "hyperparameter_done",

            # Training
            "final_model",
            "training_done",
            "training_time",
            "final_model_params",

            # Evaluation
            "evaluation_done",
            "evaluation_results",

            # SHAP
            "shap_global_done",
            "shap_global_values",
            "shap_global_data",
            "shap_global_features",
            "shap_local_done",
            "shap_local_values",
            "shap_local_features",
            "shap_local_data",

            # Prediction
            "prediction_done",
            "latest_prediction",

            # Retention
            "retention_results",

            # Dashboard
            "dashboard_results"
        ]

        for key in downstream_keys:
            st.session_state.pop(key, None)

        # --------------------------------------------------
        # L. SUCCESS
        # --------------------------------------------------

        st.success(
            "Preprocessing berhasil disiapkan!"
        )

        st.info(
            "Data telah dibersihkan dan konfigurasi "
            "preprocessing berhasil dibuat. "
            "Data siap dilanjutkan ke tahap Train-Test Split."
        )

    except Exception as e:

        st.session_state["preprocessing_done"] = False

        st.error(
            f"Terjadi kesalahan: {str(e)}"
        )

# ==========================================================
# 8. DISPLAY PREPROCESSING RESULTS
# ==========================================================

if st.session_state.get("preprocessing_done", False):

    X = st.session_state["X"]

    y = st.session_state["y"]

    numeric_features = st.session_state["numeric_features"]

    categorical_features = st.session_state[
        "categorical_features"
    ]

    st.divider()

    st.markdown("### Hasil Preprocessing")

    # ------------------------------------------------------
    # DATA SUMMARY
    # ------------------------------------------------------

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Jumlah Data",
            f"{len(X):,}"
        )

    with col2:
        st.metric(
            "Jumlah Fitur",
            X.shape[1]
        )

    with col3:
        st.metric(
            "Duplikasi Dihapus",
            st.session_state["jumlah_duplikat"]
        )

    # ------------------------------------------------------
    # FEATURE INFORMATION
    # ------------------------------------------------------

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("#### Fitur Numerik")

        st.write(numeric_features)

        st.metric(
            "Jumlah Fitur Numerik",
            len(numeric_features)
        )

    with col2:

        st.markdown("#### Fitur Kategorikal")

        st.write(categorical_features)

        st.metric(
            "Jumlah Fitur Kategorikal",
            len(categorical_features)
        )

    # ------------------------------------------------------
    # TARGET DISTRIBUTION
    # ------------------------------------------------------

    st.markdown("#### Distribusi Target Churn")

    target_distribution = (
        y.value_counts()
        .reindex([0, 1], fill_value=0)
    )

    target_distribution_df = pd.DataFrame({
        "Kategori": ["Not Churn", "Churn"],
        "Jumlah Data": [
            target_distribution.loc[0],
            target_distribution.loc[1]
        ]
    })

    st.dataframe(
        target_distribution_df,
        use_container_width=True,
        hide_index=True
    )

    # ------------------------------------------------------
    # MISSING VALUE INFORMATION
    # ------------------------------------------------------

    with st.expander("Lihat Missing Value"):

        missing_data = pd.DataFrame({
            "Kolom": X.columns,
            "Tipe Fitur": [
                "Numerik" if col in numeric_features
                else "Kategorikal"
                for col in X.columns
            ],
            "Missing Value": X.isnull().sum().values
        })

        st.dataframe(
            missing_data,
            use_container_width=True,
            hide_index=True
        )

    # ------------------------------------------------------
    # EMPTY COLUMNS
    # ------------------------------------------------------

    if st.session_state["empty_columns"]:

        st.warning(
            "Kolom berikut dihapus karena seluruh nilainya kosong: "
            + ", ".join(st.session_state["empty_columns"])
        )

    # ------------------------------------------------------
    # DATA PREVIEW
    # ------------------------------------------------------

    with st.expander("Lihat Preview Data Prediktor"):

        st.dataframe(
            X.head(10),
            use_container_width=True
        )

    # ------------------------------------------------------
    # PREPROCESSING STATUS
    # ------------------------------------------------------

    st.success(
        "Data berhasil disiapkan untuk tahap Train-Test Split."
    )

    st.info(
        "Tahap selanjutnya: Train-Test Split dengan "
        "pembagian 80% data training dan 20% data testing."
    )

    st.caption(
        "Catatan: Pada tahap ini preprocessor belum di-fit. "
        "Proses fitting akan dilakukan di dalam pipeline "
        "Cross-Validation menggunakan data training."
    )

# ==========================================================
# 9. FOOTER
# ==========================================================

st.markdown("""
<div class="footer">
    <hr>
    <b>Customer Churn Prediction System</b><br>
    © 2026 All Rights Reserved | XGBoost + SHAP
</div>
""", unsafe_allow_html=True)
