
import streamlit as st
import pandas as pd
from pathlib import Path

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler, OrdinalEncoder
from sklearn.compose import ColumnTransformer


# ======================================================
# PAGE CONFIGURATION
# ======================================================
st.set_page_config(
    page_title="Preprocessing - Customer Churn",
    page_icon="⚙️",
    layout="wide"
)


# ======================================================
# LOAD CSS
# ======================================================
def load_css():
    css_path = Path("assets/style.css")

    if css_path.exists():
        with open(css_path, "r", encoding="utf-8") as f:
            st.markdown(
                f"<style>{f.read()}</style>",
                unsafe_allow_html=True
            )


load_css()


# ======================================================
# HEADER
# ======================================================
st.markdown(
    """
    <div class="hero-banner">
        <h1>⚙️ Data Preprocessing</h1>
        <p>
            Persiapan data pelanggan sebelum pembentukan model
            prediksi customer churn menggunakan XGBoost.
        </p>
    </div>
    """,
    unsafe_allow_html=True
)

st.write("")


# ======================================================
# DEFINISI TARGET DAN FITUR
# ======================================================
TARGET = "Churn"
IDENTIFIER = "CustomerID"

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

FEATURES = NUMERICAL_FEATURES + CATEGORICAL_FEATURES


# ======================================================
# AMBIL DATASET
# ======================================================
if "dataset" not in st.session_state:
    st.warning(
        "Dataset belum tersedia. Silakan buka menu Dataset "
        "dan unggah file CSV terlebih dahulu."
    )
    st.stop()

df = st.session_state["dataset"].copy()


# ======================================================
# VALIDASI KOLOM DATASET
# ======================================================
required_columns = FEATURES + [TARGET]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    st.error(
        "Beberapa kolom yang diperlukan tidak ditemukan "
        "dalam dataset: "
        + ", ".join(missing_columns)
    )
    st.stop()


# ======================================================
# VALIDASI TIPE DATA
# ======================================================
st.subheader("1. Validasi Dataset")

st.write(
    "Sistem memeriksa kolom fitur dan target yang akan digunakan "
    "dalam pemodelan."
)

# Pastikan fitur numerik benar-benar berbentuk numerik.
X_raw = df[FEATURES].copy()

for col in NUMERICAL_FEATURES:
    X_raw[col] = pd.to_numeric(
        X_raw[col],
        errors="coerce"
    )

# Fitur kategorikal disimpan sebagai object agar konsisten.
for col in CATEGORICAL_FEATURES:
    X_raw[col] = X_raw[col].astype("object")

# Validasi target.
y_raw = df[TARGET].copy()

if y_raw.isna().any():
    st.error(
        "Kolom Churn memiliki nilai kosong. "
        "Perbaiki target sebelum melanjutkan."
    )
    st.stop()

# Terima label 0/1 dan nilai boolean.
if pd.api.types.is_bool_dtype(y_raw):
    y_raw = y_raw.astype(int)
else:
    try:
        y_raw = pd.to_numeric(y_raw, errors="raise")
    except (ValueError, TypeError):
        st.error(
            "Kolom Churn harus menggunakan label numerik 0 dan 1."
        )
        st.stop()

if set(y_raw.unique()) != {0, 1}:
    st.error(
        "Kolom Churn harus memiliki dua kelas, yaitu 0 dan 1. "
        "Pastikan 1 berarti churn dan 0 berarti tidak churn."
    )
    st.stop()

y_raw = y_raw.astype(int)

st.success(
    f"Dataset berhasil dibaca: {len(df):,} baris "
    f"dan {len(FEATURES)} fitur."
)


# ======================================================
# PREPROCESSING PIPELINES
# ======================================================
numeric_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", MinMaxScaler())
    ]
)

categorical_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        (
            "encoder",
            OrdinalEncoder(
                handle_unknown="use_encoded_value",
                unknown_value=-1
            )
        )
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_pipeline, NUMERICAL_FEATURES),
        ("cat", categorical_pipeline, CATEGORICAL_FEATURES)
    ],
    remainder="drop"
)


# ======================================================
# INFORMASI PREPROCESSING
# ======================================================
st.divider()
st.subheader("2. Metode Preprocessing")

col1, col2 = st.columns(2)

with col1:
    st.markdown("**Fitur numerik**")
    st.write(
        "- Missing value: median imputation\n"
        "- Scaling: Min-Max Scaling"
    )

with col2:
    st.markdown("**Fitur kategorikal**")
    st.write(
        "- Missing value: modus\n"
        "- Encoding: Ordinal Encoding"
    )

st.info(
    """
    Pada tahap ini, sistem baru menyiapkan konfigurasi preprocessing.
    Parameter imputasi, scaling, dan encoding akan dipelajari dari
    data training, bukan dari seluruh dataset, untuk membantu mencegah
    data leakage.
    """
)


# ======================================================
# PERSIAPAN DATA UNTUK TRAIN-TEST SPLIT
# ======================================================
st.divider()
st.subheader("3. Persiapan Data")

if st.button(
    "🚀 Siapkan Data untuk Preprocessing",
    use_container_width=True,
    type="primary"
):

    # Data fitur mentah dan target.
    X_to_save = X_raw.copy()
    y_to_save = y_raw.copy()

    # Simpan data mentah dan konfigurasi pipeline.
    st.session_state["X_raw"] = X_to_save
    st.session_state["y_raw"] = y_to_save
    st.session_state["preprocessor_config"] = preprocessor

    # Hapus hasil proses sebelumnya agar tidak tertukar.
    keys_to_clear = [
        "X_processed",
        "y",
        "preprocessor",
        "feature_names",
        "X_train",
        "X_test",
        "y_train",
        "y_test",
        "X_train_processed",
        "X_test_processed",
        "final_model",
        "model_metadata",
        "model_path",
        "evaluation_results",
        "shap_global_values",
        "shap_global_explanation",
        "shap_feature_names",
        "shap_X_sample",
        "shap_explainer",
        "prediction_results",
        "prediction_input",
        "retention_results",
        "final_grid_search",
        "grid_search_no_smote",
        "grid_search_smote",
        "selected_model",
        "best_params",
        "best_cv_f1"
    ]

    for key in keys_to_clear:
        st.session_state.pop(key, None)

    st.success(
        "Data berhasil disiapkan. Silakan lanjutkan ke "
        "menu Train-Test Split."
    )


# ======================================================
# RINGKASAN DATA
# ======================================================
if "X_raw" in st.session_state:

    X_display = st.session_state["X_raw"]
    y_display = st.session_state["y_raw"]

    st.divider()
    st.subheader("4. Ringkasan Data")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Jumlah Data",
        f"{X_display.shape[0]:,}"
    )

    c2.metric(
        "Jumlah Fitur",
        X_display.shape[1]
    )

    c3.metric(
        "Missing Value Fitur",
        int(X_display.isna().sum().sum())
    )

    c4.metric(
        "Jumlah Kelas",
        y_display.nunique()
    )

    st.markdown("### Preview Fitur Sebelum Transformasi")

    st.dataframe(
        X_display.head(10),
        use_container_width=True
    )

    st.markdown("### Missing Value per Fitur")

    missing_summary = (
        X_display.isna()
        .sum()
        .rename("Jumlah Missing Value")
        .reset_index()
        .rename(columns={"index": "Fitur"})
    )

    st.dataframe(
        missing_summary,
        use_container_width=True,
        hide_index=True
    )

    st.markdown("### Distribusi Target Churn")

    target_summary = (
        y_display.value_counts()
        .sort_index()
        .rename_axis("Churn")
        .reset_index(name="Jumlah")
    )

    target_summary["Label"] = target_summary["Churn"].map({
        0: "Tidak Churn",
        1: "Churn"
    })

    st.dataframe(
        target_summary,
        use_container_width=True,
        hide_index=True
    )

    st.success(
        "Data mentah dan konfigurasi preprocessing sudah tersedia "
        "di session state."
    )

    st.caption(
        "Catatan: CustomerID tidak digunakan sebagai fitur model. "
        "Fitur numerik yang tidak dapat dikonversi akan dianggap missing "
        "dan ditangani oleh median imputation saat preprocessing di-fit."
    )
