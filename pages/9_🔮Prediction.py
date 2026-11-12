
import streamlit as st
import pandas as pd
import numpy as np

from pathlib import Path


# =========================================================
# KONFIGURASI HALAMAN
# =========================================================
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="🔮",
    layout="wide"
)


# =========================================================
# LOAD CSS
# =========================================================
def load_css():
    css_path = Path("assets/style.css")

    if css_path.exists():
        with open(css_path, "r", encoding="utf-8") as f:
            st.markdown(
                f"<style>{f.read()}</style>",
                unsafe_allow_html=True
            )


load_css()


# =========================================================
# HEADER
# =========================================================
st.markdown(
    """
    <div class="hero-banner">
        <h1>🔮 Customer Churn Prediction</h1>
        <p>
            Prediksi potensi churn pelanggan menggunakan model XGBoost
            berdasarkan karakteristik dan perilaku pelanggan.
        </p>
    </div>
    """,
    unsafe_allow_html=True
)

st.write("")


# =========================================================
# DAFTAR FITUR
# Sesuai dengan Dataset.py
# =========================================================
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


# =========================================================
# VALIDASI MODEL
# =========================================================
if "final_model" not in st.session_state:
    st.warning(
        "Model belum tersedia. Silakan lakukan proses "
        "Hyperparameter Tuning dan Training terlebih dahulu."
    )
    st.stop()

model = st.session_state["final_model"]

if not hasattr(model, "named_steps"):
    st.error("Model yang tersimpan bukan pipeline yang diharapkan.")
    st.stop()

if "preprocessor" not in model.named_steps or "xgb" not in model.named_steps:
    st.error(
        "Pipeline harus memiliki langkah 'preprocessor' dan 'xgb'."
    )
    st.stop()


# =========================================================
# AMBIL DATASET UNTUK REFERENSI INPUT
# =========================================================
dataset = st.session_state.get("dataset")

if dataset is not None:
    missing_features = [
        col for col in FEATURES
        if col not in dataset.columns
    ]

    if missing_features:
        st.error(
            "Kolom dataset tidak sesuai dengan fitur model: "
            + ", ".join(missing_features)
        )
        st.stop()


def get_numeric_default(feature):
    """Mengambil median dari dataset sebagai nilai awal input."""
    if dataset is not None and feature in dataset.columns:
        values = pd.to_numeric(
            dataset[feature], errors="coerce"
        ).dropna()

        if not values.empty:
            return float(values.median())

    defaults = {
        "Tenure": 6,
        "CityTier": 1,
        "WarehouseToHome": 10,
        "HourSpendOnApp": 3,
        "NumberOfDeviceRegistered": 3,
        "SatisfactionScore": 3,
        "NumberOfAddress": 3,
        "Complain": 0,
        "OrderAmountHikeFromlastYear": 15,
        "CouponUsed": 1,
        "OrderCount": 2,
        "DaySinceLastOrder": 3,
        "CashbackAmount": 150
    }

    return float(defaults.get(feature, 0))


def get_categorical_options(feature):
    """Mengambil kategori yang tersedia pada dataset."""
    if dataset is not None and feature in dataset.columns:
        values = (
            dataset[feature]
            .dropna()
            .astype(str)
            .unique()
            .tolist()
        )

        if values:
            return sorted(values)

    fallback_options = {
        "PreferredLoginDevice": ["Mobile Phone", "Computer"],
        "PreferredPaymentMode": [
            "Debit Card",
            "Credit Card",
            "E wallet",
            "UPI",
            "Cash on Delivery",
            "COD"
        ],
        "Gender": ["Male", "Female"],
        "PreferedOrderCat": [
            "Laptop & Accessory",
            "Mobile Phone",
            "Fashion",
            "Grocery",
            "Others"
        ],
        "MaritalStatus": ["Single", "Married", "Divorced"]
    }

    return fallback_options.get(feature, ["Unknown"])


# =========================================================
# FORM INPUT PELANGGAN
# =========================================================
st.subheader("1. Masukkan Data Pelanggan")

st.write(
    "Isi informasi pelanggan di bawah ini. "
    "Nilai awal numerik diambil dari median dataset jika tersedia."
)

with st.form("customer_prediction_form"):

    st.markdown("### A. Informasi Numerik")

    numeric_values = {}

    numeric_cols = st.columns(3)

    for i, feature in enumerate(NUMERICAL_FEATURES):
        with numeric_cols[i % 3]:
            default_value = get_numeric_default(feature)

            if feature in ["CityTier", "NumberOfDeviceRegistered",
                           "SatisfactionScore", "NumberOfAddress",
                           "Complain", "CouponUsed", "OrderCount",
                           "DaySinceLastOrder", "Tenure"]:
                numeric_values[feature] = st.number_input(
                    feature,
                    min_value=0,
                    value=max(0, int(round(default_value))),
                    step=1,
                    help=f"Fitur model: {feature}"
                )
            else:
                numeric_values[feature] = st.number_input(
                    feature,
                    value=float(default_value),
                    step=1.0,
                    help=f"Fitur model: {feature}"
                )

    st.markdown("### B. Informasi Kategorikal")

    categorical_values = {}
    categorical_cols = st.columns(2)

    for i, feature in enumerate(CATEGORICAL_FEATURES):
        options = get_categorical_options(feature)

        with categorical_cols[i % 2]:
            categorical_values[feature] = st.selectbox(
                feature,
                options=options,
                help=f"Kategori fitur: {feature}"
            )

    submitted = st.form_submit_button(
        "🔮 Prediksi Customer Churn",
        type="primary",
        use_container_width=True
    )


# =========================================================
# PROSES PREDIKSI
# =========================================================
if submitted:

    input_data = {}

    # Urutan kolom harus konsisten dengan data training.
    for feature in NUMERICAL_FEATURES:
        input_data[feature] = numeric_values[feature]

    for feature in CATEGORICAL_FEATURES:
        input_data[feature] = categorical_values[feature]

    input_df = pd.DataFrame(
        [input_data],
        columns=FEATURES
    )

    try:
        prediction = int(model.predict(input_df)[0])

        probabilities = model.predict_proba(input_df)[0]
        model_classes = list(model.classes_)

        if 1 in model_classes:
            churn_index = model_classes.index(1)
            churn_probability = float(
                probabilities[churn_index]
            )
        else:
            churn_probability = None

        # Simpan hasil prediksi untuk menu lain jika diperlukan.
        st.session_state["prediction_results"] = {
            "input_data": input_df.copy(),
            "prediction": prediction,
            "churn_probability": churn_probability
        }

        st.session_state["prediction_input"] = input_df.copy()

    except Exception as e:
        st.error(f"Prediksi gagal dijalankan: {e}")
        st.stop()


# =========================================================
# TAMPILKAN HASIL PREDIKSI
# =========================================================
if "prediction_results" in st.session_state:

    results = st.session_state["prediction_results"]

    st.divider()
    st.subheader("2. Hasil Prediksi")

    prediction = results["prediction"]
    churn_probability = results["churn_probability"]

    col1, col2 = st.columns(2)

    with col1:
        if prediction == 1:
            st.error("Hasil Prediksi: CHURN")
            st.markdown(
                "Model mengklasifikasikan pelanggan sebagai "
                "**berpotensi churn**."
            )
        else:
            st.success("Hasil Prediksi: TIDAK CHURN")
            st.markdown(
                "Model mengklasifikasikan pelanggan sebagai "
                "**tidak churn**."
            )

    with col2:
        if churn_probability is not None:
            st.metric(
                "Probabilitas Churn",
                f"{churn_probability:.2%}"
            )
            st.progress(churn_probability)
        else:
            st.info(
                "Probabilitas kelas churn tidak tersedia."
            )

    st.caption(
        "Probabilitas merupakan estimasi model, bukan kepastian "
        "bahwa pelanggan akan berhenti menggunakan layanan."
    )

    # -----------------------------------------------------
    # KATEGORI RISIKO DESKRIPTIF
    # -----------------------------------------------------
    if churn_probability is not None:
        st.markdown("### Interpretasi Probabilitas")

        if churn_probability >= 0.70:
            st.warning(
                "Probabilitas churn tinggi menurut ambang "
                "operasional ilustratif 70%."
            )
        elif churn_probability >= 0.40:
            st.info(
                "Probabilitas churn berada pada tingkat menengah "
                "menurut ambang operasional ilustratif."
            )
        else:
            st.success(
                "Probabilitas churn relatif rendah menurut "
                "ambang operasional ilustratif."
            )

        st.caption(
            "Ambang 40% dan 70% hanyalah nilai awal untuk demonstrasi. "
            "Untuk penerapan nyata, tentukan ambang berdasarkan validasi "
            "model, biaya intervensi, dan kapasitas tim retensi."
        )

    # -----------------------------------------------------
    # DATA INPUT
    # -----------------------------------------------------
    st.markdown("### 3. Data yang Diprediksi")

    st.dataframe(
        results["input_data"],
        use_container_width=True
    )

    # -----------------------------------------------------
    # DOWNLOAD HASIL
    # -----------------------------------------------------
    export_df = results["input_data"].copy()
    export_df["Prediction"] = prediction
    export_df["Prediction_Label"] = (
        "Churn" if prediction == 1 else "Tidak Churn"
    )
    export_df["Churn_Probability"] = churn_probability

    st.download_button(
        label="⬇️ Unduh Hasil Prediksi (CSV)",
        data=export_df.to_csv(index=False).encode("utf-8"),
        file_name="customer_churn_prediction.csv",
        mime="text/csv"
    )

    # -----------------------------------------------------
    # SARAN TINDAK LANJUT
    # -----------------------------------------------------
    st.divider()
    st.subheader("4. Tindak Lanjut")

    if prediction == 1:
        st.markdown(
            """
            Berdasarkan hasil prediksi, pelanggan dapat diprioritaskan
            untuk **ditinjau lebih lanjut oleh tim retensi**.

            Beberapa langkah yang dapat dipertimbangkan:
            - Meninjau riwayat transaksi dan interaksi pelanggan.
            - Memeriksa keluhan atau kendala layanan yang tercatat.
            - Menawarkan bantuan atau program loyalitas yang relevan.
            - Mengevaluasi respons pelanggan setelah intervensi.
            """
        )
    else:
        st.markdown(
            """
            Model memprediksi pelanggan sebagai tidak churn. Perusahaan
            tetap dapat menjaga hubungan pelanggan melalui layanan yang
            konsisten, komunikasi yang relevan, dan program loyalitas.
            """
        )

    st.caption(
        "Saran tindak lanjut ini bersifat umum. Keputusan retensi "
        "sebaiknya mempertimbangkan konteks pelanggan dan kebijakan bisnis."
    )
