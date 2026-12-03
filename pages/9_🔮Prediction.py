
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# =========================================================
# KONFIGURASI HALAMAN
# =========================================================

st.set_page_config(
    page_title="Customer Prediction",
    page_icon="🔮",
    layout="wide"
)

# =========================================================
# HEADER
# =========================================================

st.markdown("""
    <div style="
        background: linear-gradient(90deg, #123B68, #2874A6);
        padding: 22px;
        border-radius: 12px;
        margin-bottom: 20px;
    ">
        <h1 style="color:white; margin:0;">
            🔮 Customer Churn Prediction
        </h1>
        <p style="color:#EAF2F8; margin:5px 0 0 0;">
            Prediksi potensi churn pelanggan menggunakan
            algoritma XGBoost.
        </p>
    </div>
""", unsafe_allow_html=True)

st.write("""
Halaman Prediction digunakan untuk memprediksi kemungkinan
pelanggan melakukan churn berdasarkan karakteristik dan
perilaku pelanggan.

Masukkan informasi pelanggan pada formulir berikut,
kemudian jalankan prediksi menggunakan model XGBoost.
""")

# =========================================================
# CEK STATUS MODEL
# =========================================================

if not st.session_state.get("training_done", False):
    st.warning(
        "Model belum dilatih. Silakan lakukan proses Training terlebih dahulu."
    )
    st.stop()

final_model = st.session_state.get("final_model")

if final_model is None:
    st.error("Final model tidak ditemukan.")
    st.stop()

# =========================================================
# MENGAMBIL DATA REFERENSI FITUR
# =========================================================

X_train = st.session_state.get("X_train")

if X_train is None or len(X_train) == 0:
    st.error(
        "Data training tidak ditemukan. "
        "Silakan lakukan Train-Test Split terlebih dahulu."
    )
    st.stop()

# Fitur yang digunakan model berasal dari X_train.
feature_columns = list(X_train.columns)

# Mengidentifikasi fitur numerik dan kategorikal.
numeric_features = X_train.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_features = [
    col for col in feature_columns
    if col not in numeric_features
]

# =========================================================
# INFORMASI MODEL
# =========================================================

st.subheader("1. Informasi Model Prediksi")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Algoritma", "XGBoost")

with col2:
    st.metric("Jumlah Fitur", len(feature_columns))

with col3:
    st.metric("Jumlah Data Training", f"{len(X_train):,}")

st.divider()

# =========================================================
# FORM INPUT PELANGGAN
# =========================================================

st.subheader("2. Input Data Pelanggan")

st.write("""
Masukkan data pelanggan berdasarkan fitur yang digunakan
dalam proses pelatihan model.
""")

input_data = {}

with st.form("prediction_form"):

    st.markdown("#### Informasi Pelanggan")

    col_left, col_right = st.columns(2)

    for index, feature in enumerate(feature_columns):

        target_column = (
            col_left if index % 2 == 0 else col_right
        )

        with target_column:

            # ---------------------------------------------
            # FITUR NUMERIK
            # ---------------------------------------------

            if feature in numeric_features:

                values = pd.to_numeric(
                    X_train[feature],
                    errors="coerce"
                ).dropna()

                if len(values) > 0:

                    default_value = float(values.median())

                    min_value = float(values.min())
                    max_value = float(values.max())

                    # Menghindari min_value dan max_value sama
                    if min_value == max_value:

                        input_value = st.number_input(
                            feature,
                            value=default_value,
                            key=f"prediction_{feature}"
                        )

                    else:

                        input_value = st.number_input(
                            feature,
                            value=default_value,
                            key=f"prediction_{feature}"
                        )

                else:

                    input_value = st.number_input(
                        feature,
                        value=0.0,
                        key=f"prediction_{feature}"
                    )

                input_data[feature] = input_value

            # ---------------------------------------------
            # FITUR KATEGORIKAL
            # ---------------------------------------------

            else:

                categories = (
                    X_train[feature]
                    .dropna()
                    .unique()
                    .tolist()
                )

                if len(categories) > 0:

                    categories = sorted(
                        categories,
                        key=lambda x: str(x)
                    )

                    selected_value = st.selectbox(
                        feature,
                        options=categories,
                        format_func=lambda x: str(x),
                        key=f"prediction_{feature}"
                    )

                    input_data[feature] = selected_value

                else:

                    input_value = st.text_input(
                        feature,
                        key=f"prediction_{feature}"
                    )

                    input_data[feature] = input_value

    st.divider()

    submitted = st.form_submit_button(
        "🔍 Prediksi Churn Pelanggan",
        type="primary",
        use_container_width=True
    )

# =========================================================
# PROSES PREDIKSI
# =========================================================

if submitted:

    try:

        # Membuat DataFrame dengan urutan fitur yang sama
        # seperti data training.

        customer_data = pd.DataFrame(
            [input_data],
            columns=feature_columns
        )

        # Memastikan data numerik memiliki tipe yang sesuai
        for feature in numeric_features:

            customer_data[feature] = pd.to_numeric(
                customer_data[feature],
                errors="coerce"
            )

        # Melakukan prediksi menggunakan final model
        prediction = int(
            final_model.predict(customer_data)[0]
        )

        probability = final_model.predict_proba(
            customer_data
        )[0]

        # Mengambil probabilitas kelas Churn (kelas 1)
        classes = list(final_model.classes_)

        churn_class_index = classes.index(1)

        churn_probability = float(
            probability[churn_class_index]
        )

        not_churn_probability = 1 - churn_probability

        # Menentukan label hasil prediksi
        prediction_label = (
            "Churn" if prediction == 1 else "Not Churn"
        )

        # Menyimpan hasil prediksi
        prediction_result = {
            "customer_data": customer_data,
            "prediction": prediction,
            "prediction_label": prediction_label,
            "churn_probability": churn_probability,
            "not_churn_probability": not_churn_probability
        }

        st.session_state["latest_prediction"] = prediction_result

        st.session_state["prediction_done"] = True

    except Exception as e:

        st.error(
            f"Terjadi kesalahan saat melakukan prediksi: {e}"
        )

# =========================================================
# MENAMPILKAN HASIL PREDIKSI
# =========================================================

if st.session_state.get("prediction_done", False):

    result = st.session_state["latest_prediction"]

    prediction = result["prediction"]
    prediction_label = result["prediction_label"]

    churn_probability = result["churn_probability"]
    not_churn_probability = result["not_churn_probability"]

    st.divider()

    st.subheader("3. Hasil Prediksi Pelanggan")

    # -----------------------------------------------------
    # HASIL PREDIKSI
    # -----------------------------------------------------

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("#### Status Prediksi")

        if prediction == 1:

            st.error(
                "⚠️ CHURN"
            )

            st.write(
                "Model memprediksi pelanggan berpotensi melakukan churn."
            )

        else:

            st.success(
                "✅ NOT CHURN"
            )

            st.write(
                "Model memprediksi pelanggan tidak berpotensi melakukan churn."
            )

    with col2:

        st.markdown("#### Probabilitas Churn")

        st.metric(
            "Churn Probability",
            f"{churn_probability * 100:.2f}%"
        )

        st.progress(
            churn_probability
        )

        st.caption(
            f"Probabilitas Not Churn: "
            f"{not_churn_probability * 100:.2f}%"
        )

    # -----------------------------------------------------
    # VISUALISASI PROBABILITAS
    # -----------------------------------------------------

    st.divider()

    st.subheader("4. Visualisasi Probabilitas Prediksi")

    probability_df = pd.DataFrame({
        "Kategori": ["Not Churn", "Churn"],
        "Probabilitas": [
            not_churn_probability * 100,
            churn_probability * 100
        ]
    })

    fig, ax = plt.subplots(figsize=(8, 4))

    bars = ax.bar(
        probability_df["Kategori"],
        probability_df["Probabilitas"]
    )

    ax.set_title(
        "Customer Churn Prediction Probability",
        fontsize=14,
        fontweight="bold"
    )

    ax.set_ylabel("Probability (%)")

    ax.set_ylim(0, 100)

    ax.grid(
        axis="y",
        alpha=0.3
    )

    for bar in bars:

        height = bar.get_height()

        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height + 1,
            f"{height:.2f}%",
            ha="center",
            fontsize=11
        )

    plt.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

    # -----------------------------------------------------
    # DATA PELANGGAN YANG DIPREDIKSI
    # -----------------------------------------------------

    st.divider()

    st.subheader("5. Data Pelanggan yang Dianalisis")

    st.dataframe(
        result["customer_data"],
        use_container_width=True
    )

    # -----------------------------------------------------
    # REKOMENDASI AWAL
    # -----------------------------------------------------

    st.divider()

    st.subheader("6. Rekomendasi Awal")

    if prediction == 1:

        st.warning("""
        **Pelanggan terindikasi berpotensi churn.**

        Beberapa tindakan retensi yang dapat dipertimbangkan:

        - Menghubungi pelanggan untuk mengetahui kendala yang dialami.
        - Memberikan penawaran atau kupon yang relevan.
        - Mengevaluasi pengalaman pelanggan saat menggunakan layanan.
        - Memberikan layanan khusus sesuai kebutuhan pelanggan.

        Rekomendasi ini merupakan saran awal dan perlu disesuaikan
        dengan karakteristik pelanggan.
        """)

    else:

        st.success("""
        **Pelanggan diprediksi tidak berpotensi churn.**

        Beberapa tindakan yang dapat dipertimbangkan:

        - Mempertahankan kualitas layanan.
        - Menjaga komunikasi dengan pelanggan.
        - Memberikan program loyalitas yang sesuai.
        - Memantau perubahan perilaku pelanggan secara berkala.
        """)

    # -----------------------------------------------------
    # DOWNLOAD HASIL PREDIKSI
    # -----------------------------------------------------

    st.divider()

    st.subheader("7. Download Hasil Prediksi")

    download_data = result["customer_data"].copy()

    download_data["Prediction"] = prediction_label

    download_data["Churn Probability"] = churn_probability

    download_data["Not Churn Probability"] = not_churn_probability

    csv = download_data.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="📥 Download Hasil Prediksi (CSV)",
        data=csv,
        file_name="hasil_prediksi_customer_churn.csv",
        mime="text/csv",
        use_container_width=True
    )

else:

    st.info(
        "Silakan isi formulir pelanggan dan klik "
        "'Prediksi Churn Pelanggan' untuk melihat hasil prediksi."
    )

# =========================================================
# FOOTER
# =========================================================

st.divider()

st.markdown("""
    <div style="text-align:center; color:gray; padding:10px;">
        Customer Churn Prediction using XGBoost and SHAP
        <br>
        © 2026
    </div>
""", unsafe_allow_html=True)
