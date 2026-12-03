
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# =========================================================
# 1. KONFIGURASI HALAMAN
# =========================================================

st.set_page_config(
    page_title="Customer Prediction",
    page_icon="🔮",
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
            🔮 Customer Churn Prediction
        </h1>
        <p style="color:#EAF2F8; margin:5px 0 0 0;">
            Prediksi potensi churn pelanggan menggunakan
            model XGBoost.
        </p>
    </div>
""", unsafe_allow_html=True)

st.write("""
Halaman Prediction digunakan untuk memprediksi potensi churn
pelanggan berdasarkan karakteristik dan perilaku pelanggan.
Pengguna dapat memasukkan data pelanggan, kemudian sistem
akan menghasilkan prediksi berdasarkan model XGBoost yang
telah dilatih.
""")

# =========================================================
# 3. CEK STATUS MODEL
# =========================================================

if not st.session_state.get("training_done", False):
    st.warning(
        "Model belum dilatih. Silakan lakukan proses Training terlebih dahulu."
    )
    st.stop()

if not st.session_state.get("preprocessing_done", False):
    st.warning(
        "Preprocessing belum selesai. Silakan lakukan preprocessing terlebih dahulu."
    )
    st.stop()

final_model = st.session_state.get("final_model")

if final_model is None:
    st.error(
        "Final model tidak ditemukan. Silakan ulangi proses Training."
    )
    st.stop()

# =========================================================
# 4. MENGAMBIL DATA REFERENSI
# =========================================================

X_train = st.session_state.get("X_train")

if X_train is None:
    X_train = st.session_state.get("X")

if X_train is None:
    st.error(
        "Data referensi tidak ditemukan. "
        "Periksa kembali halaman Preprocessing dan Train-Test Split."
    )
    st.stop()

# Mengambil fitur asli yang digunakan model
feature_names = list(X_train.columns)

if len(feature_names) == 0:
    st.error("Daftar fitur prediktor tidak ditemukan.")
    st.stop()

# =========================================================
# 5. INFORMASI MODEL
# =========================================================

st.subheader("1. Informasi Model Prediksi")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "Model Prediksi",
        "XGBoost"
    )

with col2:
    st.metric(
        "Jumlah Fitur",
        len(feature_names)
    )

with col3:
    st.metric(
        "Status Model",
        "Siap Digunakan"
    )

st.divider()

# =========================================================
# 6. FUNGSI PEMBENTUKAN FORM INPUT
# =========================================================

def get_numeric_default(series):
    values = pd.to_numeric(series, errors="coerce").dropna()

    if len(values) == 0:
        return 0.0

    return float(values.median())


def get_categorical_options(series):
    values = series.dropna().unique().tolist()

    # Menjaga urutan pilihan sesuai data
    return values


def build_customer_form():

    customer_data = {}

    numeric_features = st.session_state.get(
        "numeric_features",
        st.session_state.get("numerical_features", [])
    )

    categorical_features = st.session_state.get(
        "categorical_features",
        []
    )

    col1, col2 = st.columns(2)

    for index, feature in enumerate(feature_names):

        reference_series = X_train[feature]

        if feature in numeric_features:

            default_value = get_numeric_default(
                reference_series
            )

            with (col1 if index % 2 == 0 else col2):

                customer_data[feature] = st.number_input(
                    label=str(feature),
                    value=default_value,
                    key=f"prediction_{feature}",
                    help=(
                        "Masukkan nilai fitur sesuai karakteristik "
                        "pelanggan."
                    )
                )

        else:

            options = get_categorical_options(
                reference_series
            )

            with (col1 if index % 2 == 0 else col2):

                if len(options) > 0:

                    customer_data[feature] = st.selectbox(
                        label=str(feature),
                        options=options,
                        key=f"prediction_{feature}",
                        help=(
                            "Pilih kategori sesuai data pelanggan."
                        )
                    )

                else:

                    customer_data[feature] = st.text_input(
                        label=str(feature),
                        key=f"prediction_{feature}",
                        help="Masukkan nilai kategori pelanggan."
                    )

    return customer_data


# =========================================================
# 7. FORM INPUT DATA PELANGGAN
# =========================================================

st.subheader("2. Input Data Pelanggan")

st.write("""
Masukkan karakteristik pelanggan pada kolom berikut.
Nilai awal setiap fitur diambil dari median data numerik
atau kategori yang tersedia pada data training.
""")

with st.form("customer_prediction_form"):

    customer_data = build_customer_form()

    submitted = st.form_submit_button(
        "🔍 Prediksi Churn Pelanggan",
        type="primary",
        use_container_width=True
    )

# =========================================================
# 8. PROSES PREDIKSI
# =========================================================

if submitted:

    try:

        with st.spinner("Sedang melakukan prediksi..."):

            # Membentuk DataFrame dengan urutan fitur yang benar
            input_df = pd.DataFrame(
                [customer_data],
                columns=feature_names
            )

            # Menyamakan tipe data numerik dengan data training
            for feature in feature_names:

                if feature in st.session_state.get(
                    "numeric_features",
                    st.session_state.get("numerical_features", [])
                ):

                    input_df[feature] = pd.to_numeric(
                        input_df[feature],
                        errors="coerce"
                    )

            # -------------------------------------------------
            # PREDIKSI KELAS
            # -------------------------------------------------

            predicted_class = int(
                final_model.predict(input_df)[0]
            )

            # -------------------------------------------------
            # PREDIKSI PROBABILITAS
            # -------------------------------------------------

            if not hasattr(final_model, "predict_proba"):
                raise ValueError(
                    "Model tidak memiliki fungsi predict_proba()."
                )

            probabilities = final_model.predict_proba(
                input_df
            )[0]

            model_classes = np.asarray(
                final_model.classes_
            )

            if 1 not in model_classes or 0 not in model_classes:
                raise ValueError(
                    "Model harus memiliki kelas Not Churn (0) "
                    "dan Churn (1)."
                )

            churn_index = np.where(
                model_classes == 1
            )[0][0]

            not_churn_index = np.where(
                model_classes == 0
            )[0][0]

            churn_probability = float(
                probabilities[churn_index]
            )

            not_churn_probability = float(
                probabilities[not_churn_index]
            )

            prediction_label = (
                "Churn"
                if predicted_class == 1
                else "Not Churn"
            )

            # -------------------------------------------------
            # MENYIMPAN HASIL PREDIKSI
            # -------------------------------------------------

            latest_prediction = {
                "customer_data": customer_data,
                "prediction": predicted_class,
                "prediction_label": prediction_label,
                "churn_probability": churn_probability,
                "not_churn_probability": not_churn_probability
            }

            st.session_state["latest_prediction"] = (
                latest_prediction
            )

            st.session_state["prediction_done"] = True

        st.success("Prediksi pelanggan berhasil dilakukan!")

    except Exception as e:

        st.session_state["prediction_done"] = False

        st.error(
            f"Terjadi kesalahan saat melakukan prediksi: {e}"
        )

# =========================================================
# 9. MENAMPILKAN HASIL PREDIKSI
# =========================================================

if st.session_state.get("prediction_done", False):

    results = st.session_state.get(
        "latest_prediction"
    )

    if results is None:
        st.warning("Hasil prediksi tidak ditemukan.")
        st.stop()

    st.divider()
    st.subheader("3. Hasil Prediksi Churn")

    predicted_class = results["prediction"]
    prediction_label = results["prediction_label"]

    churn_probability = results["churn_probability"]
    not_churn_probability = results["not_churn_probability"]

    col1, col2, col3 = st.columns(3)

    with col1:

        st.metric(
            "Hasil Prediksi",
            prediction_label
        )

    with col2:

        st.metric(
            "Probabilitas Churn",
            f"{churn_probability * 100:.2f}%"
        )

    with col3:

        st.metric(
            "Probabilitas Not Churn",
            f"{not_churn_probability * 100:.2f}%"
        )

    if predicted_class == 1:

        st.warning("""
        **Pelanggan diprediksi berpotensi melakukan churn.**

        Pelanggan ini dapat menjadi perhatian dalam penyusunan
        strategi retensi pelanggan.
        """)

    else:

        st.success("""
        **Pelanggan diprediksi tidak berpotensi melakukan churn.**

        Pelanggan ini dapat tetap dipantau untuk menjaga
        kepuasan dan loyalitas pelanggan.
        """)

    # =====================================================
    # 10. VISUALISASI PROBABILITAS
    # =====================================================

    st.divider()
    st.subheader("4. Visualisasi Probabilitas Prediksi")

    fig, ax = plt.subplots(figsize=(8, 4))

    labels = [
        "Not Churn",
        "Churn"
    ]

    values = [
        not_churn_probability * 100,
        churn_probability * 100
    ]

    bars = ax.barh(
        labels,
        values
    )

    ax.set_xlim(0, 100)

    ax.set_xlabel("Probability (%)")

    ax.set_title(
        "Customer Churn Prediction Probability",
        fontsize=13,
        fontweight="bold"
    )

    ax.grid(
        axis="x",
        alpha=0.3
    )

    for bar, value in zip(bars, values):

        ax.text(
            value + 1,
            bar.get_y() + bar.get_height() / 2,
            f"{value:.2f}%",
            va="center"
        )

    plt.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

    # =====================================================
    # 11. INFORMASI DATA PELANGGAN
    # =====================================================

    st.divider()
    st.subheader("5. Data Pelanggan yang Diprediksi")

    customer_display = pd.DataFrame(
        [results["customer_data"]]
    ).T.reset_index()

    customer_display.columns = [
        "Fitur",
        "Nilai"
    ]

    st.dataframe(
        customer_display,
        use_container_width=True,
        hide_index=True
    )

    # =====================================================
    # 12. DOWNLOAD HASIL PREDIKSI
    # =====================================================

    st.divider()
    st.subheader("6. Download Hasil Prediksi")

    prediction_export = pd.DataFrame({
        "Prediction": [prediction_label],
        "Churn Probability": [churn_probability],
        "Not Churn Probability": [not_churn_probability]
    })

    customer_export = pd.DataFrame(
        [results["customer_data"]]
    )

    export_df = pd.concat(
        [
            customer_export,
            prediction_export
        ],
        axis=1
    )

    csv = export_df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="📥 Download Hasil Prediksi (CSV)",
        data=csv,
        file_name="hasil_prediksi_customer_churn.csv",
        mime="text/csv",
        use_container_width=True
    )

    # =====================================================
    # 13. RINGKASAN PREDIKSI
    # =====================================================

    st.divider()
    st.subheader("7. Ringkasan Hasil Prediksi")

    st.markdown(f"""
    Berdasarkan data pelanggan yang dimasukkan, model XGBoost
    menghasilkan prediksi **{prediction_label}** dengan
    probabilitas churn sebesar
    **{churn_probability * 100:.2f}%**.

    Hasil prediksi ini dapat digunakan sebagai informasi awal
    untuk mengidentifikasi pelanggan yang berpotensi melakukan
    churn dan menjadi dasar dalam penyusunan strategi retensi
    pelanggan.
    """)

    st.caption("""
    Catatan: Probabilitas merupakan keluaran model berdasarkan
    data yang dimasukkan. Hasil prediksi bukan kepastian bahwa
    pelanggan akan melakukan churn.
    """)

else:

    st.info(
        "Belum ada hasil prediksi. Silakan masukkan data pelanggan "
        "dan klik tombol Prediksi Churn Pelanggan."
    )

# =========================================================
# 14. FOOTER
# =========================================================

st.divider()

st.markdown("""
    <div style="text-align:center; color:gray; padding:10px;">
        Customer Churn Prediction using XGBoost and SHAP
        <br>
        © 2026
    </div>
""", unsafe_allow_html=True)
