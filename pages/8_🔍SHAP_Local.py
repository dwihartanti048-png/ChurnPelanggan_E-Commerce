
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import shap

from scipy import sparse

# =========================================================
# 1. KONFIGURASI HALAMAN
# =========================================================

st.set_page_config(
    page_title="SHAP Local",
    page_icon="👤",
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
            👤 SHAP Local Explanation
        </h1>
        <p style="color:#EAF2F8; margin:5px 0 0 0;">
            Interpretasi prediksi churn pelanggan secara individual
            menggunakan SHAP.
        </p>
    </div>
""", unsafe_allow_html=True)

st.write("""
Halaman SHAP Local digunakan untuk menjelaskan alasan model
XGBoost memprediksi seorang pelanggan sebagai Churn atau
Not Churn. Analisis dilakukan dengan melihat kontribusi
setiap fitur terhadap hasil prediksi pelanggan tersebut.
""")

# =========================================================
# 3. CEK STATUS TRAINING DAN DATA TESTING
# =========================================================

if not st.session_state.get("training_done", False):
    st.warning(
        "Model belum dilatih. Silakan lakukan proses Training terlebih dahulu."
    )
    st.stop()

if not st.session_state.get("split_done", False):
    st.warning(
        "Data Train-Test Split belum tersedia."
    )
    st.stop()

final_model = st.session_state.get("final_model")
X_test = st.session_state.get("X_test")
y_test = st.session_state.get("y_test")

if final_model is None:
    st.error("Final model tidak ditemukan.")
    st.stop()

if X_test is None or len(X_test) == 0:
    st.error("Data testing tidak tersedia atau kosong.")
    st.stop()

# =========================================================
# 4. MENGAMBIL MODEL DAN PREPROCESSOR
# =========================================================

if not hasattr(final_model, "named_steps"):
    st.error(
        "Model bukan Pipeline yang dikenali. "
        "Pastikan model berasal dari proses Training."
    )
    st.stop()

pipeline_steps = final_model.named_steps

if "preprocessor" not in pipeline_steps:
    st.error(
        "Preprocessor tidak ditemukan dalam pipeline model."
    )
    st.stop()

if "xgb" not in pipeline_steps:
    st.error(
        "Komponen XGBoost dengan nama 'xgb' tidak ditemukan."
    )
    st.stop()

preprocessor = pipeline_steps["preprocessor"]
xgb_model = pipeline_steps["xgb"]

# =========================================================
# 5. MEMERIKSA KETERSEDIAAN SHAP GLOBAL
# =========================================================

if not st.session_state.get("shap_global_done", False):
    st.warning(
        "SHAP Global belum dijalankan. "
        "Silakan jalankan analisis SHAP Global terlebih dahulu."
    )
    st.stop()

global_features = st.session_state.get(
    "shap_global_features"
)

global_values = st.session_state.get(
    "shap_global_values"
)

if global_features is None or global_values is None:
    st.error(
        "Nama fitur atau nilai SHAP Global tidak ditemukan. "
        "Silakan ulangi analisis SHAP Global."
    )
    st.stop()

# =========================================================
# 6. INFORMASI DATA
# =========================================================

st.subheader("1. Informasi Data Pelanggan")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "Jumlah Data Testing",
        f"{len(X_test):,}"
    )

with col2:
    st.metric(
        "Jumlah Fitur Awal",
        X_test.shape[1]
    )

with col3:
    st.metric(
        "Model",
        "XGBoost"
    )

st.divider()

# =========================================================
# 7. MEMILIH DATA PELANGGAN
# =========================================================

st.subheader("2. Pilih Pelanggan yang Akan Dianalisis")

st.write("""
Pilih salah satu baris data testing untuk melihat penjelasan
prediksi churn secara individual.
""")

selected_position = st.selectbox(
    "Pilih Nomor Data Pelanggan",
    options=list(range(len(X_test))),
    format_func=lambda x: f"Pelanggan ke-{x + 1}",
    index=0
)

selected_customer = X_test.iloc[[selected_position]]

actual_label = None

if y_test is not None:
    actual_label = np.asarray(y_test).ravel()[selected_position]

# =========================================================
# 8. INFORMASI FITUR PELANGGAN
# =========================================================

st.subheader("3. Informasi Fitur Pelanggan")

customer_display = selected_customer.T.reset_index()

customer_display.columns = [
    "Fitur",
    "Nilai"
]

st.dataframe(
    customer_display,
    use_container_width=True,
    hide_index=True
)

st.divider()

# =========================================================
# 9. HASIL PREDIKSI MODEL
# =========================================================

st.subheader("4. Hasil Prediksi Pelanggan")

try:

    predicted_class = int(
        final_model.predict(selected_customer)[0]
    )

    if not hasattr(final_model, "predict_proba"):
        raise ValueError(
            "Model tidak memiliki fungsi predict_proba()."
        )

    probabilities = final_model.predict_proba(
        selected_customer
    )[0]

    model_classes = np.asarray(final_model.classes_)

    if 1 not in model_classes:
        raise ValueError(
            "Kelas Churn (1) tidak ditemukan dalam model."
        )

    churn_index = np.where(model_classes == 1)[0][0]

    predicted_probability = float(
        probabilities[churn_index]
    )

    predicted_label = (
        "Churn" if predicted_class == 1 else "Not Churn"
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Prediksi Pelanggan",
            predicted_label
        )

    with col2:
        st.metric(
            "Probabilitas Churn",
            f"{predicted_probability * 100:.2f}%"
        )

    with col3:

        if actual_label is not None:

            actual_text = (
                "Churn" if int(actual_label) == 1
                else "Not Churn"
            )

            st.metric(
                "Kelas Aktual",
                actual_text
            )

        else:
            st.metric(
                "Kelas Aktual",
                "Tidak tersedia"
            )

    if predicted_class == 1:
        st.warning(
            "Model mengidentifikasi pelanggan ini sebagai "
            "pelanggan yang berpotensi melakukan churn."
        )
    else:
        st.success(
            "Model mengidentifikasi pelanggan ini sebagai "
            "pelanggan yang tidak berpotensi melakukan churn."
        )

except Exception as e:

    st.error(
        f"Gagal melakukan prediksi: {e}"
    )
    st.stop()

st.divider()

# =========================================================
# 10. PROSES PERHITUNGAN SHAP LOCAL
# =========================================================

st.subheader("5. Proses Perhitungan SHAP Local")

st.write("""
Perhitungan SHAP Local menggunakan model XGBoost dan
preprocessor yang sama dengan SHAP Global. Pelanggan yang
dipilih ditransformasikan menggunakan pipeline preprocessing
sebelum nilai SHAP dihitung.
""")

if st.button(
    "🚀 Jalankan Analisis SHAP Local",
    type="primary",
    use_container_width=True
):

    try:

        with st.spinner(
            "Sedang menghitung kontribusi SHAP pelanggan..."
        ):

            # -------------------------------------------------
            # TRANSFORMASI DATA PELANGGAN
            # -------------------------------------------------

            X_transformed = preprocessor.transform(
                selected_customer
            )

            if sparse.issparse(X_transformed):
                X_transformed = X_transformed.toarray()

            X_transformed = np.asarray(
                X_transformed,
                dtype=float
            )

            # -------------------------------------------------
            # MENGGUNAKAN NAMA FITUR DARI SHAP GLOBAL
            # -------------------------------------------------

            feature_names = list(global_features)

            if len(feature_names) != X_transformed.shape[1]:
                raise ValueError(
                    "Jumlah fitur hasil preprocessing tidak sama "
                    "dengan jumlah fitur pada SHAP Global. "
                    "Jalankan ulang SHAP Global menggunakan model "
                    "Training yang sama."
                )

            X_local = pd.DataFrame(
                X_transformed,
                columns=feature_names
            )

            # -------------------------------------------------
            # MEMBUAT TREE EXPLAINER
            # -------------------------------------------------

            explainer = shap.TreeExplainer(
                xgb_model
            )

            # -------------------------------------------------
            # MENGHITUNG NILAI SHAP
            # -------------------------------------------------

            shap_result = explainer.shap_values(
                X_transformed,
                check_additivity=False
            )

            # -------------------------------------------------
            # MENANGANI FORMAT OUTPUT SHAP
            # -------------------------------------------------

            if isinstance(shap_result, list):

                if len(shap_result) > 1:
                    shap_values = np.asarray(shap_result[1])
                else:
                    shap_values = np.asarray(shap_result[0])

            else:
                shap_values = np.asarray(shap_result)

            if shap_values.ndim == 3:

                # Format: data x fitur x kelas
                if shap_values.shape[-1] > 1:
                    shap_values = shap_values[:, :, 1]

                # Format: data x kelas x fitur
                elif shap_values.shape[1] > 1:
                    shap_values = shap_values[:, 1, :]

                else:
                    shap_values = shap_values[:, :, 0]

            if shap_values.ndim != 2:
                raise ValueError(
                    "Format nilai SHAP tidak sesuai. "
                    "Diharapkan matriks dua dimensi."
                )

            if shap_values.shape[1] != len(feature_names):
                raise ValueError(
                    "Jumlah kolom SHAP tidak sama dengan jumlah fitur."
                )

            # -------------------------------------------------
            # MENGAMBIL KONTRIBUSI SATU PELANGGAN
            # -------------------------------------------------

            local_shap_values = shap_values[0]

            # -------------------------------------------------
            # MENGAMBIL BASE VALUE
            # -------------------------------------------------

            base_value = np.asarray(
                explainer.expected_value
            )

            if base_value.ndim == 0:

                base_value = float(base_value)

            elif base_value.size == 1:

                base_value = float(
                    base_value.reshape(-1)[0]
                )

            elif base_value.size == 2:

                base_value = float(
                    base_value.reshape(-1)[1]
                )

            else:

                raise ValueError(
                    "Format expected_value tidak dikenali."
                )

            # -------------------------------------------------
            # MEMBUAT SHAP EXPLANATION
            # -------------------------------------------------

            explanation = shap.Explanation(
                values=local_shap_values,
                base_values=base_value,
                data=X_local.iloc[0].values,
                feature_names=feature_names
            )

            # -------------------------------------------------
            # TABEL KONTRIBUSI FITUR
            # -------------------------------------------------

            contribution_df = pd.DataFrame({
                "Feature": feature_names,
                "Feature Value": X_local.iloc[0].values,
                "SHAP Value": local_shap_values
            })

            contribution_df["Direction"] = np.where(
                contribution_df["SHAP Value"] > 0,
                "Mendorong Churn",
                np.where(
                    contribution_df["SHAP Value"] < 0,
                    "Menjauhi Churn",
                    "Tidak Berpengaruh"
                )
            )

            contribution_df["Absolute SHAP"] = np.abs(
                contribution_df["SHAP Value"]
            )

            contribution_df = contribution_df.sort_values(
                by="Absolute SHAP",
                ascending=False
            ).reset_index(drop=True)

            # -------------------------------------------------
            # MENYIMPAN HASIL SHAP LOCAL
            # -------------------------------------------------

            st.session_state["shap_local_values"] = (
                local_shap_values
            )

            st.session_state["shap_local_features"] = (
                feature_names
            )

            st.session_state["shap_local_data"] = (
                X_local.iloc[0].values
            )

            st.session_state["shap_local_base_value"] = (
                base_value
            )

            st.session_state["shap_local_explanation"] = (
                explanation
            )

            st.session_state["shap_local_contribution"] = (
                contribution_df
            )

            st.session_state["shap_local_customer_position"] = (
                selected_position
            )

            st.session_state["shap_local_done"] = True

        st.success(
            "Analisis SHAP Local berhasil dilakukan!"
        )

    except Exception as e:

        st.session_state["shap_local_done"] = False

        st.error(
            f"Terjadi kesalahan saat menghitung SHAP Local: {e}"
        )

# =========================================================
# 11. MENAMPILKAN HASIL SHAP LOCAL
# =========================================================

if st.session_state.get("shap_local_done", False):

    # Pastikan hasil yang ditampilkan sesuai pelanggan terpilih
    saved_position = st.session_state.get(
        "shap_local_customer_position"
    )

    if saved_position != selected_position:

        st.info(
            "Pelanggan telah berubah. Klik tombol "
            "'Jalankan Analisis SHAP Local' untuk menghitung "
            "penjelasan pelanggan yang baru dipilih."
        )
        st.stop()

    local_shap_values = st.session_state.get(
        "shap_local_values"
    )

    feature_names = st.session_state.get(
        "shap_local_features"
    )

    local_data = st.session_state.get(
        "shap_local_data"
    )

    base_value = st.session_state.get(
        "shap_local_base_value"
    )

    explanation = st.session_state.get(
        "shap_local_explanation"
    )

    contribution_df = st.session_state.get(
        "shap_local_contribution"
    )

    if any(
        value is None
        for value in [
            local_shap_values,
            feature_names,
            local_data,
            base_value,
            explanation,
            contribution_df
        ]
    ):
        st.warning(
            "Hasil SHAP Local tidak lengkap. "
            "Silakan jalankan kembali analisis."
        )
        st.stop()

    st.divider()

    # =====================================================
    # 12. SHAP WATERFALL PLOT
    # =====================================================

    st.subheader("6. SHAP Waterfall Plot")

    st.write("""
    Waterfall Plot menunjukkan bagaimana kontribusi setiap fitur
    mengubah nilai dasar model (base value) hingga menghasilkan
    output prediksi untuk pelanggan yang dipilih.

    Nilai SHAP positif mendorong output model ke arah Churn,
    sedangkan nilai SHAP negatif mendorong output menjauhi Churn.
    """)

    try:

        fig, ax = plt.subplots(figsize=(11, 7))

        shap.plots.waterfall(
            explanation,
            max_display=15,
            show=False
        )

        plt.tight_layout()

        st.pyplot(
            plt.gcf(),
            clear_figure=True
        )

        plt.close("all")

    except Exception as e:

        st.warning(
            f"Waterfall Plot tidak dapat ditampilkan: {e}"
        )

    # =====================================================
    # 13. SHAP FORCE PLOT
    # =====================================================

    st.divider()
    st.subheader("7. SHAP Force Plot")

    st.write("""
    Force Plot memperlihatkan kontribusi fitur yang mendorong
    prediksi ke arah Churn dan fitur yang mendorong prediksi
    menjauhi Churn.
    """)

    try:

        shap.force_plot(
            base_value,
            local_shap_values,
            local_data,
            feature_names=feature_names,
            matplotlib=True,
            show=False
        )

        plt.gcf().set_size_inches(14, 4)
        plt.tight_layout()

        st.pyplot(
            plt.gcf(),
            clear_figure=True
        )

        plt.close("all")

    except Exception as e:

        st.warning(
            f"Force Plot tidak dapat ditampilkan: {e}"
        )

    # =====================================================
    # 14. TABEL KONTRIBUSI FITUR
    # =====================================================

    st.divider()
    st.subheader("8. Tabel Kontribusi Fitur")

    st.dataframe(
        contribution_df.style.format({
            "SHAP Value": "{:.6f}",
            "Absolute SHAP": "{:.6f}",
            "Feature Value": "{:.4f}"
        }),
        use_container_width=True,
        hide_index=True
    )

    # =====================================================
    # 15. FITUR YANG PALING BERPENGARUH
    # =====================================================

    st.divider()
    st.subheader("9. Faktor yang Paling Memengaruhi Prediksi")

    top_features = contribution_df.head(5)

    for _, row in top_features.iterrows():

        if row["SHAP Value"] > 0:

            st.markdown(
                f"- **{row['Feature']}**: "
                f"mendorong output model ke arah Churn "
                f"(SHAP = {row['SHAP Value']:.6f})."
            )

        elif row["SHAP Value"] < 0:

            st.markdown(
                f"- **{row['Feature']}**: "
                f"mendorong output model menjauhi Churn "
                f"(SHAP = {row['SHAP Value']:.6f})."
            )

        else:

            st.markdown(
                f"- **{row['Feature']}**: "
                f"tidak memberikan kontribusi pada output model "
                f"(SHAP = 0)."
            )

    # =====================================================
    # 16. DOWNLOAD HASIL SHAP LOCAL
    # =====================================================

    st.divider()
    st.subheader("10. Download Hasil Analisis")

    csv = contribution_df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="📥 Download Hasil SHAP Local",
        data=csv,
        file_name=f"shap_local_pelanggan_{selected_position + 1}.csv",
        mime="text/csv",
        use_container_width=True
    )

    # =====================================================
    # 17. KESIMPULAN
    # =====================================================

    st.divider()
    st.subheader("11. Ringkasan Interpretasi")

    st.markdown(f"""
    Berdasarkan hasil analisis SHAP Local, model XGBoost
    memprediksi pelanggan yang dipilih sebagai **{predicted_label}**
    dengan probabilitas churn sebesar
    **{predicted_probability * 100:.2f}%**.

    Interpretasi SHAP menunjukkan kontribusi masing-masing fitur
    terhadap output model untuk pelanggan tersebut.

    Informasi ini dapat digunakan untuk memahami alasan di balik
    prediksi model dan menjadi salah satu pertimbangan dalam
    menentukan pendekatan retensi pelanggan.
    """)

    st.caption("""
    Catatan metodologi:

    Nilai SHAP pada halaman ini menjelaskan kontribusi fitur
    terhadap raw output (margin) model XGBoost untuk kelas positif.
    Nilai tersebut bukan probabilitas secara langsung.

    Interpretasi SHAP menunjukkan kontribusi terhadap output
    model, bukan hubungan sebab-akibat.
    """)

else:

    st.info(
        "Hasil analisis SHAP Local belum tersedia. "
        "Pilih pelanggan kemudian klik tombol "
        "'Jalankan Analisis SHAP Local'."
    )

# =========================================================
# 18. FOOTER
# =========================================================

st.divider()

st.markdown("""
    <div style="text-align:center; color:gray; padding:10px;">
        Customer Churn Prediction using XGBoost and SHAP
        <br>
        © 2026
    </div>
""", unsafe_allow_html=True)
