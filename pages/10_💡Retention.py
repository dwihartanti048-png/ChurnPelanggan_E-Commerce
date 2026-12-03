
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
    page_title="Customer Retention Strategy",
    page_icon="🎯",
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
            🎯 Customer Retention Strategy
        </h1>
        <p style="color:#EAF2F8; margin:5px 0 0 0;">
            Rekomendasi strategi retensi pelanggan berdasarkan
            prediksi churn XGBoost dan interpretasi SHAP.
        </p>
    </div>
""", unsafe_allow_html=True)

st.write("""
Halaman Retention digunakan untuk membantu mengidentifikasi
faktor yang mendorong prediksi churn dan menyusun rekomendasi
tindakan retensi berdasarkan karakteristik pelanggan.
""")

# =========================================================
# 3. CEK STATUS MODEL DAN PREDICTION
# =========================================================

if not st.session_state.get("training_done", False):
    st.warning(
        "Model belum dilatih. Silakan lakukan Training terlebih dahulu."
    )
    st.stop()

if not st.session_state.get("prediction_done", False):
    st.warning(
        "Hasil Prediction belum tersedia. "
        "Silakan lakukan prediksi pelanggan terlebih dahulu."
    )
    st.stop()

final_model = st.session_state.get("final_model")

latest_prediction = st.session_state.get(
    "latest_prediction"
)

if final_model is None:
    st.error("Final model tidak ditemukan.")
    st.stop()

if latest_prediction is None:
    st.error("Hasil prediksi pelanggan tidak ditemukan.")
    st.stop()

# =========================================================
# 4. MENGAMBIL DATA HASIL PREDICTION
# =========================================================

customer_data = latest_prediction.get(
    "customer_data"
)

predicted_class = latest_prediction.get(
    "prediction"
)

prediction_label = latest_prediction.get(
    "prediction_label"
)

churn_probability = latest_prediction.get(
    "churn_probability"
)

not_churn_probability = latest_prediction.get(
    "not_churn_probability"
)

if customer_data is None:
    st.error("Data pelanggan dari halaman Prediction tidak ditemukan.")
    st.stop()

if predicted_class is None or churn_probability is None:
    st.error("Informasi hasil prediksi tidak lengkap.")
    st.stop()

# Membentuk DataFrame satu pelanggan
customer_df = pd.DataFrame([customer_data])

# =========================================================
# 5. MENGAMBIL KOMPONEN PIPELINE
# =========================================================

if not hasattr(final_model, "named_steps"):
    st.error(
        "Final model tidak memiliki struktur Pipeline."
    )
    st.stop()

pipeline_steps = final_model.named_steps

if "preprocessor" not in pipeline_steps:
    st.error(
        "Preprocessor tidak ditemukan dalam pipeline."
    )
    st.stop()

if "xgb" not in pipeline_steps:
    st.error(
        "Model XGBoost tidak ditemukan dalam pipeline."
    )
    st.stop()

preprocessor = pipeline_steps["preprocessor"]
xgb_model = pipeline_steps["xgb"]

# =========================================================
# 6. HEADER HASIL PREDIKSI
# =========================================================

st.subheader("1. Hasil Prediksi Pelanggan")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "Prediksi Pelanggan",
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
    st.warning(
        "Pelanggan diprediksi berpotensi melakukan churn. "
        "Perlu dilakukan evaluasi faktor-faktor yang berkontribusi "
        "terhadap prediksi tersebut."
    )
else:
    st.success(
        "Pelanggan diprediksi tidak berpotensi melakukan churn. "
        "Strategi pemeliharaan hubungan pelanggan tetap dapat dilakukan."
    )

st.divider()

# =========================================================
# 7. KATEGORI RISIKO CHURN
# =========================================================

st.subheader("2. Kategori Risiko Churn")

st.write("""
Kategori risiko digunakan untuk membantu mengelompokkan
pelanggan berdasarkan probabilitas churn yang dihasilkan model.
Batas kategori berikut merupakan batas operasional awal
dan bukan threshold yang telah divalidasi secara empiris.
""")

col1, col2 = st.columns(2)

with col1:
    low_threshold = st.slider(
        "Batas risiko rendah (%)",
        min_value=0,
        max_value=90,
        value=40,
        step=5
    )

with col2:
    high_threshold = st.slider(
        "Batas risiko tinggi (%)",
        min_value=10,
        max_value=100,
        value=70,
        step=5
    )

if low_threshold >= high_threshold:
    st.error(
        "Batas risiko rendah harus lebih kecil daripada "
        "batas risiko tinggi."
    )
    st.stop()

low_limit = low_threshold / 100
high_limit = high_threshold / 100

if churn_probability < low_limit:
    risk_category = "Rendah"
    risk_description = (
        "Probabilitas churn berada pada kategori rendah."
    )

elif churn_probability < high_limit:
    risk_category = "Sedang"
    risk_description = (
        "Pelanggan perlu dipantau untuk mengantisipasi "
        "kemungkinan churn."
    )

else:
    risk_category = "Tinggi"
    risk_description = (
        "Pelanggan perlu mendapatkan perhatian lebih "
        "dalam program retensi."
    )

col1, col2 = st.columns(2)

with col1:
    st.metric(
        "Kategori Risiko",
        risk_category
    )

with col2:
    st.metric(
        "Probabilitas Churn",
        f"{churn_probability * 100:.2f}%"
    )

st.info(risk_description)

# =========================================================
# 8. TRANSFORMASI DATA PELANGGAN
# =========================================================

st.divider()
st.subheader("3. Analisis Faktor Penyebab Prediksi")

st.write("""
Sistem menghitung nilai SHAP untuk pelanggan yang dimasukkan
pada halaman Prediction. Perhitungan menggunakan model final
dan preprocessing yang sama dengan SHAP Global.
""")

if not st.session_state.get("shap_global_done", False):
    st.warning(
        "SHAP Global belum tersedia. Jalankan SHAP Global "
        "terlebih dahulu agar urutan nama fitur konsisten."
    )
    st.stop()

global_features = st.session_state.get(
    "shap_global_features"
)

if global_features is None:
    st.error("Nama fitur SHAP Global tidak ditemukan.")
    st.stop()

# =========================================================
# 9. FUNGSI MENGHITUNG NILAI SHAP
# =========================================================

def calculate_local_shap(
    customer_df,
    preprocessor,
    xgb_model,
    feature_names
):

    # Transformasi pelanggan
    transformed = preprocessor.transform(customer_df)

    if sparse.issparse(transformed):
        transformed = transformed.toarray()

    transformed = np.asarray(
        transformed,
        dtype=float
    )

    # Memastikan jumlah fitur sesuai
    if transformed.shape[1] != len(feature_names):
        raise ValueError(
            "Jumlah fitur hasil preprocessing tidak sama "
            "dengan fitur SHAP Global."
        )

    # Tree Explainer
    explainer = shap.TreeExplainer(xgb_model)

    shap_result = explainer.shap_values(
        transformed,
        check_additivity=False
    )

    # Menangani format SHAP
    if isinstance(shap_result, list):

        if len(shap_result) > 1:
            values = np.asarray(shap_result[1])
        else:
            values = np.asarray(shap_result[0])

    else:
        values = np.asarray(shap_result)

    if values.ndim == 3:

        if values.shape[-1] > 1:
            values = values[:, :, 1]

        elif values.shape[1] > 1:
            values = values[:, 1, :]

        else:
            values = values[:, :, 0]

    if values.ndim != 2:
        raise ValueError(
            "Format output SHAP tidak sesuai."
        )

    if values.shape[1] != len(feature_names):
        raise ValueError(
            "Dimensi nilai SHAP tidak sesuai dengan nama fitur."
        )

    local_values = values[0]

    # Base value kelas positif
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

    return transformed, local_values, base_value


# =========================================================
# 10. MENJALANKAN ANALISIS SHAP RETENTION
# =========================================================

if st.button(
    "🚀 Analisis Faktor dan Rekomendasi Retensi",
    type="primary",
    use_container_width=True
):

    try:

        with st.spinner(
            "Sedang menganalisis faktor churn pelanggan..."
        ):

            transformed, local_values, base_value = (
                calculate_local_shap(
                    customer_df,
                    preprocessor,
                    xgb_model,
                    list(global_features)
                )
            )

            # Data hasil preprocessing
            transformed_values = transformed[0]

            # Tabel kontribusi
            contribution_df = pd.DataFrame({
                "Feature": list(global_features),
                "Feature Value": transformed_values,
                "SHAP Value": local_values
            })

            contribution_df["Absolute SHAP"] = np.abs(
                contribution_df["SHAP Value"]
            )

            contribution_df["Direction"] = np.where(
                contribution_df["SHAP Value"] > 0,
                "Mendorong Churn",
                np.where(
                    contribution_df["SHAP Value"] < 0,
                    "Menjauhi Churn",
                    "Tidak Berpengaruh"
                )
            )

            contribution_df = contribution_df.sort_values(
                by="Absolute SHAP",
                ascending=False
            ).reset_index(drop=True)

            # Menyimpan hasil
            st.session_state["retention_shap_values"] = (
                local_values
            )

            st.session_state["retention_shap_features"] = (
                list(global_features)
            )

            st.session_state["retention_shap_base_value"] = (
                base_value
            )

            st.session_state["retention_contribution"] = (
                contribution_df
            )

            st.session_state["retention_risk_category"] = (
                risk_category
            )

            st.session_state["retention_churn_probability"] = (
                churn_probability
            )

            st.session_state["retention_prediction"] = (
                prediction_label
            )

            st.session_state["retention_done"] = True

        st.success(
            "Analisis faktor churn berhasil dilakukan!"
        )

    except Exception as e:

        st.session_state["retention_done"] = False

        st.error(
            f"Terjadi kesalahan saat analisis SHAP: {e}"
        )

# =========================================================
# 11. MENAMPILKAN HASIL ANALISIS RETENTION
# =========================================================

if st.session_state.get("retention_done", False):

    contribution_df = st.session_state.get(
        "retention_contribution"
    )

    if contribution_df is None:
        st.warning(
            "Hasil analisis retensi tidak ditemukan."
        )
        st.stop()

    st.divider()
    st.subheader("4. Faktor yang Berkontribusi terhadap Churn")

    st.write("""
    Tabel berikut menunjukkan kontribusi masing-masing fitur
    terhadap output model untuk pelanggan yang dianalisis.
    """)
    
    st.dataframe(
        contribution_df.style.format({
            "Feature Value": "{:.4f}",
            "SHAP Value": "{:.6f}",
            "Absolute SHAP": "{:.6f}"
        }),
        use_container_width=True,
        hide_index=True
    )

    # =====================================================
    # 12. VISUALISASI SHAP LOCAL
    # =====================================================

    st.divider()
    st.subheader("5. Visualisasi Kontribusi Fitur")

    positive_df = contribution_df[
        contribution_df["SHAP Value"] > 0
    ].head(10)

    negative_df = contribution_df[
        contribution_df["SHAP Value"] < 0
    ].head(10)

    if len(positive_df) > 0:

        st.markdown("**Fitur yang mendorong output ke arah Churn**")

        fig, ax = plt.subplots(figsize=(9, 5))

        plot_df = positive_df.sort_values(
            "SHAP Value",
            ascending=True
        )

        ax.barh(
            plot_df["Feature"],
            plot_df["SHAP Value"]
        )

        ax.set_xlabel("SHAP Value")
        ax.set_title(
            "Faktor Pendorong Churn",
            fontweight="bold"
        )

        ax.grid(axis="x", alpha=0.3)
        plt.tight_layout()

        st.pyplot(fig)
        plt.close(fig)

    else:
        st.info(
            "Tidak terdapat kontribusi SHAP positif "
            "pada pelanggan yang dianalisis."
        )

    if len(negative_df) > 0:

        st.markdown("**Fitur yang mendorong output menjauhi Churn**")

        fig, ax = plt.subplots(figsize=(9, 5))

        plot_df = negative_df.sort_values(
            "SHAP Value",
            ascending=True
        )

        ax.barh(
            plot_df["Feature"],
            plot_df["SHAP Value"]
        )

        ax.set_xlabel("SHAP Value")
        ax.set_title(
            "Faktor yang Menjauhi Churn",
            fontweight="bold"
        )

        ax.grid(axis="x", alpha=0.3)
        plt.tight_layout()

        st.pyplot(fig)
        plt.close(fig)

    # =====================================================
    # 13. FUNGSI REKOMENDASI RETENSI
    # =====================================================

    def normalize_feature_name(name):

        return (
            str(name)
            .lower()
            .replace(" ", "")
            .replace("_", "")
            .replace("-", "")
            .replace("num__", "")
            .replace("cat__", "")
        )

    def get_retention_recommendation(feature_name):

        name = normalize_feature_name(feature_name)

        recommendations = {

            "satisfaction": (
                "Lakukan evaluasi kepuasan pelanggan melalui "
                "survei atau komunikasi langsung. Identifikasi "
                "aspek layanan yang perlu diperbaiki."
            ),

            "complain": (
                "Tinjau riwayat keluhan pelanggan dan pastikan "
                "setiap keluhan memperoleh tindak lanjut yang jelas."
            ),

            "daysincelastorder": (
                "Lakukan pendekatan kepada pelanggan yang sudah "
                "lama tidak melakukan transaksi. Pertimbangkan "
                "pengingat produk atau penawaran yang relevan."
            ),

            "tenure": (
                "Evaluasi tahap hubungan pelanggan dengan layanan. "
                "Pelanggan baru dapat diberikan pendampingan awal, "
                "sedangkan pelanggan lama dapat dipertahankan "
                "melalui program loyalitas."
            ),

            "warehousetohome": (
                "Evaluasi pengalaman pengiriman, terutama jarak, "
                "waktu pengiriman, dan ketepatan pesanan."
            ),

            "preferredpaymentmode": (
                "Tinjau metode pembayaran yang tersedia dan "
                "pastikan pilihan pembayaran sesuai kebutuhan pelanggan."
            ),

            "preferredlogindevice": (
                "Evaluasi pengalaman penggunaan aplikasi atau "
                "perangkat pelanggan. Pastikan proses akses dan "
                "transaksi berjalan dengan mudah."
            ),

            "ordercount": (
                "Tinjau perubahan frekuensi transaksi pelanggan. "
                "Pertimbangkan program pembelian ulang atau "
                "penawaran produk yang relevan."
            ),

            "couponused": (
                "Evaluasi penggunaan kupon dan efektivitas "
                "promosi. Berikan penawaran yang relevan "
                "dengan pola transaksi pelanggan."
            ),

            "cashbackamount": (
                "Tinjau kesesuaian program cashback dengan "
                "kebutuhan dan pola transaksi pelanggan."
            ),

            "preferedordercat": (
                "Tinjau kategori produk yang diminati pelanggan "
                "dan berikan rekomendasi produk yang relevan."
            ),

            "preferredordercat": (
                "Tinjau kategori produk yang diminati pelanggan "
                "dan berikan rekomendasi produk yang relevan."
            ),

            "hourspendonapp": (
                "Evaluasi pengalaman pelanggan saat menggunakan "
                "aplikasi, termasuk kemudahan navigasi dan proses "
                "pencarian produk."
            ),

            "numberofaddress": (
                "Tinjau kemudahan pengelolaan alamat pengiriman "
                "dan proses checkout pelanggan."
            ),

            "numberofdeviceregistered": (
                "Evaluasi pengalaman penggunaan perangkat yang "
                "terhubung dengan akun pelanggan."
            ),

            "orderamounthikefromlastyear": (
                "Evaluasi perubahan nilai transaksi pelanggan "
                "dan kesesuaian penawaran dengan kebutuhan belanja."
            ),

            "citytier": (
                "Evaluasi kesesuaian layanan dan pengalaman "
                "pengiriman berdasarkan kondisi wilayah pelanggan."
            )
        }

        for key, recommendation in recommendations.items():

            if key in name:
                return recommendation

        return (
            "Lakukan evaluasi lebih lanjut terhadap fitur ini "
            "bersama informasi transaksi dan interaksi pelanggan. "
            "Tentukan tindakan retensi berdasarkan kondisi pelanggan "
            "yang telah diverifikasi."
        )

    # =====================================================
    # 14. MENYUSUN REKOMENDASI BERDASARKAN SHAP
    # =====================================================

    st.divider()
    st.subheader("6. Rekomendasi Strategi Retensi")

    st.write("""
    Rekomendasi berikut disusun dengan memprioritaskan fitur
    yang memiliki kontribusi positif terhadap output Churn.
    Rekomendasi merupakan usulan tindakan yang perlu
    disesuaikan dengan kondisi pelanggan sebenarnya.
    """)

    positive_features = contribution_df[
        contribution_df["SHAP Value"] > 0
    ].copy()

    positive_features = positive_features.sort_values(
        by="SHAP Value",
        ascending=False
    )

    if len(positive_features) > 0:

        top_positive = positive_features.head(5)

        for index, row in top_positive.iterrows():

            with st.expander(
                f"{row['Feature']} | SHAP: {row['SHAP Value']:.6f}",
                expanded=(index == top_positive.index[0])
            ):

                st.markdown(
                    "**Kontribusi terhadap model:** "
                    "Mendorong output prediksi ke arah Churn."
                )

                st.markdown(
                    "**Rekomendasi tindakan:** "
                    + get_retention_recommendation(row["Feature"])
                )

    else:

        st.success(
            "Tidak ditemukan kontribusi SHAP positif pada "
            "pelanggan ini. Pertahankan kualitas layanan dan "
            "pantau perubahan perilaku pelanggan."
        )

    # =====================================================
    # 15. PRIORITAS TINDAKAN RETENSI
    # =====================================================

    st.divider()
    st.subheader("7. Prioritas Tindakan Retensi")

    if risk_category == "Tinggi":

        st.markdown("""
        **Prioritas: Tinggi**

        - Lakukan tindak lanjut kepada pelanggan secara langsung.
        - Evaluasi keluhan dan pengalaman transaksi.
        - Tawarkan solusi yang relevan dengan kebutuhan pelanggan.
        - Pantau respons pelanggan setelah tindakan dilakukan.
        """)

    elif risk_category == "Sedang":

        st.markdown("""
        **Prioritas: Menengah**

        - Pantau perubahan aktivitas transaksi pelanggan.
        - Lakukan komunikasi dan evaluasi kepuasan.
        - Berikan penawaran yang sesuai dengan preferensi pelanggan.
        - Evaluasi kembali kondisi pelanggan secara berkala.
        """)

    else:

        st.markdown("""
        **Prioritas: Pemeliharaan**

        - Pertahankan kualitas pelayanan.
        - Berikan informasi produk atau promosi yang relevan.
        - Jaga hubungan baik dengan pelanggan.
        - Pantau perubahan perilaku transaksi.
        """)

    # =====================================================
    # 16. MENYIMPAN RINGKASAN RETENTION
    # =====================================================

    retention_summary = {
        "prediction": prediction_label,
        "churn_probability": churn_probability,
        "risk_category": risk_category,
        "top_positive_features": (
            positive_features.head(5)["Feature"].tolist()
        ),
        "recommendation_count": min(
            len(positive_features),
            5
        )
    }

    st.session_state["retention_summary"] = (
        retention_summary
    )

    # =====================================================
    # 17. DOWNLOAD HASIL RETENTION
    # =====================================================

    st.divider()
    st.subheader("8. Download Hasil Analisis Retensi")

    retention_export = contribution_df.copy()

    csv = retention_export.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="📥 Download Analisis Retensi (CSV)",
        data=csv,
        file_name="hasil_analisis_retention.csv",
        mime="text/csv",
        use_container_width=True
    )

    # =====================================================
    # 18. RINGKASAN HASIL
    # =====================================================

    st.divider()
    st.subheader("9. Ringkasan Strategi Retensi")

    st.markdown(f"""
    Berdasarkan hasil prediksi, pelanggan dikategorikan
    memiliki risiko churn **{risk_category}** dengan
    probabilitas sebesar **{churn_probability * 100:.2f}%**.

    Analisis SHAP digunakan untuk mengidentifikasi fitur yang
    mendorong output model ke arah churn. Fitur-fitur tersebut
    menjadi dasar dalam menyusun rekomendasi tindakan retensi.

    Rekomendasi yang dihasilkan dapat digunakan sebagai bahan
    pertimbangan dalam menentukan pendekatan retensi pelanggan.
    """)

    st.caption("""
    Catatan metodologi:

    1. Nilai SHAP menunjukkan kontribusi fitur terhadap raw output
       model, bukan probabilitas secara langsung.
    2. Kontribusi SHAP tidak membuktikan hubungan sebab-akibat.
    3. Kategori risiko merupakan pengelompokan operasional
       berdasarkan probabilitas prediksi.
    4. Rekomendasi perlu diverifikasi dengan kondisi pelanggan
       sebelum diterapkan.
    """)

else:

    st.info(
        "Analisis Retention belum tersedia. "
        "Klik tombol 'Analisis Faktor dan Rekomendasi Retensi' "
        "untuk memulai."
    )

# =========================================================
# 19. FOOTER
# =========================================================

st.divider()

st.markdown("""
    <div style="text-align:center; color:gray; padding:10px;">
        Customer Churn Prediction using XGBoost and SHAP
        <br>
        © 2026
    </div>
""", unsafe_allow_html=True)
