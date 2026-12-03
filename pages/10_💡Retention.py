
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# =========================================================
# KONFIGURASI HALAMAN
# =========================================================

st.set_page_config(
    page_title="Retention Strategy",
    page_icon="🎯",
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
            🎯 Customer Retention Strategy
        </h1>
        <p style="color:#EAF2F8; margin:5px 0 0 0;">
            Rekomendasi strategi retensi pelanggan berdasarkan
            prediksi XGBoost dan interpretasi SHAP.
        </p>
    </div>
""", unsafe_allow_html=True)

st.write("""
Halaman ini membantu mengidentifikasi pelanggan yang perlu
mendapatkan perhatian dan menyusun rekomendasi strategi retensi
berdasarkan hasil prediksi churn serta faktor yang memengaruhi
prediksi model.
""")

# =========================================================
# FUNGSI BANTU
# =========================================================

def normalize_name(name):
    """Menormalkan nama fitur untuk pencocokan."""
    return (
        str(name)
        .lower()
        .replace("_", "")
        .replace(" ", "")
        .replace("-", "")
    )


def find_feature(data, candidates):
    """Mencari nama kolom berdasarkan beberapa kemungkinan nama."""
    lookup = {
        normalize_name(col): col
        for col in data.columns
    }

    for candidate in candidates:
        key = normalize_name(candidate)

        if key in lookup:
            return lookup[key]

    return None


def get_shap_retention_recommendation(feature, value, direction):
    """
    Membuat rekomendasi berdasarkan fitur yang memiliki
    kontribusi terhadap prediksi churn.
    """

    feature_name = normalize_name(feature)

    recommendations = {
        "tenure": {
            "positive": (
                "Evaluasi pengalaman pelanggan, berikan program "
                "loyalitas, dan tawarkan insentif untuk meningkatkan "
                "hubungan jangka panjang."
            ),
            "negative": (
                "Pertahankan hubungan baik melalui program loyalitas "
                "dan komunikasi berkala."
            )
        },

        "satisfactionScore": {
            "positive": (
                "Lakukan survei kepuasan, identifikasi keluhan, "
                "dan tingkatkan kualitas pelayanan."
            ),
            "negative": (
                "Pertahankan kualitas layanan dan pengalaman "
                "pelanggan yang sudah berjalan baik."
            )
        },

        "complain": {
            "positive": (
                "Prioritaskan penyelesaian keluhan pelanggan, "
                "berikan tindak lanjut, dan lakukan evaluasi "
                "terhadap penyebab keluhan."
            ),
            "negative": (
                "Pertahankan kualitas layanan dan lakukan "
                "pemantauan kepuasan pelanggan."
            )
        },

        "daysincelastorder": {
            "positive": (
                "Lakukan pendekatan kembali melalui pengingat "
                "pembelian, rekomendasi produk, atau penawaran "
                "khusus yang relevan."
            ),
            "negative": (
                "Pertahankan interaksi dan pengalaman transaksi "
                "yang positif."
            )
        },

        "ordercount": {
            "positive": (
                "Berikan program pembelian berulang, voucher, "
                "atau penghargaan bagi pelanggan aktif."
            ),
            "negative": (
                "Pertahankan pola pembelian melalui program "
                "loyalitas dan penawaran yang relevan."
            )
        },

        "cashbackamount": {
            "positive": (
                "Evaluasi efektivitas cashback dan berikan "
                "penawaran yang sesuai dengan kebutuhan pelanggan."
            ),
            "negative": (
                "Pertahankan promosi yang memberikan nilai "
                "tambah bagi pelanggan."
            )
        },

        "preferredlogindevice": {
            "positive": (
                "Evaluasi kemudahan penggunaan perangkat dan "
                "pastikan pengalaman akses pelanggan berjalan baik."
            ),
            "negative": (
                "Pertahankan kenyamanan akses melalui perangkat "
                "yang biasa digunakan pelanggan."
            )
        },

        "preferredpaymentmode": {
            "positive": (
                "Evaluasi metode pembayaran yang tersedia dan "
                "pastikan proses transaksi mudah serta aman."
            ),
            "negative": (
                "Pertahankan pilihan metode pembayaran yang "
                "sesuai dengan preferensi pelanggan."
            )
        },

        "warehouseToHome": {
            "positive": (
                "Evaluasi waktu pengiriman, jangkauan layanan, "
                "dan pengalaman pelanggan dalam menerima pesanan."
            ),
            "negative": (
                "Pertahankan kualitas dan konsistensi layanan pengiriman."
            )
        },

        "numberofaddress": {
            "positive": (
                "Pastikan pengelolaan alamat pengiriman mudah "
                "digunakan dan tidak membingungkan pelanggan."
            ),
            "negative": (
                "Pertahankan kemudahan pengelolaan alamat pelanggan."
            )
        },

        "hourspendonapp": {
            "positive": (
                "Evaluasi pengalaman pengguna aplikasi dan "
                "relevansi konten maupun produk yang ditampilkan."
            ),
            "negative": (
                "Pertahankan pengalaman aplikasi yang nyaman "
                "dan sesuai kebutuhan pelanggan."
            )
        },

        "numberofdeviceregistered": {
            "positive": (
                "Evaluasi kemudahan akses akun pelanggan dan "
                "pastikan pengalaman penggunaan tetap konsisten."
            ),
            "negative": (
                "Pertahankan kemudahan akses akun pelanggan."
            )
        },

        "couponused": {
            "positive": (
                "Evaluasi efektivitas kupon dan sesuaikan "
                "penawaran dengan preferensi pelanggan."
            ),
            "negative": (
                "Pertahankan promosi yang relevan dengan "
                "kebiasaan pembelian pelanggan."
            )
        },

        "orderamounthikefromlastyear": {
            "positive": (
                "Evaluasi perubahan nilai transaksi dan "
                "pastikan penawaran produk sesuai kemampuan "
                "serta kebutuhan pelanggan."
            ),
            "negative": (
                "Pertahankan penawaran produk yang sesuai "
                "dengan kebutuhan pelanggan."
            )
        },

        "citytier": {
            "positive": (
                "Evaluasi kesesuaian layanan, ketersediaan "
                "produk, dan pengalaman pengiriman berdasarkan "
                "wilayah pelanggan."
            ),
            "negative": (
                "Pertahankan kualitas layanan sesuai karakteristik "
                "wilayah pelanggan."
            )
        },

        "maritalstatus": {
            "positive": (
                "Gunakan informasi ini secara hati-hati dan "
                "tidak menjadikannya dasar perlakuan diskriminatif. "
                "Prioritaskan kebutuhan dan perilaku transaksi aktual."
            ),
            "negative": (
                "Tidak diperlukan tindakan khusus berdasarkan "
                "atribut ini. Fokus pada pengalaman dan kebutuhan pelanggan."
            )
        },

        "gender": {
            "positive": (
                "Jangan menjadikan gender sebagai dasar perlakuan "
                "diskriminatif. Gunakan faktor perilaku transaksi "
                "dan kebutuhan pelanggan untuk menentukan strategi."
            ),
            "negative": (
                "Tidak diperlukan tindakan khusus berdasarkan "
                "atribut ini. Fokus pada kebutuhan pelanggan."
            )
        },

        "preferedordercat": {
            "positive": (
                "Evaluasi kesesuaian kategori produk dengan "
                "preferensi pelanggan dan berikan rekomendasi "
                "produk yang relevan."
            ),
            "negative": (
                "Pertahankan relevansi rekomendasi produk "
                "berdasarkan kategori yang disukai pelanggan."
            )
        }
    }

    for key, value_recommendation in recommendations.items():

        if key in feature_name:

            return value_recommendation[direction]

    return (
        "Lakukan evaluasi lebih lanjut terhadap karakteristik "
        "pelanggan dan sesuaikan pendekatan retensi berdasarkan "
        "kebutuhan serta perilaku transaksinya."
    )


# =========================================================
# SUMBER DATA PREDIKSI
# =========================================================

prediction_result = st.session_state.get(
    "latest_prediction"
)

shap_values = st.session_state.get(
    "shap_global_values"
)

shap_local_values = st.session_state.get(
    "shap_local_values"
)

shap_local_data = st.session_state.get(
    "shap_local_data"
)

# =========================================================
# PILIH SUMBER DATA
# =========================================================

st.subheader("1. Pilih Sumber Data Pelanggan")

source_options = [
    "Data Testing",
    "Prediksi Pelanggan Baru"
]

selected_source = st.radio(
    "Sumber data analisis",
    source_options,
    horizontal=True
)

# =========================================================
# DATA PELANGGAN BARU
# =========================================================

if selected_source == "Prediksi Pelanggan Baru":

    if prediction_result is None:

        st.warning(
            "Belum ada hasil prediksi pelanggan baru. "
            "Silakan lakukan prediksi pada halaman Prediction."
        )

        st.stop()

    customer_data = prediction_result["customer_data"].copy()

    customer_prediction = int(
        prediction_result["prediction"]
    )

    customer_probability = float(
        prediction_result["churn_probability"]
    )

    # Mengambil SHAP Local jika tersedia
    local_contribution = None

    if shap_local_values is not None:

        local_contribution = shap_local_values

    else:

        st.info(
            "SHAP Local untuk pelanggan baru belum dihitung. "
            "Rekomendasi akan menggunakan aturan berdasarkan "
            "hasil prediksi dan probabilitas churn."
        )

# =========================================================
# DATA TESTING
# =========================================================

else:

    X_test = st.session_state.get("X_test")
    final_model = st.session_state.get("final_model")

    if X_test is None or final_model is None:

        st.warning(
            "Data testing atau model belum tersedia."
        )

        st.stop()

    selected_index = st.selectbox(
        "Pilih pelanggan dari data testing",
        options=list(range(len(X_test))),
        format_func=lambda x: f"Pelanggan ke-{x + 1}"
    )

    customer_data = X_test.iloc[[selected_index]].copy()

    customer_prediction = int(
        final_model.predict(customer_data)[0]
    )

    customer_probability = float(
        final_model.predict_proba(customer_data)[0, 1]
    )

    local_contribution = None

# =========================================================
# TAMPILKAN INFORMASI PELANGGAN
# =========================================================

st.divider()

st.subheader("2. Hasil Identifikasi Pelanggan")

col1, col2, col3 = st.columns(3)

with col1:

    st.metric(
        "Prediksi Pelanggan",
        "Churn" if customer_prediction == 1 else "Not Churn"
    )

with col2:

    st.metric(
        "Probabilitas Churn",
        f"{customer_probability * 100:.2f}%"
    )

with col3:

    if customer_probability >= 0.70:
        risk_label = "Tinggi"

    elif customer_probability >= 0.40:
        risk_label = "Sedang"

    else:
        risk_label = "Rendah"

    st.metric(
        "Kategori Risiko",
        risk_label
    )

if customer_prediction == 1:

    st.warning(
        "Pelanggan diprediksi berpotensi melakukan churn."
    )

else:

    st.success(
        "Pelanggan diprediksi tidak berpotensi melakukan churn."
    )

st.divider()

# =========================================================
# STRATEGI BERDASARKAN PROBABILITAS
# =========================================================

st.subheader("3. Strategi Berdasarkan Tingkat Risiko")

if customer_probability >= 0.70:

    strategy_priority = "Prioritas Tinggi"

    general_recommendations = [
        "Hubungi pelanggan untuk memahami kendala atau kebutuhan yang belum terpenuhi.",
        "Lakukan tindak lanjut terhadap keluhan pelanggan jika ada.",
        "Berikan penawaran retensi yang relevan dan terukur.",
        "Pantau perubahan aktivitas transaksi pelanggan."
    ]

elif customer_probability >= 0.40:

    strategy_priority = "Prioritas Menengah"

    general_recommendations = [
        "Lakukan komunikasi berkala dengan pelanggan.",
        "Berikan rekomendasi produk sesuai preferensi.",
        "Tawarkan program loyalitas atau promosi yang relevan.",
        "Pantau aktivitas pembelian pelanggan."
    ]

else:

    strategy_priority = "Pemeliharaan Pelanggan"

    general_recommendations = [
        "Pertahankan kualitas layanan dan pengalaman pelanggan.",
        "Berikan program loyalitas untuk mempertahankan hubungan.",
        "Lakukan pemantauan perilaku transaksi secara berkala."
    ]

st.markdown(f"**Prioritas Penanganan: {strategy_priority}**")

for recommendation in general_recommendations:

    st.markdown(f"- {recommendation}")

st.divider()

# =========================================================
# ANALISIS SHAP LOCAL
# =========================================================

st.subheader("4. Faktor yang Mempengaruhi Prediksi")

# Untuk data testing, hitung SHAP Local jika belum tersedia.
if selected_source == "Data Testing":

    try:

        final_model = st.session_state["final_model"]

        pipeline_steps = final_model.named_steps

        xgb_model = None
        preprocessor = None

        from xgboost import XGBClassifier
        from scipy import sparse

        for step_name, step_model in pipeline_steps.items():

            if isinstance(step_model, XGBClassifier):
                xgb_model = step_model
                break

            if hasattr(step_model, "transform"):
                preprocessor = step_model

        if xgb_model is None or preprocessor is None:

            raise ValueError(
                "Komponen XGBoost atau preprocessor tidak ditemukan."
            )

        X_transformed = preprocessor.transform(customer_data)

        if sparse.issparse(X_transformed):
            X_transformed = X_transformed.toarray()

        try:

            feature_names = preprocessor.get_feature_names_out()

            feature_names = [
                str(name).split("__", 1)[-1]
                for name in feature_names
            ]

        except Exception:

            feature_names = [
                f"Feature_{i+1}"
                for i in range(X_transformed.shape[1])
            ]

        X_local = pd.DataFrame(
            X_transformed,
            columns=feature_names
        )

        explainer = shap.TreeExplainer(xgb_model)

        values = explainer.shap_values(X_local)

        if isinstance(values, list):
            values = values[1]

        values = np.asarray(values)

        if values.ndim == 3:

            if values.shape[-1] == 2:
                values = values[:, :, 1]

            elif values.shape[1] == 2:
                values = values[:, 1, :]

        local_contribution = values[0]

        shap_df = pd.DataFrame({
            "Feature": feature_names,
            "SHAP Value": local_contribution
        })

        shap_df["Absolute SHAP"] = np.abs(
            shap_df["SHAP Value"]
        )

        shap_df = shap_df.sort_values(
            "Absolute SHAP",
            ascending=False
        ).reset_index(drop=True)

    except Exception as e:

        st.error(
            f"Tidak dapat menghitung SHAP Local: {e}"
        )

        shap_df = pd.DataFrame()

# Untuk prediksi pelanggan baru, gunakan SHAP Local
# yang disimpan dari halaman Prediction jika tersedia.
elif local_contribution is not None:

    shap_df = pd.DataFrame({
        "Feature": [
            f"Feature_{i+1}"
            for i in range(len(local_contribution))
        ],
        "SHAP Value": local_contribution
    })

    shap_df["Absolute SHAP"] = np.abs(
        shap_df["SHAP Value"]
    )

    shap_df = shap_df.sort_values(
        "Absolute SHAP",
        ascending=False
    ).reset_index(drop=True)

else:

    shap_df = pd.DataFrame()

# =========================================================
# REKOMENDASI BERDASARKAN SHAP
# =========================================================

if not shap_df.empty:

    st.write("""
    Berikut fitur yang memiliki kontribusi terbesar terhadap
    prediksi model untuk pelanggan yang dipilih.
    """)

    top_features = shap_df.head(5)

    for _, row in top_features.iterrows():

        direction = (
            "positive"
            if row["SHAP Value"] > 0
            else "negative"
        )

        recommendation = get_shap_retention_recommendation(
            row["Feature"],
            None,
            direction
        )

        st.markdown(f"""
        **{row['Feature']}**

        - Nilai SHAP: `{row['SHAP Value']:.6f}`
        - Arah kontribusi: {
            "Mendorong Churn"
            if row["SHAP Value"] > 0
            else "Menjauhi Churn"
        }
        - Rekomendasi: {recommendation}
        """)

    # Grafik kontribusi SHAP
    st.markdown("#### Visualisasi Faktor Utama")

    top_plot = shap_df.head(10).sort_values(
        "SHAP Value"
    )

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.barh(
        top_plot["Feature"],
        top_plot["SHAP Value"]
    )

    ax.axvline(
        0,
        linestyle="--",
        linewidth=1
    )

    ax.set_title(
        "SHAP Local - Faktor yang Memengaruhi Prediksi"
    )

    ax.set_xlabel("SHAP Value")
    ax.set_ylabel("Fitur")

    ax.grid(
        axis="x",
        alpha=0.3
    )

    plt.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

else:

    st.info(
        "Analisis SHAP Local belum tersedia untuk pelanggan ini."
    )

# =========================================================
# RENCANA AKSI RETENSI
# =========================================================

st.divider()

st.subheader("5. Rencana Aksi Retensi")

action_df = pd.DataFrame({
    "Tahapan": [
        "Identifikasi",
        "Pendekatan",
        "Tindakan",
        "Monitoring"
    ],
    "Aktivitas": [
        "Mengidentifikasi pelanggan berdasarkan hasil prediksi churn.",
        "Menghubungi pelanggan untuk mengetahui kebutuhan dan kendala.",
        "Memberikan solusi atau penawaran yang sesuai.",
        "Memantau perubahan aktivitas dan transaksi pelanggan."
    ],
    "Tujuan": [
        "Menentukan pelanggan yang membutuhkan perhatian.",
        "Memahami faktor yang berpotensi menyebabkan churn.",
        "Mempertahankan hubungan dengan pelanggan.",
        "Mengevaluasi hasil tindakan retensi."
    ]
})

st.dataframe(
    action_df,
    use_container_width=True,
    hide_index=True
)

# =========================================================
# DOWNLOAD REKOMENDASI
# =========================================================

st.divider()

st.subheader("6. Download Rekomendasi Retensi")

download_df = customer_data.copy()

download_df["Prediksi"] = (
    "Churn" if customer_prediction == 1 else "Not Churn"
)

download_df["Probabilitas Churn"] = customer_probability

download_df["Kategori Risiko"] = risk_label

csv = download_df.to_csv(
    index=False
).encode("utf-8")

st.download_button(
    label="📥 Download Data dan Hasil Retensi",
    data=csv,
    file_name="customer_retention_strategy.csv",
    mime="text/csv",
    use_container_width=True
)

# =========================================================
# KESIMPULAN
# =========================================================

st.divider()

st.subheader("7. Kesimpulan")

st.markdown(f"""
Berdasarkan hasil prediksi model XGBoost, pelanggan yang dianalisis
memiliki status **{"Churn" if customer_prediction == 1 else "Not Churn"}**
dengan probabilitas churn sebesar
**{customer_probability * 100:.2f}%**.

Kategori risiko pelanggan adalah **{risk_label}** dengan
prioritas penanganan **{strategy_priority}**.

Hasil interpretasi SHAP dapat digunakan untuk membantu
memahami faktor yang berkontribusi terhadap prediksi model.
Rekomendasi retensi selanjutnya perlu disesuaikan dengan
kebutuhan, karakteristik, dan kondisi pelanggan.
""")

st.caption("""
Catatan: Kategori risiko merupakan pengelompokan operasional
berdasarkan ambang probabilitas yang ditetapkan pada aplikasi,
bukan kategori risiko yang telah divalidasi secara empiris.
Rekomendasi merupakan usulan tindakan, bukan jaminan
bahwa pelanggan tidak akan melakukan churn.
""")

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
