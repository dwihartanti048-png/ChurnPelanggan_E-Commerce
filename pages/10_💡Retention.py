
import streamlit as st
import pandas as pd
import numpy as np

from pathlib import Path


# =========================================================
# KONFIGURASI HALAMAN
# =========================================================
st.set_page_config(
    page_title="Customer Retention",
    page_icon="💡",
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
        <h1>💡 Customer Retention Strategy</h1>
        <p>
            Menentukan prioritas pelanggan dan menyusun rekomendasi
            retensi berdasarkan hasil prediksi customer churn.
        </p>
    </div>
    """,
    unsafe_allow_html=True
)

st.write("")


# =========================================================
# DAFTAR FITUR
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
# FUNGSI REKOMENDASI RETENSI
# =========================================================
def retention_recommendation(row):
    """
    Aturan rekomendasi berbasis karakteristik pelanggan.
    Aturan ini merupakan panduan awal, bukan hasil uji efektivitas.
    """

    recommendations = []

    complain = pd.to_numeric(
        pd.Series([row.get("Complain", np.nan)]),
        errors="coerce"
    ).iloc[0]

    satisfaction = pd.to_numeric(
        pd.Series([row.get("SatisfactionScore", np.nan)]),
        errors="coerce"
    ).iloc[0]

    tenure = pd.to_numeric(
        pd.Series([row.get("Tenure", np.nan)]),
        errors="coerce"
    ).iloc[0]

    last_order = pd.to_numeric(
        pd.Series([row.get("DaySinceLastOrder", np.nan)]),
        errors="coerce"
    ).iloc[0]

    order_count = pd.to_numeric(
        pd.Series([row.get("OrderCount", np.nan)]),
        errors="coerce"
    ).iloc[0]

    if pd.notna(complain) and complain == 1:
        recommendations.append(
            "Tindak lanjuti keluhan pelanggan dan pastikan masalahnya ditangani."
        )

    if pd.notna(satisfaction) and satisfaction <= 2:
        recommendations.append(
            "Lakukan evaluasi pengalaman pelanggan dan minta umpan balik."
        )

    if pd.notna(last_order) and last_order >= 30:
        recommendations.append(
            "Pertimbangkan kampanye pengaktifan kembali pelanggan yang lama tidak bertransaksi."
        )

    if pd.notna(tenure) and tenure <= 6:
        recommendations.append(
            "Berikan edukasi penggunaan layanan dan program onboarding pelanggan."
        )

    if pd.notna(order_count) and order_count <= 1:
        recommendations.append(
            "Pertimbangkan penawaran yang relevan untuk mendorong transaksi berikutnya."
        )

    if not recommendations:
        recommendations.append(
            "Tinjau riwayat interaksi dan transaksi untuk menentukan pendekatan retensi yang sesuai."
        )

    return " ".join(recommendations)


def risk_category(probability, medium_threshold, high_threshold):
    if probability >= high_threshold:
        return "Tinggi"
    elif probability >= medium_threshold:
        return "Menengah"
    return "Rendah"


# =========================================================
# VALIDASI MODEL
# =========================================================
if "final_model" not in st.session_state:
    st.warning(
        "Model belum tersedia. Silakan lakukan proses Training terlebih dahulu."
    )
    st.stop()

model = st.session_state["final_model"]

if not hasattr(model, "predict_proba"):
    st.error(
        "Model tidak menyediakan predict_proba sehingga "
        "prioritas berdasarkan probabilitas tidak dapat dihitung."
    )
    st.stop()

model_classes = list(model.classes_)

if 1 not in model_classes:
    st.error(
        "Kelas target 1 tidak ditemukan. Pastikan Churn = 1 "
        "menandakan pelanggan churn."
    )
    st.stop()

churn_index = model_classes.index(1)


# =========================================================
# AMBANG RISIKO
# =========================================================
st.subheader("1. Pengaturan Prioritas Retensi")

col1, col2 = st.columns(2)

with col1:
    medium_threshold = st.slider(
        "Ambang risiko menengah",
        min_value=0.10,
        max_value=0.80,
        value=0.40,
        step=0.05
    )

with col2:
    high_threshold = st.slider(
        "Ambang risiko tinggi",
        min_value=0.20,
        max_value=0.95,
        value=0.70,
        step=0.05
    )

if medium_threshold >= high_threshold:
    st.error(
        "Ambang risiko menengah harus lebih rendah daripada ambang tinggi."
    )
    st.stop()

st.caption(
    "Ambang ini dapat diubah. Nilai awal 40% dan 70% hanya untuk demonstrasi "
    "dan belum tentu optimal untuk penerapan bisnis."
)


# =========================================================
# SUMBER DATA
# =========================================================
st.divider()
st.subheader("2. Sumber Data Pelanggan")

dataset = st.session_state.get("dataset")

if dataset is not None:
    missing_features = [
        col for col in FEATURES
        if col not in dataset.columns
    ]

    if missing_features:
        st.error(
            "Dataset tidak memiliki seluruh fitur yang diperlukan model: "
            + ", ".join(missing_features)
        )
        st.stop()

    # Salin data fitur saja. CustomerID dan Churn tidak menjadi input model.
    X_customers = dataset[FEATURES].copy()

    if "CustomerID" in dataset.columns:
        customer_ids = dataset["CustomerID"].copy()
    else:
        customer_ids = pd.Series(
            [f"Pelanggan-{i + 1}" for i in range(len(dataset))],
            index=dataset.index
        )

    st.write(
        f"Dataset tersedia dengan **{len(X_customers):,} pelanggan**."
    )

    source_choice = st.radio(
        "Pilih data yang akan dianalisis",
        options=[
            "Seluruh pelanggan dalam dataset",
            "Pelanggan yang diprediksi churn saja"
        ],
        horizontal=True
    )

    run_analysis = st.button(
        "🔍 Analisis Prioritas Retensi",
        type="primary"
    )

    if run_analysis:
        try:
            with st.spinner("Menganalisis risiko pelanggan..."):
                predictions = model.predict(X_customers)
                probabilities = model.predict_proba(X_customers)[
                    :, churn_index
                ]

                results_df = X_customers.copy()
                results_df.insert(
                    0,
                    "CustomerID",
                    customer_ids.to_numpy()
                )

                results_df["Prediksi_Churn"] = predictions.astype(int)
                results_df["Probabilitas_Churn"] = probabilities

                results_df["Prioritas_Retensi"] = results_df[
                    "Probabilitas_Churn"
                ].apply(
                    lambda p: risk_category(
                        p, medium_threshold, high_threshold
                    )
                )

                results_df["Rekomendasi_Retensi"] = results_df.apply(
                    retention_recommendation,
                    axis=1
                )

                if source_choice == "Pelanggan yang diprediksi churn saja":
                    results_df = results_df[
                        results_df["Prediksi_Churn"] == 1
                    ].copy()

                results_df = results_df.sort_values(
                    "Probabilitas_Churn",
                    ascending=False
                ).reset_index(drop=True)

                st.session_state["retention_results"] = results_df
                st.session_state["retention_thresholds"] = {
                    "medium": medium_threshold,
                    "high": high_threshold
                }

        except Exception as e:
            st.error(f"Analisis retensi gagal dijalankan: {e}")
            st.stop()

else:
    st.info(
        "Dataset belum tersedia. Sistem akan mencoba menggunakan "
        "hasil prediksi individual dari menu Prediction."
    )

    prediction_result = st.session_state.get("prediction_results")

    if prediction_result is not None:
        input_df = prediction_result["input_data"].copy()
        prediction = prediction_result["prediction"]
        probability = prediction_result["churn_probability"]

        if probability is not None:
            priority = risk_category(
                probability,
                medium_threshold,
                high_threshold
            )

            st.metric("Probabilitas Churn", f"{probability:.2%}")
            st.write(f"**Prediksi:** {'Churn' if prediction == 1 else 'Tidak Churn'}")
            st.write(f"**Prioritas berdasarkan probabilitas:** {priority}")

            st.markdown("### Rekomendasi Retensi")

            if prediction == 1:
                st.write(retention_recommendation(input_df.iloc[0]))
            else:
                st.write(
                    "Pertahankan kualitas layanan dan pantau perubahan "
                    "perilaku pelanggan secara berkala."
                )

            st.markdown("### Data Pelanggan")
            st.dataframe(input_df, use_container_width=True)
        else:
            st.warning("Probabilitas churn tidak tersedia.")
    else:
        st.warning(
            "Belum ada dataset atau hasil prediksi. "
            "Unggah dataset dan jalankan prediksi terlebih dahulu."
        )

    st.stop()


# =========================================================
# HASIL RETENSI
# =========================================================
if "retention_results" not in st.session_state:
    st.info(
        "Klik tombol Analisis Prioritas Retensi untuk menampilkan hasil."
    )
    st.stop()

results_df = st.session_state["retention_results"]

if results_df.empty:
    st.warning(
        "Tidak ada pelanggan yang memenuhi pilihan analisis."
    )
    st.stop()


# =========================================================
# RINGKASAN
# =========================================================
st.divider()
st.subheader("3. Ringkasan Prioritas Retensi")

total_customers = len(results_df)

high_count = (
    results_df["Prioritas_Retensi"] == "Tinggi"
).sum()

medium_count = (
    results_df["Prioritas_Retensi"] == "Menengah"
).sum()

low_count = (
    results_df["Prioritas_Retensi"] == "Rendah"
).sum()

c1, c2, c3, c4 = st.columns(4)

with c1:
    st.metric("Pelanggan Dianalisis", f"{total_customers:,}")

with c2:
    st.metric("Prioritas Tinggi", f"{high_count:,}")

with c3:
    st.metric("Prioritas Menengah", f"{medium_count:,}")

with c4:
    st.metric("Prioritas Rendah", f"{low_count:,}")


# =========================================================
# DISTRIBUSI PRIORITAS
# =========================================================
st.subheader("4. Distribusi Prioritas")

priority_df = pd.DataFrame({
    "Prioritas": ["Tinggi", "Menengah", "Rendah"],
    "Jumlah Pelanggan": [high_count, medium_count, low_count]
})

st.bar_chart(
    priority_df.set_index("Prioritas"),
    y="Jumlah Pelanggan"
)


# =========================================================
# FILTER HASIL
# =========================================================
st.divider()
st.subheader("5. Daftar Pelanggan dan Rekomendasi")

selected_priority = st.multiselect(
    "Filter berdasarkan prioritas",
    options=["Tinggi", "Menengah", "Rendah"],
    default=["Tinggi", "Menengah", "Rendah"]
)

filtered_df = results_df[
    results_df["Prioritas_Retensi"].isin(selected_priority)
].copy()

display_columns = [
    "CustomerID",
    "Prediksi_Churn",
    "Probabilitas_Churn",
    "Prioritas_Retensi",
    "Complain",
    "SatisfactionScore",
    "Tenure",
    "DaySinceLastOrder",
    "Rekomendasi_Retensi"
]

display_columns = [
    col for col in display_columns
    if col in filtered_df.columns
]

display_df = filtered_df[display_columns].copy()

if "Probabilitas_Churn" in display_df.columns:
    display_df["Probabilitas_Churn"] = (
        display_df["Probabilitas_Churn"].map(
            lambda x: f"{x:.2%}"
        )
    )

st.dataframe(
    display_df,
    use_container_width=True,
    hide_index=True
)


# =========================================================
# DETAIL PELANGGAN
# =========================================================
st.divider()
st.subheader("6. Detail Rekomendasi Pelanggan")

if not filtered_df.empty:
    selected_customer = st.selectbox(
        "Pilih pelanggan untuk melihat rekomendasi",
        options=filtered_df.index.tolist(),
        format_func=lambda i: str(
            filtered_df.loc[i, "CustomerID"]
        )
    )

    customer = filtered_df.loc[selected_customer]

    st.markdown(
        f"**ID Pelanggan:** {customer['CustomerID']}"
    )

    st.markdown(
        f"**Probabilitas churn:** "
        f"{customer['Probabilitas_Churn']:.2%}"
    )

    st.markdown(
        f"**Prioritas:** {customer['Prioritas_Retensi']}"
    )

    st.markdown("**Rekomendasi tindakan:**")
    st.write(customer["Rekomendasi_Retensi"])

    with st.expander("Lihat seluruh data pelanggan"):
        st.dataframe(
            customer.drop(
                labels=[
                    "Rekomendasi_Retensi",
                    "Prioritas_Retensi"
                ],
                errors="ignore"
            ).to_frame("Nilai"),
            use_container_width=True
        )
else:
    st.info("Tidak ada pelanggan untuk prioritas yang dipilih.")


# =========================================================
# UNDUH HASIL
# =========================================================
st.divider()
st.subheader("7. Ekspor Hasil Retensi")

csv_data = results_df.to_csv(index=False).encode("utf-8")

st.download_button(
    label="⬇️ Unduh Daftar Prioritas Retensi (CSV)",
    data=csv_data,
    file_name="customer_retention_recommendations.csv",
    mime="text/csv"
)

st.caption(
    "Rekomendasi dibuat menggunakan aturan sederhana berdasarkan fitur "
    "pelanggan. Efektivitas strategi perlu dievaluasi menggunakan data "
    "tindak lanjut atau eksperimen bisnis."
)
