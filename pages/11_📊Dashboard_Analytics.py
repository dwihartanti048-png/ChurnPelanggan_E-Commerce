
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# =========================================================
# KONFIGURASI HALAMAN
# =========================================================

st.set_page_config(
    page_title="Dashboard Analytics",
    page_icon="📈",
    layout="wide"
)

# =========================================================
# HEADER
# =========================================================

st.markdown("""
    <div style="
        background: linear-gradient(90deg, #123B68, #2874A6);
        padding: 24px;
        border-radius: 12px;
        margin-bottom: 20px;
    ">
        <h1 style="color:white; margin:0;">
            📈 Customer Churn Analytics Dashboard
        </h1>
        <p style="color:#EAF2F8; margin:5px 0 0 0;">
            Dashboard analisis prediksi churn pelanggan
            menggunakan XGBoost dan Explainable AI (SHAP).
        </p>
    </div>
""", unsafe_allow_html=True)

st.write("""
Dashboard ini menyajikan ringkasan dataset, hasil evaluasi
model, faktor yang memengaruhi prediksi churn, serta hasil
prediksi pelanggan untuk mendukung strategi retensi.
""")

# =========================================================
# MENGAMBIL DATA DARI SESSION STATE
# =========================================================

dataset = st.session_state.get(
    "dataset_clean",
    st.session_state.get("dataset")
)

X_train = st.session_state.get("X_train")
X_test = st.session_state.get("X_test")
y_train = st.session_state.get("y_train")
y_test = st.session_state.get("y_test")

final_model = st.session_state.get("final_model")

evaluation_results = st.session_state.get(
    "evaluation_results"
)

shap_importance = st.session_state.get(
    "shap_global_values"
)

shap_features = st.session_state.get(
    "shap_global_features"
)

latest_prediction = st.session_state.get(
    "latest_prediction"
)

# =========================================================
# FUNGSI BANTU
# =========================================================

def get_target_column(data):
    """Mencari kolom target Churn."""

    if data is None:
        return None

    for col in data.columns:

        if str(col).strip().lower() == "churn":
            return col

    return None


def format_number(value):
    """Format angka dengan pemisah ribuan."""

    return f"{value:,.0f}"


def percentage(value):
    """Format angka menjadi persentase."""

    return f"{value * 100:.2f}%"


# =========================================================
# SIDEBAR FILTER
# =========================================================

st.sidebar.title("⚙️ Dashboard Settings")

st.sidebar.write(
    "Pengaturan tampilan dashboard."
)

show_dataset = st.sidebar.checkbox(
    "Tampilkan Informasi Dataset",
    value=True
)

show_evaluation = st.sidebar.checkbox(
    "Tampilkan Evaluasi Model",
    value=True
)

show_shap = st.sidebar.checkbox(
    "Tampilkan SHAP Global",
    value=True
)

show_prediction = st.sidebar.checkbox(
    "Tampilkan Prediksi Terbaru",
    value=True
)

show_retention = st.sidebar.checkbox(
    "Tampilkan Retention Summary",
    value=True
)

st.sidebar.divider()

st.sidebar.caption(
    "Customer Churn Prediction using XGBoost and SHAP"
)

# =========================================================
# 1. RINGKASAN DATASET
# =========================================================

st.subheader("1. Overview Dataset")

if dataset is not None:

    target_col = get_target_column(dataset)

    total_data = len(dataset)

    if target_col is not None:

        target_values = (
            dataset[target_col]
            .astype(str)
            .str.strip()
            .str.lower()
        )

        churn_count = target_values.isin(
            ["1", "yes", "true", "churn"]
        ).sum()

        not_churn_count = total_data - churn_count

    else:

        churn_count = 0
        not_churn_count = 0

    total_features = (
        X_train.shape[1]
        if X_train is not None
        else (
            X_test.shape[1]
            if X_test is not None
            else 0
        )
    )

    missing_values = int(
        dataset.isnull().sum().sum()
    )

    duplicate_values = int(
        dataset.duplicated().sum()
    )

    col1, col2, col3, col4, col5 = st.columns(5)

    with col1:
        st.metric(
            "Total Pelanggan",
            format_number(total_data)
        )

    with col2:
        st.metric(
            "Total Fitur",
            format_number(total_features)
        )

    with col3:
        st.metric(
            "Pelanggan Churn",
            format_number(churn_count)
        )

    with col4:
        st.metric(
            "Missing Values",
            format_number(missing_values)
        )

    with col5:
        st.metric(
            "Data Duplikat",
            format_number(duplicate_values)
        )

    # Distribusi target
    if target_col is not None:

        st.markdown("#### Distribusi Churn Pelanggan")

        col1, col2 = st.columns(2)

        with col1:

            distribution_df = pd.DataFrame({
                "Kategori": ["Not Churn", "Churn"],
                "Jumlah": [
                    not_churn_count,
                    churn_count
                ]
            })

            fig, ax = plt.subplots(figsize=(7, 5))

            ax.bar(
                distribution_df["Kategori"],
                distribution_df["Jumlah"]
            )

            ax.set_title("Distribusi Pelanggan")
            ax.set_ylabel("Jumlah Pelanggan")

            ax.grid(
                axis="y",
                alpha=0.3
            )

            for i, value in enumerate(
                distribution_df["Jumlah"]
            ):

                ax.text(
                    i,
                    value,
                    f"{value:,}",
                    ha="center",
                    va="bottom"
                )

            plt.tight_layout()

            st.pyplot(fig)
            plt.close(fig)

        with col2:

            fig, ax = plt.subplots(figsize=(7, 5))

            ax.pie(
                distribution_df["Jumlah"],
                labels=distribution_df["Kategori"],
                autopct="%1.1f%%",
                startangle=90
            )

            ax.set_title(
                "Persentase Churn Pelanggan"
            )

            ax.axis("equal")

            st.pyplot(fig)
            plt.close(fig)

    else:

        st.info(
            "Kolom Churn tidak ditemukan pada dataset."
        )

else:

    st.warning(
        "Dataset belum tersedia. Silakan unggah dataset terlebih dahulu."
    )

# =========================================================
# 2. EVALUATION MODEL
# =========================================================

if show_evaluation:

    st.divider()

    st.subheader("2. Model Performance")

    if evaluation_results is not None:

        accuracy = evaluation_results["accuracy"]
        precision = evaluation_results["precision"]
        recall = evaluation_results["recall"]
        f1 = evaluation_results["f1"]
        roc_auc = evaluation_results["roc_auc"]

        col1, col2, col3, col4, col5 = st.columns(5)

        with col1:
            st.metric(
                "Accuracy",
                percentage(accuracy)
            )

        with col2:
            st.metric(
                "Precision",
                percentage(precision)
            )

        with col3:
            st.metric(
                "Recall",
                percentage(recall)
            )

        with col4:
            st.metric(
                "F1-Score",
                percentage(f1)
            )

        with col5:
            st.metric(
                "ROC-AUC",
                f"{roc_auc:.4f}"
                if pd.notna(roc_auc)
                else "N/A"
            )

        # Confusion Matrix
        st.markdown("#### Confusion Matrix")

        cm = evaluation_results["confusion_matrix"]

        fig, ax = plt.subplots(figsize=(6, 5))

        im = ax.imshow(
            cm,
            interpolation="nearest",
            cmap="Blues"
        )

        ax.set_title("Confusion Matrix - XGBoost")

        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("Actual Label")

        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])

        ax.set_xticklabels(["Not Churn", "Churn"])
        ax.set_yticklabels(["Not Churn", "Churn"])

        for i in range(2):

            for j in range(2):

                ax.text(
                    j,
                    i,
                    str(cm[i, j]),
                    ha="center",
                    va="center",
                    fontsize=13,
                    fontweight="bold",
                    color="black"
                )

        plt.colorbar(im, ax=ax)

        plt.tight_layout()

        st.pyplot(fig)
        plt.close(fig)

    else:

        st.info(
            "Hasil evaluasi belum tersedia. "
            "Silakan jalankan Evaluation terlebih dahulu."
        )

# =========================================================
# 3. SHAP GLOBAL
# =========================================================

if show_shap:

    st.divider()

    st.subheader("3. Global Feature Importance (SHAP)")

    if (
        shap_importance is not None
        and shap_features is not None
    ):

        shap_values_array = np.asarray(shap_importance)

        if shap_values_array.ndim == 2:

            mean_abs_shap = np.abs(
                shap_values_array
            ).mean(axis=0)

            shap_df = pd.DataFrame({
                "Feature": shap_features,
                "Mean Absolute SHAP": mean_abs_shap
            })

            shap_df = shap_df.sort_values(
                by="Mean Absolute SHAP",
                ascending=False
            ).reset_index(drop=True)

            top_n = min(10, len(shap_df))

            top_features = shap_df.head(
                top_n
            ).sort_values(
                "Mean Absolute SHAP",
                ascending=True
            )

            fig, ax = plt.subplots(figsize=(9, 6))

            ax.barh(
                top_features["Feature"],
                top_features["Mean Absolute SHAP"]
            )

            ax.set_title(
                "Top 10 SHAP Feature Importance"
            )

            ax.set_xlabel(
                "Mean Absolute SHAP Value"
            )

            ax.set_ylabel("Feature")

            ax.grid(
                axis="x",
                alpha=0.3
            )

            plt.tight_layout()

            st.pyplot(fig)
            plt.close(fig)

            st.markdown("#### Tabel Feature Importance")

            shap_df.index = np.arange(1, len(shap_df) + 1)

            st.dataframe(
                shap_df.style.format({
                    "Mean Absolute SHAP": "{:.6f}"
                }),
                use_container_width=True
            )

        else:

            st.warning(
                "Format SHAP Global belum sesuai untuk ditampilkan."
            )

    else:

        st.info(
            "Hasil SHAP Global belum tersedia. "
            "Silakan jalankan analisis SHAP Global terlebih dahulu."
        )

# =========================================================
# 4. HASIL PREDIKSI TERBARU
# =========================================================

if show_prediction:

    st.divider()

    st.subheader("4. Latest Customer Prediction")

    if latest_prediction is not None:

        prediction_label = latest_prediction[
            "prediction_label"
        ]

        churn_probability = latest_prediction[
            "churn_probability"
        ]

        not_churn_probability = latest_prediction[
            "not_churn_probability"
        ]

        col1, col2, col3 = st.columns(3)

        with col1:

            st.metric(
                "Prediction Result",
                prediction_label
            )

        with col2:

            st.metric(
                "Churn Probability",
                percentage(churn_probability)
            )

        with col3:

            st.metric(
                "Not Churn Probability",
                percentage(not_churn_probability)
            )

        # Grafik probabilitas
        probability_df = pd.DataFrame({
            "Kategori": ["Not Churn", "Churn"],
            "Probability": [
                not_churn_probability * 100,
                churn_probability * 100
            ]
        })

        fig, ax = plt.subplots(figsize=(8, 4))

        bars = ax.bar(
            probability_df["Kategori"],
            probability_df["Probability"]
        )

        ax.set_title(
            "Latest Customer Prediction Probability"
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
                ha="center"
            )

        plt.tight_layout()

        st.pyplot(fig)
        plt.close(fig)

    else:

        st.info(
            "Belum ada prediksi pelanggan baru. "
            "Silakan jalankan Prediction terlebih dahulu."
        )

# =========================================================
# 5. RETENTION SUMMARY
# =========================================================

if show_retention:

    st.divider()

    st.subheader("5. Customer Retention Summary")

    if latest_prediction is not None:

        probability = latest_prediction[
            "churn_probability"
        ]

        prediction = latest_prediction[
            "prediction"
        ]

        if probability >= 0.70:

            priority = "Tinggi"

            recommendations = [
                "Hubungi pelanggan untuk memahami kendala yang dialami.",
                "Evaluasi keluhan dan pengalaman pelanggan.",
                "Berikan penawaran retensi yang relevan.",
                "Lakukan pemantauan aktivitas pelanggan."
            ]

        elif probability >= 0.40:

            priority = "Menengah"

            recommendations = [
                "Lakukan komunikasi berkala dengan pelanggan.",
                "Berikan rekomendasi produk yang relevan.",
                "Tawarkan program loyalitas atau promosi."
            ]

        else:

            priority = "Rendah"

            recommendations = [
                "Pertahankan kualitas layanan.",
                "Jaga komunikasi dengan pelanggan.",
                "Lakukan pemantauan aktivitas transaksi."
            ]

        col1, col2 = st.columns(2)

        with col1:

            st.metric(
                "Retention Priority",
                priority
            )

        with col2:

            st.metric(
                "Predicted Churn",
                "Yes" if prediction == 1 else "No"
            )

        st.markdown("#### Rekomendasi Tindakan")

        for item in recommendations:

            st.markdown(f"- {item}")

    else:

        st.info(
            "Belum ada hasil prediksi untuk membuat ringkasan retensi."
        )

# =========================================================
# 6. RINGKASAN STATUS SISTEM
# =========================================================

st.divider()

st.subheader("6. Status Analisis Sistem")

status_items = {
    "Dataset": dataset is not None,
    "Preprocessing": st.session_state.get(
        "preprocessing_done", False
    ),
    "Train-Test Split": st.session_state.get(
        "split_done", False
    ),
    "Hyperparameter Tuning": st.session_state.get(
        "hyperparameter_done", False
    ),
    "Training": st.session_state.get(
        "training_done", False
    ),
    "Evaluation": st.session_state.get(
        "evaluation_done", False
    ),
    "SHAP Global": st.session_state.get(
        "shap_global_done", False
    ),
    "Prediction": st.session_state.get(
        "prediction_done", False
    )
}

status_df = pd.DataFrame({
    "Tahapan": list(status_items.keys()),
    "Status": [
        "Selesai" if value else "Belum dilakukan"
        for value in status_items.values()
    ]
})

st.dataframe(
    status_df,
    use_container_width=True,
    hide_index=True
)

# =========================================================
# 7. DOWNLOAD LAPORAN DASHBOARD
# =========================================================

st.divider()

st.subheader("7. Download Ringkasan Dashboard")

if evaluation_results is not None:

    evaluation_df = pd.DataFrame({
        "Metric": [
            "Accuracy",
            "Precision",
            "Recall",
            "F1-Score",
            "ROC-AUC"
        ],
        "Value": [
            evaluation_results["accuracy"],
            evaluation_results["precision"],
            evaluation_results["recall"],
            evaluation_results["f1"],
            evaluation_results["roc_auc"]
        ]
    })

    csv = evaluation_df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="📥 Download Ringkasan Evaluasi Model",
        data=csv,
        file_name="dashboard_evaluation_summary.csv",
        mime="text/csv",
        use_container_width=True
    )

else:

    st.info(
        "Ringkasan evaluasi belum tersedia untuk diunduh."
    )

# =========================================================
# KESIMPULAN DASHBOARD
# =========================================================

st.divider()

st.subheader("8. Kesimpulan Dashboard")

if evaluation_results is not None:

    st.markdown(f"""
    Dashboard menyajikan hasil analisis prediksi churn
    pelanggan menggunakan algoritma XGBoost.

    Performa model berdasarkan data testing menunjukkan:

    - Accuracy: **{evaluation_results['accuracy'] * 100:.2f}%**
    - Precision: **{evaluation_results['precision'] * 100:.2f}%**
    - Recall: **{evaluation_results['recall'] * 100:.2f}%**
    - F1-Score: **{evaluation_results['f1'] * 100:.2f}%**

    Interpretasi SHAP digunakan untuk memahami kontribusi
    fitur terhadap prediksi model, sedangkan hasil prediksi
    dapat menjadi masukan dalam penyusunan strategi retensi.
    """)

else:

    st.info(
        "Kesimpulan performa model akan tersedia setelah "
        "proses Evaluation selesai."
    )

st.caption("""
Dashboard ini merupakan ringkasan analisis model prediksi
churn pelanggan. Hasil prediksi dan rekomendasi retensi
perlu ditinjau sesuai kebutuhan bisnis.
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
