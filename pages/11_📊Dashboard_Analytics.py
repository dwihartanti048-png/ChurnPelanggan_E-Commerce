
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

# =========================================================
# 1. KONFIGURASI HALAMAN
# =========================================================

st.set_page_config(
    page_title="Dashboard Analytics",
    page_icon="📈",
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
            📈 Dashboard Analytics
        </h1>
        <p style="color:#EAF2F8; margin:5px 0 0 0;">
            Customer Churn Prediction using XGBoost and SHAP
        </p>
    </div>
""", unsafe_allow_html=True)

st.write("""
Dashboard ini menyajikan ringkasan hasil prediksi churn,
evaluasi performa model XGBoost, interpretasi SHAP,
serta analisis risiko pelanggan sebagai pendukung
strategi retensi pelanggan.
""")

# =========================================================
# 3. FUNGSI FORMAT
# =========================================================

def format_percent(value):
    if value is None or not np.isfinite(value):
        return "N/A"
    return f"{value * 100:.2f}%"


def format_decimal(value):
    if value is None or not np.isfinite(value):
        return "N/A"
    return f"{value:.4f}"


def safe_rate(numerator, denominator):
    if denominator == 0:
        return np.nan
    return numerator / denominator


# =========================================================
# 4. MENGAMBIL SESSION STATE
# =========================================================

dataset = st.session_state.get(
    "dataset_clean",
    st.session_state.get("dataset")
)

final_model = st.session_state.get("final_model")

X_test = st.session_state.get("X_test")
y_test = st.session_state.get("y_test")

evaluation_results = st.session_state.get(
    "evaluation_results"
)

shap_importance = st.session_state.get(
    "shap_global_importance"
)

shap_features = st.session_state.get(
    "shap_global_features"
)

latest_prediction = st.session_state.get(
    "latest_prediction"
)

retention_summary = st.session_state.get(
    "retention_summary"
)

# =========================================================
# 5. STATUS SISTEM
# =========================================================

st.subheader("1. Status Sistem Analitik")

col1, col2, col3, col4 = st.columns(4)

with col1:
    status_training = st.session_state.get(
        "training_done", False
    )

    st.metric(
        "Training",
        "Selesai" if status_training else "Belum"
    )

with col2:
    status_evaluation = st.session_state.get(
        "evaluation_done", False
    )

    st.metric(
        "Evaluation",
        "Selesai" if status_evaluation else "Belum"
    )

with col3:
    status_shap = st.session_state.get(
        "shap_global_done", False
    )

    st.metric(
        "SHAP Global",
        "Selesai" if status_shap else "Belum"
    )

with col4:
    status_prediction = st.session_state.get(
        "prediction_done", False
    )

    st.metric(
        "Prediction",
        "Selesai" if status_prediction else "Belum"
    )

st.divider()

# =========================================================
# 6. INFORMASI DATASET
# =========================================================

st.subheader("2. Ringkasan Dataset")

dataset_rows = 0
dataset_columns = 0
dataset_churn = None
dataset_not_churn = None

if isinstance(dataset, pd.DataFrame):

    dataset_rows = len(dataset)
    dataset_columns = len(dataset.columns)

    if "Churn" in dataset.columns:

        target_values = dataset["Churn"]

        if pd.api.types.is_numeric_dtype(target_values):

            dataset_churn = int(
                (target_values == 1).sum()
            )

            dataset_not_churn = int(
                (target_values == 0).sum()
            )

        else:

            target_normalized = (
                target_values.astype(str)
                .str.strip()
                .str.lower()
            )

            dataset_churn = int(
                target_normalized.isin(
                    ["1", "yes", "true", "churn"]
                ).sum()
            )

            dataset_not_churn = int(
                target_normalized.isin(
                    ["0", "no", "false", "not churn"]
                ).sum()
            )

else:

    st.info(
        "Informasi dataset belum tersedia. "
        "Jalankan halaman Dataset terlebih dahulu."
    )

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        "Jumlah Data",
        f"{dataset_rows:,}"
    )

with col2:
    st.metric(
        "Jumlah Kolom",
        f"{dataset_columns:,}"
    )

with col3:
    st.metric(
        "Jumlah Churn",
        f"{dataset_churn:,}"
        if dataset_churn is not None else "N/A"
    )

with col4:
    st.metric(
        "Jumlah Not Churn",
        f"{dataset_not_churn:,}"
        if dataset_not_churn is not None else "N/A"
    )

# =========================================================
# 7. DISTRIBUSI TARGET DATASET
# =========================================================

if (
    dataset_churn is not None
    and dataset_not_churn is not None
):

    st.markdown("**Distribusi Target Churn**")

    fig, ax = plt.subplots(figsize=(7, 4))

    labels = [
        "Not Churn",
        "Churn"
    ]

    values = [
        dataset_not_churn,
        dataset_churn
    ]

    bars = ax.bar(
        labels,
        values
    )

    ax.set_title(
        "Distribusi Pelanggan berdasarkan Churn"
    )

    ax.set_ylabel("Jumlah Pelanggan")
    ax.grid(axis="y", alpha=0.3)

    for bar, value in zip(bars, values):

        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{value:,}",
            ha="center",
            va="bottom"
        )

    plt.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

st.divider()

# =========================================================
# 8. EVALUATION MODEL
# =========================================================

st.subheader("3. Performa Model XGBoost")

if evaluation_results is not None:

    accuracy = evaluation_results.get("accuracy")
    precision = evaluation_results.get("precision")
    recall = evaluation_results.get("recall")
    f1 = evaluation_results.get("f1")
    roc_auc = evaluation_results.get("roc_auc")

    col1, col2, col3, col4, col5 = st.columns(5)

    with col1:
        st.metric(
            "Accuracy",
            format_percent(accuracy)
        )

    with col2:
        st.metric(
            "Precision",
            format_percent(precision)
        )

    with col3:
        st.metric(
            "Recall",
            format_percent(recall)
        )

    with col4:
        st.metric(
            "F1-Score",
            format_percent(f1)
        )

    with col5:
        st.metric(
            "ROC-AUC",
            format_decimal(roc_auc)
        )

    st.caption(
        "Metrik di atas menggunakan hasil evaluasi pada data testing "
        "dengan threshold klasifikasi bawaan model."
    )

else:

    st.warning(
        "Hasil Evaluation belum tersedia. "
        "Jalankan halaman Evaluation terlebih dahulu."
    )

# =========================================================
# 9. CONFUSION MATRIX
# =========================================================

if evaluation_results is not None:

    st.markdown("**Confusion Matrix**")

    cm = evaluation_results.get(
        "confusion_matrix"
    )

    if cm is not None:

        cm = np.asarray(cm)

        fig, ax = plt.subplots(figsize=(6, 5))

        im = ax.imshow(
            cm,
            cmap="Blues",
            interpolation="nearest"
        )

        ax.set_title("Confusion Matrix - XGBoost")
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("Actual Label")

        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])

        ax.set_xticklabels([
            "Not Churn",
            "Churn"
        ])

        ax.set_yticklabels([
            "Not Churn",
            "Churn"
        ])

        for i in range(2):
            for j in range(2):

                ax.text(
                    j,
                    i,
                    str(cm[i, j]),
                    ha="center",
                    va="center",
                    color="black",
                    fontsize=14,
                    fontweight="bold"
                )

        plt.colorbar(im, ax=ax)
        plt.tight_layout()

        st.pyplot(fig)
        plt.close(fig)

st.divider()

# =========================================================
# 10. SHAP GLOBAL ANALYSIS
# =========================================================

st.subheader("4. SHAP Global Feature Importance")

if shap_importance is not None:

    if isinstance(shap_importance, pd.DataFrame):

        importance_df = shap_importance.copy()

    else:

        importance_df = pd.DataFrame(
            shap_importance
        )

    required_columns = [
        "Feature",
        "Mean Absolute SHAP"
    ]

    if all(
        column in importance_df.columns
        for column in required_columns
    ):

        importance_df = importance_df.sort_values(
            "Mean Absolute SHAP",
            ascending=False
        )

        top_n = min(
            10,
            len(importance_df)
        )

        top_features = importance_df.head(top_n)

        st.write(
            "Berikut adalah sepuluh fitur dengan kontribusi "
            "global terbesar berdasarkan Mean Absolute SHAP."
        )

        fig, ax = plt.subplots(figsize=(9, 6))

        plot_df = top_features.sort_values(
            "Mean Absolute SHAP",
            ascending=True
        )

        ax.barh(
            plot_df["Feature"],
            plot_df["Mean Absolute SHAP"]
        )

        ax.set_title(
            "Top 10 Global Feature Importance",
            fontweight="bold"
        )

        ax.set_xlabel("Mean Absolute SHAP")
        ax.set_ylabel("Feature")
        ax.grid(axis="x", alpha=0.3)

        plt.tight_layout()

        st.pyplot(fig)
        plt.close(fig)

        st.dataframe(
            importance_df.head(10).style.format({
                "Mean Absolute SHAP": "{:.6f}"
            }),
            use_container_width=True,
            hide_index=True
        )

    else:

        st.warning(
            "Format tabel SHAP Global tidak sesuai. "
            "Periksa kembali halaman SHAP Global."
        )

else:

    st.warning(
        "Hasil SHAP Global belum tersedia. "
        "Jalankan halaman SHAP Global terlebih dahulu."
    )

st.divider()

# =========================================================
# 11. ANALISIS RISIKO DATA TESTING
# =========================================================

st.subheader("5. Analisis Risiko Churn Data Testing")

if (
    evaluation_results is not None
    and X_test is not None
    and y_test is not None
):

    y_test_array = np.asarray(y_test).ravel()

    y_probability = evaluation_results.get(
        "y_prob"
    )

    if y_probability is not None:

        y_probability = np.asarray(
            y_probability
        ).ravel()

        if len(y_test_array) != len(y_probability):

            st.error(
                "Jumlah data aktual dan probabilitas prediksi "
                "tidak sama. Periksa kembali hasil Evaluation."
            )

        else:

            # -------------------------------------------------
            # BATAS RISIKO OPERASIONAL
            # -------------------------------------------------

            st.write("""
            Pengelompokan risiko berikut menggunakan batas
            operasional awal yang dapat disesuaikan.
            """)

            col1, col2 = st.columns(2)

            with col1:
                risk_low = st.slider(
                    "Batas risiko rendah (%)",
                    min_value=0,
                    max_value=90,
                    value=40,
                    step=5,
                    key="dashboard_risk_low"
                )

            with col2:
                risk_high = st.slider(
                    "Batas risiko tinggi (%)",
                    min_value=10,
                    max_value=100,
                    value=70,
                    step=5,
                    key="dashboard_risk_high"
                )

            if risk_low >= risk_high:

                st.error(
                    "Batas risiko rendah harus lebih kecil "
                    "daripada batas risiko tinggi."
                )

            else:

                low_limit = risk_low / 100
                high_limit = risk_high / 100

                # -------------------------------------------------
                # MEMBENTUK TABEL ANALISIS
                # -------------------------------------------------

                risk_df = pd.DataFrame({
                    "Actual Churn": y_test_array,
                    "Churn Probability": y_probability
                })

                risk_df["Risk Category"] = np.select(
                    [
                        risk_df["Churn Probability"] < low_limit,
                        risk_df["Churn Probability"] < high_limit
                    ],
                    [
                        "Rendah",
                        "Sedang"
                    ],
                    default="Tinggi"
                )

                risk_order = [
                    "Rendah",
                    "Sedang",
                    "Tinggi"
                ]

                risk_df["Risk Category"] = pd.Categorical(
                    risk_df["Risk Category"],
                    categories=risk_order,
                    ordered=True
                )

                # -------------------------------------------------
                # DISTRIBUSI RISIKO
                # -------------------------------------------------

                risk_distribution = (
                    risk_df["Risk Category"]
                    .value_counts()
                    .reindex(risk_order, fill_value=0)
                )

                st.markdown("**Distribusi Kategori Risiko**")

                col1, col2, col3 = st.columns(3)

                with col1:
                    st.metric(
                        "Risiko Rendah",
                        f"{risk_distribution['Rendah']:,}"
                    )

                with col2:
                    st.metric(
                        "Risiko Sedang",
                        f"{risk_distribution['Sedang']:,}"
                    )

                with col3:
                    st.metric(
                        "Risiko Tinggi",
                        f"{risk_distribution['Tinggi']:,}"
                    )

                fig, ax = plt.subplots(figsize=(8, 4))

                ax.bar(
                    risk_order,
                    [
                        risk_distribution[x]
                        for x in risk_order
                    ]
                )

                ax.set_title(
                    "Distribusi Risiko Churn Pelanggan"
                )

                ax.set_xlabel("Kategori Risiko")
                ax.set_ylabel("Jumlah Pelanggan")
                ax.grid(axis="y", alpha=0.3)

                plt.tight_layout()

                st.pyplot(fig)
                plt.close(fig)

                # -------------------------------------------------
                # CHURN AKTUAL PADA SETIAP KATEGORI RISIKO
                # -------------------------------------------------

                st.markdown(
                    "**Persentase Churn Aktual berdasarkan Kategori Risiko**"
                )

                risk_summary = (
                    risk_df.groupby(
                        "Risk Category",
                        observed=False
                    )
                    .agg(
                        Jumlah_Pelanggan=(
                            "Actual Churn",
                            "count"
                        ),
                        Jumlah_Churn_Aktual=(
                            "Actual Churn",
                            "sum"
                        )
                    )
                    .reindex(risk_order)
                    .reset_index()
                )

                risk_summary["Actual Churn Rate"] = (
                    risk_summary["Jumlah_Churn_Aktual"]
                    / risk_summary["Jumlah_Pelanggan"].replace(
                        0,
                        np.nan
                    )
                )

                risk_summary["Actual Churn Rate (%)"] = (
                    risk_summary["Actual Churn Rate"] * 100
                )

                st.dataframe(
                    risk_summary.style.format({
                        "Actual Churn Rate": "{:.4f}",
                        "Actual Churn Rate (%)": "{:.2f}%"
                    }),
                    use_container_width=True,
                    hide_index=True
                )

                fig, ax = plt.subplots(figsize=(8, 4))

                valid_summary = risk_summary.dropna(
                    subset=["Actual Churn Rate (%)"]
                )

                ax.bar(
                    valid_summary["Risk Category"].astype(str),
                    valid_summary["Actual Churn Rate (%)"]
                )

                ax.set_title(
                    "Actual Churn Rate per Risk Category"
                )

                ax.set_xlabel("Risk Category")
                ax.set_ylabel("Actual Churn Rate (%)")
                ax.set_ylim(0, 100)
                ax.grid(axis="y", alpha=0.3)

                plt.tight_layout()

                st.pyplot(fig)
                plt.close(fig)

                st.caption(
                    "Actual Churn Rate dihitung dari label aktual "
                    "pada data testing, bukan dari probabilitas prediksi."
                )

                # Simpan analisis risiko
                st.session_state["dashboard_risk_results"] = (
                    risk_df.copy()
                )

                st.session_state["dashboard_risk_summary"] = (
                    risk_summary.copy()
                )

else:

    st.info(
        "Analisis risiko belum dapat ditampilkan. "
        "Pastikan Evaluation dan Train-Test Split sudah selesai."
    )

st.divider()

# =========================================================
# 12. ANALISIS SENSITIVITAS THRESHOLD
# =========================================================

st.subheader("6. Analisis Sensitivitas Threshold")

st.write("""
Analisis ini membandingkan perubahan metrik klasifikasi
ketika batas probabilitas untuk menentukan kelas Churn
diubah. Analisis dilakukan pada probabilitas prediksi
data testing yang sama.
""")

if (
    evaluation_results is not None
    and y_test is not None
    and evaluation_results.get("y_prob") is not None
):

    y_true = np.asarray(y_test).ravel()

    y_prob = np.asarray(
        evaluation_results["y_prob"]
    ).ravel()

    if len(np.unique(y_true)) == 2:

        threshold_values = [
            0.30,
            0.40,
            0.50,
            0.60,
            0.70
        ]

        sensitivity_rows = []

        for threshold in threshold_values:

            y_threshold_pred = (
                y_prob >= threshold
            ).astype(int)

            threshold_accuracy = accuracy_score(
                y_true,
                y_threshold_pred
            )

            threshold_precision = precision_score(
                y_true,
                y_threshold_pred,
                pos_label=1,
                zero_division=0
            )

            threshold_recall = recall_score(
                y_true,
                y_threshold_pred,
                pos_label=1,
                zero_division=0
            )

            threshold_f1 = f1_score(
                y_true,
                y_threshold_pred,
                pos_label=1,
                zero_division=0
            )

            sensitivity_rows.append({
                "Threshold": threshold,
                "Accuracy": threshold_accuracy,
                "Precision": threshold_precision,
                "Recall": threshold_recall,
                "F1-Score": threshold_f1
            })

        sensitivity_df = pd.DataFrame(
            sensitivity_rows
        )

        st.dataframe(
            sensitivity_df.style.format({
                "Threshold": "{:.2f}",
                "Accuracy": "{:.4f}",
                "Precision": "{:.4f}",
                "Recall": "{:.4f}",
                "F1-Score": "{:.4f}"
            }),
            use_container_width=True,
            hide_index=True
        )

        # -------------------------------------------------
        # VISUALISASI PERUBAHAN METRIK
        # -------------------------------------------------

        fig, ax = plt.subplots(figsize=(9, 5))

        ax.plot(
            sensitivity_df["Threshold"],
            sensitivity_df["Accuracy"],
            marker="o",
            label="Accuracy"
        )

        ax.plot(
            sensitivity_df["Threshold"],
            sensitivity_df["Precision"],
            marker="o",
            label="Precision"
        )

        ax.plot(
            sensitivity_df["Threshold"],
            sensitivity_df["Recall"],
            marker="o",
            label="Recall"
        )

        ax.plot(
            sensitivity_df["Threshold"],
            sensitivity_df["F1-Score"],
            marker="o",
            label="F1-Score"
        )

        ax.set_title(
            "Threshold Sensitivity Analysis"
        )

        ax.set_xlabel("Classification Threshold")
        ax.set_ylabel("Score")
        ax.set_ylim(0, 1.05)

        ax.legend()
        ax.grid(alpha=0.3)

        plt.tight_layout()

        st.pyplot(fig)
        plt.close(fig)

        st.session_state["threshold_sensitivity"] = (
            sensitivity_df.copy()
        )

        st.caption("""
        Catatan: tabel ini merupakan analisis sensitivitas
        pada data testing. Pemilihan threshold operasional
        sebaiknya ditentukan menggunakan data validasi
        atau prosedur validasi yang terpisah agar tidak
        mengoptimalkan keputusan berdasarkan data testing.
        """)

    else:

        st.warning(
            "Analisis threshold memerlukan data testing "
            "yang memiliki dua kelas."
        )

else:

    st.info(
        "Hasil Evaluation belum tersedia untuk analisis threshold."
    )

st.divider()

# =========================================================
# 13. HASIL PREDICTION TERAKHIR
# =========================================================

st.subheader("7. Ringkasan Prediction Terakhir")

if latest_prediction is not None:

    prediction_label = latest_prediction.get(
        "prediction_label",
        "Tidak tersedia"
    )

    churn_probability = latest_prediction.get(
        "churn_probability",
        0
    )

    not_churn_probability = latest_prediction.get(
        "not_churn_probability",
        0
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Hasil Prediksi",
            prediction_label
        )

    with col2:
        st.metric(
            "Probabilitas Churn",
            format_percent(churn_probability)
        )

    with col3:
        st.metric(
            "Probabilitas Not Churn",
            format_percent(not_churn_probability)
        )

else:

    st.info(
        "Belum ada prediksi pelanggan baru. "
        "Jalankan halaman Prediction terlebih dahulu."
    )

st.divider()

# =========================================================
# 14. RINGKASAN RETENTION
# =========================================================

st.subheader("8. Ringkasan Strategi Retensi")

if retention_summary is not None:

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Prediksi",
            retention_summary.get(
                "prediction",
                "N/A"
            )
        )

    with col2:
        st.metric(
            "Kategori Risiko",
            retention_summary.get(
                "risk_category",
                "N/A"
            )
        )

    with col3:
        st.metric(
            "Probabilitas Churn",
            format_percent(
                retention_summary.get(
                    "churn_probability"
                )
            )
        )

    top_features = retention_summary.get(
        "top_positive_features",
        []
    )

    st.markdown("**Faktor pendorong Churn yang teridentifikasi:**")

    if top_features:

        for feature in top_features:
            st.markdown(f"- {feature}")

    else:

        st.info(
            "Tidak ada fitur dengan kontribusi SHAP positif."
        )

else:

    st.info(
        "Ringkasan Retention belum tersedia. "
        "Jalankan analisis pada halaman Retention terlebih dahulu."
    )

st.divider()

# =========================================================
# 15. DOWNLOAD RINGKASAN DASHBOARD
# =========================================================

st.subheader("9. Download Ringkasan Dashboard")

dashboard_summary = []

if evaluation_results is not None:

    dashboard_summary.extend([
        {
            "Komponen": "Accuracy",
            "Nilai": evaluation_results.get("accuracy")
        },
        {
            "Komponen": "Precision",
            "Nilai": evaluation_results.get("precision")
        },
        {
            "Komponen": "Recall",
            "Nilai": evaluation_results.get("recall")
        },
        {
            "Komponen": "F1-Score",
            "Nilai": evaluation_results.get("f1")
        },
        {
            "Komponen": "ROC-AUC",
            "Nilai": evaluation_results.get("roc_auc")
        }
    ])

if latest_prediction is not None:

    dashboard_summary.extend([
        {
            "Komponen": "Prediction",
            "Nilai": latest_prediction.get("prediction_label")
        },
        {
            "Komponen": "Churn Probability",
            "Nilai": latest_prediction.get("churn_probability")
        }
    ])

if retention_summary is not None:

    dashboard_summary.extend([
        {
            "Komponen": "Risk Category",
            "Nilai": retention_summary.get("risk_category")
        },
        {
            "Komponen": "Retention Prediction",
            "Nilai": retention_summary.get("prediction")
        }
    ])

if dashboard_summary:

    summary_df = pd.DataFrame(
        dashboard_summary
    )

    csv = summary_df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="📥 Download Dashboard Summary (CSV)",
        data=csv,
        file_name="dashboard_analytics_summary.csv",
        mime="text/csv",
        use_container_width=True
    )

else:

    st.info(
        "Belum ada hasil analisis yang dapat diunduh."
    )

# =========================================================
# 16. KESIMPULAN DASHBOARD
# =========================================================

st.divider()
st.subheader("10. Kesimpulan Analitik")

if evaluation_results is not None:

    st.markdown(f"""
    Dashboard ini menyajikan hasil analisis prediksi churn
    menggunakan model XGBoost.

    Berdasarkan evaluasi pada data testing, model memperoleh:

    - Accuracy: **{format_percent(evaluation_results.get("accuracy"))}**
    - Precision: **{format_percent(evaluation_results.get("precision"))}**
    - Recall: **{format_percent(evaluation_results.get("recall"))}**
    - F1-Score: **{format_percent(evaluation_results.get("f1"))}**
    - ROC-AUC: **{format_decimal(evaluation_results.get("roc_auc"))}**

    Interpretasi SHAP Global digunakan untuk mengetahui fitur
    yang memiliki kontribusi terbesar terhadap output model.
    Sementara itu, analisis risiko dan SHAP Local membantu
    memberikan informasi yang lebih spesifik mengenai pelanggan.

    Hasil analisis tersebut dapat menjadi bahan pertimbangan
    dalam menyusun strategi retensi pelanggan berbasis data.
    """)

else:

    st.info(
        "Kesimpulan analitik akan tersedia setelah proses "
        "Evaluation selesai."
    )

st.caption("""
Catatan: Hasil prediksi dan interpretasi model merupakan
informasi pendukung pengambilan keputusan. Rekomendasi
retensi tetap perlu disesuaikan dengan kondisi pelanggan
dan kebijakan bisnis.
""")

# =========================================================
# 17. FOOTER
# =========================================================

st.divider()

st.markdown("""
    <div style="text-align:center; color:gray; padding:10px;">
        Customer Churn Prediction using XGBoost and SHAP
        <br>
        © 2026
    </div>
""", unsafe_allow_html=True)
