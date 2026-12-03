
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
    confusion_matrix,
    classification_report,
    roc_curve
)

# =========================================================
# KONFIGURASI HALAMAN
# =========================================================

st.set_page_config(
    page_title="Evaluation Model",
    page_icon="📊",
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
            📊 Model Evaluation
        </h1>
        <p style="color:#EAF2F8; margin:5px 0 0 0;">
            Evaluasi performa model XGBoost dalam memprediksi
            pelanggan yang berpotensi melakukan churn.
        </p>
    </div>
""", unsafe_allow_html=True)

st.write(
    "Halaman ini digunakan untuk mengukur kemampuan model "
    "dalam melakukan prediksi terhadap data testing."
)

# =========================================================
# CEK STATUS TRAINING DAN DATA TESTING
# =========================================================

if not st.session_state.get("training_done", False):
    st.warning(
        "Model belum dilatih. Silakan lakukan proses Training terlebih dahulu."
    )
    st.stop()

if not st.session_state.get("split_done", False):
    st.warning(
        "Data Train-Test Split belum tersedia. "
        "Silakan lakukan pembagian data terlebih dahulu."
    )
    st.stop()

# =========================================================
# AMBIL MODEL DAN DATA TESTING
# =========================================================

final_model = st.session_state.get("final_model")
X_test = st.session_state.get("X_test")
y_test = st.session_state.get("y_test")

if final_model is None:
    st.error("Final model tidak ditemukan. Silakan ulangi proses Training.")
    st.stop()

if X_test is None or y_test is None:
    st.error("Data testing tidak ditemukan. Silakan ulangi Train-Test Split.")
    st.stop()

if len(X_test) == 0 or len(y_test) == 0:
    st.error("Data testing kosong.")
    st.stop()

# =========================================================
# INFORMASI DATA TESTING
# =========================================================

st.subheader("1. Informasi Data Testing")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Jumlah Data Testing", f"{len(X_test):,}")

with col2:
    st.metric("Jumlah Fitur", X_test.shape[1])

with col3:
    st.metric(
        "Jumlah Kelas",
        len(np.unique(y_test))
    )

st.divider()

# =========================================================
# PROSES EVALUASI
# =========================================================

st.subheader("2. Proses Evaluasi Model")

st.write(
    "Klik tombol berikut untuk menjalankan prediksi dan "
    "menghitung metrik evaluasi menggunakan data testing."
)

if st.button(
    "🚀 Jalankan Evaluasi Model",
    type="primary",
    use_container_width=True
):

    try:
        with st.spinner("Sedang melakukan evaluasi model..."):

            # Prediksi kelas
            y_pred = final_model.predict(X_test)

            # Prediksi probabilitas
            y_prob = final_model.predict_proba(X_test)[:, 1]

            # Menghitung metrik evaluasi
            accuracy = accuracy_score(y_test, y_pred)

            precision = precision_score(
                y_test,
                y_pred,
                zero_division=0
            )

            recall = recall_score(
                y_test,
                y_pred,
                zero_division=0
            )

            f1 = f1_score(
                y_test,
                y_pred,
                zero_division=0
            )

            # ROC-AUC hanya dapat dihitung jika kedua kelas
            # tersedia dalam data testing
            if len(np.unique(y_test)) == 2:
                roc_auc = roc_auc_score(y_test, y_prob)

                fpr, tpr, thresholds = roc_curve(
                    y_test,
                    y_prob
                )
            else:
                roc_auc = np.nan
                fpr = None
                tpr = None

            # Confusion Matrix
            cm = confusion_matrix(
                y_test,
                y_pred,
                labels=[0, 1]
            )

            # Classification Report
            report = classification_report(
                y_test,
                y_pred,
                labels=[0, 1],
                target_names=["Not Churn", "Churn"],
                output_dict=True,
                zero_division=0
            )

            # Menyimpan hasil evaluasi
            st.session_state["evaluation_results"] = {
                "accuracy": accuracy,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "roc_auc": roc_auc,
                "confusion_matrix": cm,
                "classification_report": report,
                "y_pred": y_pred,
                "y_prob": y_prob,
                "fpr": fpr,
                "tpr": tpr
            }

            st.session_state["evaluation_done"] = True

        st.success("Evaluasi model berhasil dilakukan!")

    except Exception as e:
        st.error(f"Terjadi kesalahan saat evaluasi: {e}")

# =========================================================
# MENAMPILKAN HASIL EVALUASI
# =========================================================

if st.session_state.get("evaluation_done", False):

    results = st.session_state["evaluation_results"]

    accuracy = results["accuracy"]
    precision = results["precision"]
    recall = results["recall"]
    f1 = results["f1"]
    roc_auc = results["roc_auc"]
    cm = results["confusion_matrix"]

    st.divider()

    # -----------------------------------------------------
    # 3. METRIK EVALUASI
    # -----------------------------------------------------

    st.subheader("3. Hasil Metrik Evaluasi")

    col1, col2, col3, col4, col5 = st.columns(5)

    with col1:
        st.metric(
            "Accuracy",
            f"{accuracy * 100:.2f}%"
        )

    with col2:
        st.metric(
            "Precision",
            f"{precision * 100:.2f}%"
        )

    with col3:
        st.metric(
            "Recall",
            f"{recall * 100:.2f}%"
        )

    with col4:
        st.metric(
            "F1-Score",
            f"{f1 * 100:.2f}%"
        )

    with col5:
        st.metric(
            "ROC-AUC",
            f"{roc_auc:.4f}" if not np.isnan(roc_auc) else "N/A"
        )

    st.caption(
        "Seluruh metrik dihitung berdasarkan data testing "
        "yang tidak digunakan dalam proses pelatihan model."
    )

    # -----------------------------------------------------
    # 4. CONFUSION MATRIX
    # -----------------------------------------------------

    st.divider()
    st.subheader("4. Confusion Matrix")

    st.write(
        "Confusion Matrix menunjukkan perbandingan antara "
        "hasil prediksi model dan kelas aktual pelanggan."
    )

    fig, ax = plt.subplots(figsize=(7, 5))

    im = ax.imshow(
        cm,
        interpolation="nearest",
        cmap="Blues"
    )

    ax.set_title(
        "Confusion Matrix - XGBoost",
        fontsize=14,
        fontweight="bold"
    )

    ax.set_xlabel("Predicted Label", fontsize=11)
    ax.set_ylabel("Actual Label", fontsize=11)

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])

    ax.set_xticklabels(["Not Churn", "Churn"])
    ax.set_yticklabels(["Not Churn", "Churn"])

    # Menampilkan angka pada setiap kotak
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

    # -----------------------------------------------------
    # 5. DETAIL CONFUSION MATRIX
    # -----------------------------------------------------

    st.subheader("5. Detail Hasil Klasifikasi")

    tn, fp, fn, tp = cm.ravel()

    col1, col2 = st.columns(2)

    with col1:
        st.metric("True Negative (TN)", f"{tn:,}")
        st.metric("False Positive (FP)", f"{fp:,}")

    with col2:
        st.metric("False Negative (FN)", f"{fn:,}")
        st.metric("True Positive (TP)", f"{tp:,}")

    st.markdown("""
    **Keterangan:**

    - **True Negative (TN):** Pelanggan tidak churn dan diprediksi tidak churn.
    - **False Positive (FP):** Pelanggan tidak churn tetapi diprediksi churn.
    - **False Negative (FN):** Pelanggan churn tetapi diprediksi tidak churn.
    - **True Positive (TP):** Pelanggan churn dan diprediksi churn.
    """)

    # -----------------------------------------------------
    # 6. CLASSIFICATION REPORT
    # -----------------------------------------------------

    st.divider()
    st.subheader("6. Classification Report")

    report_df = pd.DataFrame(
        results["classification_report"]
    ).transpose()

    st.dataframe(
        report_df.style.format("{:.4f}"),
        use_container_width=True
    )

    # -----------------------------------------------------
    # 7. ROC CURVE
    # -----------------------------------------------------

    st.divider()
    st.subheader("7. ROC Curve")

    if results["fpr"] is not None:

        fig, ax = plt.subplots(figsize=(7, 5))

        ax.plot(
            results["fpr"],
            results["tpr"],
            linewidth=2,
            label=f"XGBoost (AUC = {roc_auc:.4f})"
        )

        ax.plot(
            [0, 1],
            [0, 1],
            linestyle="--",
            linewidth=1,
            label="Random Classifier"
        )

        ax.set_title(
            "ROC Curve - XGBoost",
            fontsize=14,
            fontweight="bold"
        )

        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")

        ax.legend(loc="lower right")
        ax.grid(alpha=0.3)

        plt.tight_layout()

        st.pyplot(fig)
        plt.close(fig)

        st.write(
            f"Nilai ROC-AUC model adalah **{roc_auc:.4f}**."
        )

    else:
        st.warning(
            "ROC Curve tidak dapat ditampilkan karena "
            "data testing hanya memiliki satu kelas."
        )

    # -----------------------------------------------------
    # 8. HASIL PREDIKSI DATA TESTING
    # -----------------------------------------------------

    st.divider()
    st.subheader("8. Hasil Prediksi Data Testing")

    hasil_prediksi = pd.DataFrame({
        "Actual Churn": np.asarray(y_test),
        "Predicted Churn": results["y_pred"],
        "Probability Churn": results["y_prob"]
    })

    # Mengubah label numerik menjadi keterangan
    hasil_prediksi["Actual Label"] = (
        hasil_prediksi["Actual Churn"]
        .map({0: "Not Churn", 1: "Churn"})
    )

    hasil_prediksi["Predicted Label"] = (
        hasil_prediksi["Predicted Churn"]
        .map({0: "Not Churn", 1: "Churn"})
    )

    st.dataframe(
        hasil_prediksi.head(20),
        use_container_width=True
    )

    # -----------------------------------------------------
    # 9. DOWNLOAD HASIL PREDIKSI
    # -----------------------------------------------------

    csv = hasil_prediksi.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="📥 Download Hasil Prediksi (CSV)",
        data=csv,
        file_name="hasil_evaluasi_xgboost.csv",
        mime="text/csv",
        use_container_width=True
    )

    # -----------------------------------------------------
    # 10. KESIMPULAN
    # -----------------------------------------------------

    st.divider()
    st.subheader("9. Ringkasan Evaluasi")

    st.markdown(f"""
    Berdasarkan hasil evaluasi pada data testing, model
    **XGBoost** memperoleh hasil sebagai berikut:

    - Accuracy: **{accuracy * 100:.2f}%**
    - Precision: **{precision * 100:.2f}%**
    - Recall: **{recall * 100:.2f}%**
    - F1-Score: **{f1 * 100:.2f}%**
    - ROC-AUC: **{roc_auc:.4f}** jika kedua kelas tersedia.

    Hasil evaluasi ini dapat digunakan untuk menilai kemampuan
    model dalam mengidentifikasi pelanggan yang berpotensi
    melakukan churn sebelum dilanjutkan ke tahap interpretasi
    menggunakan SHAP.
    """)

else:

    st.info(
        "Hasil evaluasi belum tersedia. "
        "Klik tombol 'Jalankan Evaluasi Model' untuk memulai."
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
