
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
# 1. KONFIGURASI HALAMAN
# =========================================================

st.set_page_config(
    page_title="Evaluation Model",
    page_icon="📊",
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
# 3. CEK STATUS TRAINING DAN DATA TESTING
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
# 4. AMBIL MODEL DAN DATA TESTING
# =========================================================

final_model = st.session_state.get("final_model")
X_test = st.session_state.get("X_test")
y_test = st.session_state.get("y_test")

if final_model is None:
    st.error(
        "Final model tidak ditemukan. Silakan ulangi proses Training."
    )
    st.stop()

if X_test is None or y_test is None:
    st.error(
        "Data testing tidak ditemukan. Silakan ulangi Train-Test Split."
    )
    st.stop()

if len(X_test) == 0 or len(y_test) == 0:
    st.error("Data testing kosong.")
    st.stop()

if len(X_test) != len(y_test):
    st.error(
        "Jumlah data X_test dan y_test tidak sama. "
        "Periksa kembali proses Train-Test Split."
    )
    st.stop()

# Memastikan target memiliki dua kelas
y_test_array = np.asarray(y_test).ravel()

if not set(np.unique(y_test_array)).issubset({0, 1}):
    st.error(
        "Target Churn harus menggunakan label 0 dan 1. "
        "Pastikan preprocessing target sudah benar."
    )
    st.stop()

# =========================================================
# 5. INFORMASI DATA TESTING
# =========================================================

st.subheader("1. Informasi Data Testing")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "Jumlah Data Testing",
        f"{len(X_test):,}"
    )

with col2:
    st.metric(
        "Jumlah Fitur",
        X_test.shape[1]
    )

with col3:
    st.metric(
        "Jumlah Kelas",
        len(np.unique(y_test_array))
    )

st.divider()

# =========================================================
# 6. PROSES EVALUASI MODEL
# =========================================================

st.subheader("2. Proses Evaluasi Model")

st.write(
    "Evaluasi dilakukan menggunakan model hasil Training "
    "dan data testing yang tidak digunakan dalam proses pelatihan."
)

if st.button(
    "🚀 Jalankan Evaluasi Model",
    type="primary",
    use_container_width=True
):

    try:
        with st.spinner("Sedang melakukan evaluasi model..."):

            # -------------------------------------------------
            # PREDIKSI KELAS
            # -------------------------------------------------

            y_pred = final_model.predict(X_test)
            y_pred = np.asarray(y_pred).ravel()

            # -------------------------------------------------
            # PREDIKSI PROBABILITAS
            # -------------------------------------------------

            if not hasattr(final_model, "predict_proba"):
                raise ValueError(
                    "Model tidak memiliki fungsi predict_proba()."
                )

            y_probability = final_model.predict_proba(X_test)

            # Menentukan posisi kelas positif (Churn = 1)
            model_classes = np.asarray(final_model.classes_)

            if 1 not in model_classes:
                raise ValueError(
                    "Kelas positif Churn (1) tidak ditemukan pada model."
                )

            churn_index = np.where(model_classes == 1)[0][0]

            y_prob = y_probability[:, churn_index]

            # -------------------------------------------------
            # METRIK EVALUASI
            # -------------------------------------------------

            accuracy = accuracy_score(
                y_test_array,
                y_pred
            )

            precision = precision_score(
                y_test_array,
                y_pred,
                pos_label=1,
                zero_division=0
            )

            recall = recall_score(
                y_test_array,
                y_pred,
                pos_label=1,
                zero_division=0
            )

            f1 = f1_score(
                y_test_array,
                y_pred,
                pos_label=1,
                zero_division=0
            )

            # -------------------------------------------------
            # ROC-AUC DAN ROC CURVE
            # -------------------------------------------------

            if len(np.unique(y_test_array)) == 2:

                roc_auc = roc_auc_score(
                    y_test_array,
                    y_prob
                )

                fpr, tpr, thresholds = roc_curve(
                    y_test_array,
                    y_prob,
                    pos_label=1
                )

            else:
                roc_auc = np.nan
                fpr = None
                tpr = None
                thresholds = None

            # -------------------------------------------------
            # CONFUSION MATRIX
            # -------------------------------------------------

            cm = confusion_matrix(
                y_test_array,
                y_pred,
                labels=[0, 1]
            )

            # -------------------------------------------------
            # CLASSIFICATION REPORT
            # -------------------------------------------------

            report = classification_report(
                y_test_array,
                y_pred,
                labels=[0, 1],
                target_names=["Not Churn", "Churn"],
                output_dict=True,
                zero_division=0
            )

            # -------------------------------------------------
            # HASIL PREDIKSI DATA TESTING
            # -------------------------------------------------

            hasil_prediksi = pd.DataFrame({
                "Actual Churn": y_test_array,
                "Predicted Churn": y_pred,
                "Probability Churn": y_prob
            })

            hasil_prediksi["Actual Label"] = (
                hasil_prediksi["Actual Churn"]
                .map({0: "Not Churn", 1: "Churn"})
            )

            hasil_prediksi["Predicted Label"] = (
                hasil_prediksi["Predicted Churn"]
                .map({0: "Not Churn", 1: "Churn"})
            )

            # -------------------------------------------------
            # MENYIMPAN HASIL KE SESSION STATE
            # -------------------------------------------------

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
                "tpr": tpr,
                "thresholds": thresholds,
                "hasil_prediksi": hasil_prediksi
            }

            st.session_state["evaluation_done"] = True

        st.success("Evaluasi model berhasil dilakukan!")

    except Exception as e:
        st.session_state["evaluation_done"] = False
        st.error(f"Terjadi kesalahan saat evaluasi: {e}")

# =========================================================
# 7. MENAMPILKAN HASIL EVALUASI
# =========================================================

if st.session_state.get("evaluation_done", False):

    results = st.session_state.get("evaluation_results")

    if results is None:
        st.warning(
            "Hasil evaluasi tidak ditemukan. "
            "Silakan jalankan evaluasi kembali."
        )
        st.stop()

    accuracy = results["accuracy"]
    precision = results["precision"]
    recall = results["recall"]
    f1 = results["f1"]
    roc_auc = results["roc_auc"]
    cm = results["confusion_matrix"]

    st.divider()

    # =====================================================
    # 8. METRIK EVALUASI
    # =====================================================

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
        "Seluruh metrik dihitung berdasarkan data testing asli "
        "yang tidak digunakan dalam proses pelatihan model. "
        "Kelas positif yang dievaluasi adalah Churn (1)."
    )

    # =====================================================
    # 9. CONFUSION MATRIX
    # =====================================================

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

    # =====================================================
    # 10. DETAIL CONFUSION MATRIX
    # =====================================================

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

    # =====================================================
    # 11. CLASSIFICATION REPORT
    # =====================================================

    st.divider()
    st.subheader("6. Classification Report")

    report_df = pd.DataFrame(
        results["classification_report"]
    ).transpose()

    st.dataframe(
        report_df.style.format("{:.4f}"),
        use_container_width=True
    )

    # =====================================================
    # 12. ROC CURVE
    # =====================================================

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

    # =====================================================
    # 13. HASIL PREDIKSI DATA TESTING
    # =====================================================

    st.divider()
    st.subheader("8. Hasil Prediksi Data Testing")

    hasil_prediksi = results["hasil_prediksi"]

    st.write(
        "Berikut merupakan contoh hasil prediksi model "
        "terhadap data testing."
    )

    st.dataframe(
        hasil_prediksi.head(20),
        use_container_width=True
    )

    st.caption(
        f"Menampilkan 20 dari {len(hasil_prediksi):,} data testing."
    )

    # =====================================================
    # 14. DOWNLOAD HASIL PREDIKSI
    # =====================================================

    st.subheader("9. Download Hasil Prediksi")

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

    # =====================================================
    # 15. RINGKASAN EVALUASI
    # =====================================================

    st.divider()
    st.subheader("10. Ringkasan Evaluasi")

    st.markdown(f"""
    Berdasarkan hasil evaluasi pada data testing, model
    **XGBoost** memperoleh hasil sebagai berikut:

    - Accuracy: **{accuracy * 100:.2f}%**
    - Precision: **{precision * 100:.2f}%**
    - Recall: **{recall * 100:.2f}%**
    - F1-Score: **{f1 * 100:.2f}%**
    - ROC-AUC: **{roc_auc:.4f}** jika kedua kelas tersedia.

    Hasil evaluasi ini digunakan untuk mengetahui kemampuan
    model dalam mengidentifikasi pelanggan yang berpotensi
    melakukan churn.

    Tahap selanjutnya adalah interpretasi model menggunakan
    **SHAP (SHapley Additive exPlanations)** untuk mengetahui
    kontribusi fitur terhadap hasil prediksi model.
    """)

else:

    st.info(
        "Hasil evaluasi belum tersedia. "
        "Klik tombol 'Jalankan Evaluasi Model' untuk memulai."
    )

# =========================================================
# 16. FOOTER
# =========================================================

st.divider()

st.markdown("""
    <div style="text-align:center; color:gray; padding:10px;">
        Customer Churn Prediction using XGBoost and SHAP
        <br>
        © 2026
    </div>
""", unsafe_allow_html=True)