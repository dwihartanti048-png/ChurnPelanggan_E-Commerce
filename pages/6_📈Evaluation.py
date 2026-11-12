
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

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
from pathlib import Path


# =========================================================
# KONFIGURASI HALAMAN
# =========================================================
st.set_page_config(
    page_title="Evaluation - Customer Churn",
    page_icon="📈",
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
        <h1>📈 Model Evaluation</h1>
        <p>
            Evaluasi performa model XGBoost dalam memprediksi
            pelanggan yang berpotensi melakukan churn.
        </p>
    </div>
    """,
    unsafe_allow_html=True
)

st.write("")


# =========================================================
# VALIDASI SESSION STATE
# =========================================================
required_keys = [
    "final_model",
    "X_test",
    "y_test"
]

missing_keys = [
    key for key in required_keys
    if key not in st.session_state
]

if missing_keys:
    st.warning(
        "Data evaluasi belum tersedia. "
        "Silakan selesaikan proses Train-Test Split dan Training terlebih dahulu."
    )
    st.stop()


model = st.session_state["final_model"]
X_test = st.session_state["X_test"]
y_test = st.session_state["y_test"]


if len(X_test) == 0 or len(y_test) == 0:
    st.error("Data testing kosong. Silakan periksa kembali pembagian data.")
    st.stop()


# =========================================================
# INFORMASI DATA TESTING
# =========================================================
st.subheader("Informasi Evaluasi")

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
        y_test.nunique()
    )

st.caption(
    "Evaluasi dilakukan menggunakan data testing yang tidak digunakan "
    "untuk melatih model."
)

st.divider()


# =========================================================
# PROSES PREDIKSI
# =========================================================
try:
    y_pred = model.predict(X_test)

    y_proba = None
    classes = getattr(model, "classes_", None)

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(X_test)

        if classes is None:
            classes = np.unique(y_test)

        # Ambil probabilitas kelas churn = 1
        if 1 in classes:
            churn_index = list(classes).index(1)
            y_proba = probabilities[:, churn_index]

except Exception as e:
    st.error(f"Evaluasi gagal dijalankan: {e}")
    st.stop()


# =========================================================
# PERHITUNGAN METRIK
# =========================================================
accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test,
    y_pred,
    pos_label=1,
    zero_division=0
)

recall = recall_score(
    y_test,
    y_pred,
    pos_label=1,
    zero_division=0
)

f1 = f1_score(
    y_test,
    y_pred,
    pos_label=1,
    zero_division=0
)

if y_proba is not None and pd.Series(y_test).nunique() == 2:
    roc_auc = roc_auc_score(y_test, y_proba)
else:
    roc_auc = np.nan


# =========================================================
# SIMPAN HASIL EVALUASI
# =========================================================
evaluation_results = {
    "accuracy": accuracy,
    "precision": precision,
    "recall": recall,
    "f1_score": f1,
    "roc_auc": roc_auc,
    "y_true": np.asarray(y_test),
    "y_pred": np.asarray(y_pred),
    "y_proba": y_proba
}

st.session_state["evaluation_results"] = evaluation_results


# =========================================================
# METRIK EVALUASI
# =========================================================
st.subheader("Hasil Evaluasi Model")

c1, c2, c3, c4, c5 = st.columns(5)

with c1:
    st.metric("Accuracy", f"{accuracy:.4f}")

with c2:
    st.metric("Precision", f"{precision:.4f}")

with c3:
    st.metric("Recall", f"{recall:.4f}")

with c4:
    st.metric("F1-Score", f"{f1:.4f}")

with c5:
    if not np.isnan(roc_auc):
        st.metric("ROC-AUC", f"{roc_auc:.4f}")
    else:
        st.metric("ROC-AUC", "N/A")

st.caption(
    "Nilai metrik berada pada rentang 0–1. Nilai yang lebih tinggi "
    "umumnya menunjukkan performa yang lebih baik, tetapi interpretasinya "
    "perlu mempertimbangkan tujuan prediksi churn."
)

st.divider()


# =========================================================
# CONFUSION MATRIX
# =========================================================
st.subheader("Confusion Matrix")

cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

cm_df = pd.DataFrame(
    cm,
    index=["Aktual: Tidak Churn", "Aktual: Churn"],
    columns=["Prediksi: Tidak Churn", "Prediksi: Churn"]
)

fig_cm = px.imshow(
    cm,
    text_auto=True,
    x=["Prediksi Tidak Churn", "Prediksi Churn"],
    y=["Aktual Tidak Churn", "Aktual Churn"],
    labels={
        "x": "Hasil Prediksi",
        "y": "Kondisi Aktual",
        "color": "Jumlah Data"
    },
    aspect="auto",
    title="Confusion Matrix Model XGBoost"
)

fig_cm.update_layout(
    height=430,
    xaxis_side="bottom"
)

st.plotly_chart(fig_cm, use_container_width=True)

tn, fp, fn, tp = cm.ravel()

m1, m2, m3, m4 = st.columns(4)

with m1:
    st.metric("True Negative (TN)", f"{tn:,}")

with m2:
    st.metric("False Positive (FP)", f"{fp:,}")

with m3:
    st.metric("False Negative (FN)", f"{fn:,}")

with m4:
    st.metric("True Positive (TP)", f"{tp:,}")

with st.expander("Penjelasan Confusion Matrix"):
    st.markdown(
        f"""
        - **True Negative (TN): {tn}** — pelanggan tidak churn dan
          diprediksi tidak churn.
        - **False Positive (FP): {fp}** — pelanggan tidak churn tetapi
          diprediksi churn.
        - **False Negative (FN): {fn}** — pelanggan churn tetapi
          diprediksi tidak churn.
        - **True Positive (TP): {tp}** — pelanggan churn dan
          diprediksi churn.
        """
    )

    st.info(
        "Dalam konteks retensi pelanggan, False Negative perlu diperhatikan "
        "karena pelanggan yang sebenarnya churn berisiko tidak terdeteksi "
        "oleh sistem."
    )

st.divider()


# =========================================================
# ROC CURVE
# =========================================================
st.subheader("ROC Curve")

if y_proba is not None and pd.Series(y_test).nunique() == 2:
    fpr, tpr, thresholds = roc_curve(y_test, y_proba)

    fig_roc = go.Figure()

    fig_roc.add_trace(
        go.Scatter(
            x=fpr,
            y=tpr,
            mode="lines",
            name=f"XGBoost (AUC = {roc_auc:.4f})"
        )
    )

    fig_roc.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Baseline",
            line=dict(dash="dash")
        )
    )

    fig_roc.update_layout(
        title="Receiver Operating Characteristic (ROC)",
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate",
        height=450,
        xaxis=dict(range=[0, 1]),
        yaxis=dict(range=[0, 1])
    )

    st.plotly_chart(fig_roc, use_container_width=True)

    st.write(
        f"**ROC-AUC = {roc_auc:.4f}.** Metrik ini mengukur kemampuan "
        "model membedakan pelanggan churn dan tidak churn pada berbagai "
        "ambang keputusan."
    )
else:
    st.info(
        "ROC Curve tidak dapat ditampilkan karena probabilitas kelas "
        "atau variasi kelas aktual tidak tersedia."
    )

st.divider()


# =========================================================
# CLASSIFICATION REPORT
# =========================================================
st.subheader("Classification Report")

report = classification_report(
    y_test,
    y_pred,
    labels=[0, 1],
    target_names=["Tidak Churn", "Churn"],
    output_dict=True,
    zero_division=0
)

report_df = pd.DataFrame(report).transpose()

st.dataframe(
    report_df.round(4),
    use_container_width=True
)

report_csv = report_df.to_csv().encode("utf-8")

st.download_button(
    label="⬇️ Unduh Classification Report (CSV)",
    data=report_csv,
    file_name="classification_report.csv",
    mime="text/csv"
)

st.divider()


# =========================================================
# RINGKASAN EVALUASI
# =========================================================
st.subheader("Ringkasan Evaluasi")

if recall < 0.70:
    st.warning(
        "Recall kelas churn masih perlu diperhatikan. "
        "Sebagian pelanggan yang benar-benar churn mungkin belum terdeteksi."
    )
else:
    st.success(
        "Recall kelas churn mencapai "
        f"{recall:.2%}. Tetap periksa metrik lain dan distribusi kelas "
        "sebelum menyimpulkan kualitas model."
    )

if precision < 0.70:
    st.warning(
        "Precision kelas churn masih perlu diperhatikan. "
        "Sebagian pelanggan yang diprediksi churn mungkin sebenarnya tidak churn."
    )

summary_df = pd.DataFrame({
    "Metrik": [
        "Accuracy",
        "Precision",
        "Recall",
        "F1-Score",
        "ROC-AUC"
    ],
    "Nilai": [
        accuracy,
        precision,
        recall,
        f1,
        roc_auc
    ]
})

st.download_button(
    label="⬇️ Unduh Ringkasan Evaluasi (CSV)",
    data=summary_df.to_csv(index=False).encode("utf-8"),
    file_name="evaluation_summary.csv",
    mime="text/csv"
)

st.caption(
    "Catatan: batas 0,70 di atas hanya digunakan sebagai penanda awal "
    "untuk pemeriksaan, bukan standar universal kualitas model."
)
