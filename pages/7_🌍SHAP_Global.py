
import streamlit as st
import pandas as pd
import numpy as np
import shap
import matplotlib.pyplot as plt

from pathlib import Path


# =========================================================
# KONFIGURASI HALAMAN
# =========================================================
st.set_page_config(
    page_title="SHAP Global - Customer Churn",
    page_icon="🌍",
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
        <h1>🌍 SHAP Global Explanation</h1>
        <p>
            Memahami fitur yang paling berpengaruh terhadap prediksi
            customer churn menggunakan SHAP.
        </p>
    </div>
    """,
    unsafe_allow_html=True
)

st.write("")


# =========================================================
# VALIDASI SESSION STATE
# =========================================================
required_keys = ["final_model", "X_test"]

missing_keys = [
    key for key in required_keys
    if key not in st.session_state
]

if missing_keys:
    st.warning(
        "Model atau data testing belum tersedia. "
        "Silakan jalankan proses Train-Test Split dan Training terlebih dahulu."
    )
    st.stop()


model = st.session_state["final_model"]
X_test = st.session_state["X_test"]


# =========================================================
# AMBIL KOMPONEN PIPELINE
# =========================================================
if not hasattr(model, "named_steps"):
    st.error(
        "Model bukan pipeline yang diharapkan. "
        "Pastikan Training.py menyimpan pipeline preprocessing dan XGBoost."
    )
    st.stop()

if "preprocessor" not in model.named_steps or "xgb" not in model.named_steps:
    st.error(
        "Pipeline harus memiliki langkah bernama 'preprocessor' dan 'xgb'. "
        "Periksa kembali kode Hyperparameter Tuning dan Training."
    )
    st.stop()

preprocessor = model.named_steps["preprocessor"]
xgb_model = model.named_steps["xgb"]


# =========================================================
# PENGATURAN ANALISIS
# =========================================================
st.subheader("Pengaturan Analisis SHAP")

max_samples = min(1000, len(X_test))

sample_size = st.slider(
    "Jumlah data testing untuk dianalisis",
    min_value=1,
    max_value=max_samples,
    value=max_samples
)

st.caption(
    "SHAP dihitung pada sampel data testing. "
    "Semakin besar jumlah sampel, semakin lama proses analisis."
)


# =========================================================
# HITUNG SHAP VALUES
# =========================================================
if st.button("🔍 Jalankan Analisis SHAP", type="primary"):

    try:
        with st.spinner("Menghitung nilai SHAP..."):

            # Ambil sampel dari data testing
            X_sample = X_test.sample(
                n=sample_size,
                random_state=42
            ) if sample_size < len(X_test) else X_test.copy()

            # Transformasi mengikuti preprocessing hasil training
            X_transformed = preprocessor.transform(X_sample)

            # Nama fitur setelah preprocessing
            try:
                feature_names = preprocessor.get_feature_names_out()
            except Exception:
                feature_names = [
                    f"Feature_{i + 1}"
                    for i in range(X_transformed.shape[1])
                ]

            # Konversi ke DataFrame agar nama fitur terbawa
            if hasattr(X_transformed, "toarray"):
                X_transformed = X_transformed.toarray()

            X_transformed_df = pd.DataFrame(
                X_transformed,
                columns=feature_names,
                index=X_sample.index
            )

            # TreeExplainer untuk model XGBoost
            explainer = shap.TreeExplainer(xgb_model)
            shap_explanation = explainer(X_transformed_df)

            # Untuk klasifikasi biner, beberapa versi SHAP
            # dapat menghasilkan dimensi tambahan untuk kelas.
            shap_values = shap_explanation.values

            if shap_values.ndim == 3:
                if shap_values.shape[-1] == 2:
                    # Ambil kontribusi kelas churn = 1
                    shap_values = shap_values[:, :, 1]
                else:
                    shap_values = shap_values[:, :, 0]

            shap_explanation_global = shap.Explanation(
                values=shap_values,
                base_values=shap_explanation.base_values,
                data=X_transformed_df.to_numpy(),
                feature_names=list(feature_names)
            )

            # Simpan untuk digunakan menu SHAP berikutnya
            st.session_state["shap_global_values"] = shap_values
            st.session_state["shap_global_explanation"] = (
                shap_explanation_global
            )
            st.session_state["shap_feature_names"] = list(feature_names)
            st.session_state["shap_X_sample"] = X_transformed_df
            st.session_state["shap_explainer"] = explainer

    except Exception as e:
        st.error(f"Analisis SHAP gagal dijalankan: {e}")
        st.stop()


# =========================================================
# TAMPILKAN HASIL SHAP
# =========================================================
if "shap_global_values" not in st.session_state:
    st.info(
        "Klik tombol **Jalankan Analisis SHAP** untuk menampilkan "
        "hasil interpretasi global."
    )
    st.stop()


shap_values = st.session_state["shap_global_values"]
shap_explanation = st.session_state["shap_global_explanation"]
X_transformed_df = st.session_state["shap_X_sample"]
feature_names = st.session_state["shap_feature_names"]


# =========================================================
# FEATURE IMPORTANCE BERDASARKAN SHAP
# =========================================================
st.divider()
st.subheader("1. Global Feature Importance")

mean_abs_shap = np.abs(shap_values).mean(axis=0)

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Mean Absolute SHAP": mean_abs_shap
}).sort_values(
    by="Mean Absolute SHAP",
    ascending=False
).reset_index(drop=True)

importance_df.index = importance_df.index + 1
importance_df.index.name = "Rank"

top_n = min(15, len(importance_df))

fig_importance, ax = plt.subplots(figsize=(10, 6))

plot_df = importance_df.head(top_n).sort_values(
    "Mean Absolute SHAP",
    ascending=True
)

ax.barh(
    plot_df["Feature"],
    plot_df["Mean Absolute SHAP"]
)

ax.set_title("Top Features berdasarkan Mean Absolute SHAP")
ax.set_xlabel("Mean Absolute SHAP Value")
ax.set_ylabel("Fitur")
fig_importance.tight_layout()

st.pyplot(fig_importance)
plt.close(fig_importance)

st.markdown(
    """
    **Interpretasi:** semakin besar nilai rata-rata absolut SHAP,
    semakin besar kontribusi suatu fitur terhadap keluaran model
    pada data yang dianalisis. Nilai ini menunjukkan besarnya pengaruh,
    bukan apakah pengaruhnya meningkatkan atau menurunkan prediksi churn.
    """
)

st.dataframe(
    importance_df.reset_index().round(6),
    use_container_width=True
)

st.download_button(
    label="⬇️ Unduh SHAP Feature Importance",
    data=importance_df.reset_index().to_csv(index=False).encode("utf-8"),
    file_name="shap_global_feature_importance.csv",
    mime="text/csv"
)


# =========================================================
# SHAP SUMMARY / BEESWARM PLOT
# =========================================================
st.divider()
st.subheader("2. SHAP Summary Plot")

st.markdown(
    """
    Summary plot menunjukkan distribusi kontribusi SHAP setiap fitur
    pada seluruh sampel. Posisi titik menunjukkan nilai SHAP, sedangkan
    warna menunjukkan nilai fitur yang relatif rendah atau tinggi.
    """
)

fig_summary, ax = plt.subplots(figsize=(11, 7))

shap.plots.beeswarm(
    shap_explanation,
    max_display=min(15, len(feature_names)),
    show=False
)

fig_summary = plt.gcf()
fig_summary.tight_layout()

st.pyplot(fig_summary)
plt.close(fig_summary)


# =========================================================
# INTERPRETASI FITUR TERATAS
# =========================================================
st.divider()
st.subheader("3. Ringkasan Fitur Paling Berpengaruh")

top_features = importance_df.head(5)

for rank, row in enumerate(
    top_features.itertuples(index=False),
    start=1
):
    st.markdown(
        f"**{rank}. {row.Feature}** — "
        f"Mean Absolute SHAP: `{row[1]:.6f}`"
    )

st.info(
    "Daftar di atas menunjukkan fitur dengan kontribusi terbesar "
    "menurut model pada sampel yang dianalisis. Untuk mengetahui bagaimana "
    "nilai fitur berkaitan dengan kenaikan atau penurunan prediksi churn, "
    "periksa posisi dan warna pada SHAP Summary Plot serta analisis SHAP Local."
)


# =========================================================
# CATATAN METODOLOGIS
# =========================================================
with st.expander("Catatan Metodologis"):
    st.markdown(
        """
        - Analisis menggunakan model XGBoost yang sudah dilatih.
        - Data yang dianalisis berasal dari data testing.
        - Preprocessing menggunakan objek preprocessing yang tersimpan
          pada pipeline hasil training.
        - Mean Absolute SHAP digunakan untuk mengurutkan kepentingan fitur
          secara global.
        - SHAP menjelaskan kontribusi fitur terhadap keluaran model,
          bukan membuktikan hubungan sebab-akibat.
        - Jika fitur kategorikal diubah dengan OrdinalEncoder, nilai pada
          plot merupakan kode hasil encoding, bukan kategori aslinya.
        """
    )
