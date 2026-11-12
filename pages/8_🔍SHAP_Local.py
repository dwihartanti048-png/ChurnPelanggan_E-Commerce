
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
    page_title="SHAP Local - Customer Churn",
    page_icon="🔎",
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
        <h1>🔎 SHAP Local Explanation</h1>
        <p>
            Menjelaskan faktor yang memengaruhi prediksi churn
            pada setiap pelanggan secara individual.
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
        "Silakan jalankan Train-Test Split dan Training terlebih dahulu."
    )
    st.stop()


model = st.session_state["final_model"]
X_test = st.session_state["X_test"]

if X_test.empty:
    st.error("Data testing kosong.")
    st.stop()

if not hasattr(model, "named_steps"):
    st.error("Model tidak berbentuk pipeline.")
    st.stop()

if "preprocessor" not in model.named_steps or "xgb" not in model.named_steps:
    st.error(
        "Pipeline harus memiliki langkah bernama 'preprocessor' dan 'xgb'."
    )
    st.stop()

preprocessor = model.named_steps["preprocessor"]
xgb_model = model.named_steps["xgb"]


# =========================================================
# PILIH PELANGGAN
# =========================================================
st.subheader("1. Pilih Pelanggan")

st.write(
    "Pilih salah satu baris dari data testing untuk melihat "
    "penjelasan prediksi model."
)

# Gunakan posisi baris agar tetap berfungsi meskipun indeks
# DataFrame bukan angka berurutan.
row_options = list(range(len(X_test)))

selected_position = st.selectbox(
    "Pilih nomor data pelanggan",
    options=row_options,
    format_func=lambda i: f"Pelanggan testing #{i + 1}"
)

X_customer = X_test.iloc[[selected_position]].copy()

# Tampilkan fitur asli yang dimiliki pelanggan
with st.expander("Lihat data pelanggan terpilih"):
    st.dataframe(
        X_customer.reset_index(drop=True),
        use_container_width=True
    )


# =========================================================
# PREDIKSI PELANGGAN
# =========================================================
try:
    prediction = int(model.predict(X_customer)[0])

    probabilities = model.predict_proba(X_customer)[0]
    classes = list(model.classes_)

    if 1 in classes:
        churn_index = classes.index(1)
        churn_probability = float(probabilities[churn_index])
    else:
        churn_probability = None

except Exception as e:
    st.error(f"Gagal melakukan prediksi: {e}")
    st.stop()


# =========================================================
# TAMPILKAN HASIL PREDIKSI
# =========================================================
st.divider()
st.subheader("2. Hasil Prediksi Pelanggan")

col1, col2 = st.columns(2)

with col1:
    if prediction == 1:
        st.error("Hasil Prediksi: CHURN")
        st.write(
            "Model memprediksi pelanggan ini termasuk kelas churn."
        )
    else:
        st.success("Hasil Prediksi: TIDAK CHURN")
        st.write(
            "Model memprediksi pelanggan ini termasuk kelas tidak churn."
        )

with col2:
    if churn_probability is not None:
        st.metric(
            "Probabilitas Churn",
            f"{churn_probability:.2%}"
        )
        st.progress(churn_probability)
    else:
        st.info(
            "Probabilitas untuk kelas churn tidak tersedia "
            "karena kelas 1 tidak ditemukan."
        )

st.caption(
    "Probabilitas merupakan keluaran model, bukan kepastian bahwa "
    "pelanggan akan atau tidak akan churn."
)


# =========================================================
# NILAI AKTUAL (JIKA TERSEDIA)
# =========================================================
if "y_test" in st.session_state:
    y_test = st.session_state["y_test"]
    actual_value = int(y_test.iloc[selected_position])

    actual_label = (
        "CHURN" if actual_value == 1 else "TIDAK CHURN"
    )

    st.write(f"**Kondisi aktual:** {actual_label}")

    if actual_value == prediction:
        st.success("Prediksi model sesuai dengan label aktual.")
    else:
        st.warning("Prediksi model berbeda dari label aktual.")


# =========================================================
# HITUNG SHAP UNTUK SATU PELANGGAN
# =========================================================
st.divider()
st.subheader("3. Penjelasan SHAP Lokal")

try:
    with st.spinner("Menghitung kontribusi fitur pelanggan..."):

        transformed = preprocessor.transform(X_customer)

        if hasattr(transformed, "toarray"):
            transformed = transformed.toarray()

        try:
            feature_names = list(
                preprocessor.get_feature_names_out()
            )
        except Exception:
            feature_names = [
                f"Feature_{i + 1}"
                for i in range(transformed.shape[1])
            ]

        X_customer_transformed = pd.DataFrame(
            transformed,
            columns=feature_names
        )

        explainer = shap.TreeExplainer(xgb_model)
        shap_result = explainer(X_customer_transformed)

        values = np.asarray(shap_result.values)
        base_values = np.asarray(shap_result.base_values)

        # Mendukung keluaran SHAP dengan atau tanpa dimensi kelas.
        if values.ndim == 3:
            if values.shape[-1] == 2:
                class_index = list(xgb_model.classes_).index(1)
            else:
                class_index = 0

            values = values[:, :, class_index]

            if base_values.ndim == 2:
                base_values = base_values[:, class_index]

        local_values = values[0]
        local_base_value = float(base_values.reshape(-1)[0])

        local_explanation = shap.Explanation(
            values=local_values,
            base_values=local_base_value,
            data=X_customer_transformed.iloc[0].to_numpy(),
            feature_names=feature_names
        )

except Exception as e:
    st.error(f"Gagal menghitung nilai SHAP: {e}")
    st.stop()


# =========================================================
# WATERFALL PLOT
# =========================================================
st.markdown("### SHAP Waterfall Plot")

st.write(
    "Grafik berikut menunjukkan bagaimana kontribusi setiap fitur "
    "menggeser keluaran model dari nilai dasar menuju keluaran "
    "untuk pelanggan yang dipilih."
)

fig_waterfall = plt.figure(figsize=(11, 7))

shap.plots.waterfall(
    local_explanation,
    max_display=min(15, len(feature_names)),
    show=False
)

fig_waterfall = plt.gcf()
fig_waterfall.tight_layout()

st.pyplot(fig_waterfall)
plt.close(fig_waterfall)

st.caption(
    "Pada model XGBoost klasifikasi biner, TreeExplainer umumnya "
    "menjelaskan keluaran raw model (log-odds), bukan langsung "
    "probabilitas churn. Grafik ini menjelaskan kontribusi terhadap "
    "keluaran model tersebut."
)


# =========================================================
# TABEL KONTRIBUSI SHAP
# =========================================================
st.divider()
st.subheader("4. Kontribusi Setiap Fitur")

contribution_df = pd.DataFrame({
    "Fitur": feature_names,
    "Nilai Fitur Setelah Preprocessing":
        X_customer_transformed.iloc[0].to_numpy(),
    "Nilai SHAP": local_values,
    "Absolut SHAP": np.abs(local_values)
})

contribution_df["Arah Kontribusi"] = np.where(
    contribution_df["Nilai SHAP"] > 0,
    "Mendorong keluaran model naik",
    np.where(
        contribution_df["Nilai SHAP"] < 0,
        "Mendorong keluaran model turun",
        "Tidak menggeser keluaran model"
    )
)

contribution_df = contribution_df.sort_values(
    "Absolut SHAP",
    ascending=False
).reset_index(drop=True)

st.dataframe(
    contribution_df.round(6),
    use_container_width=True
)

st.download_button(
    label="⬇️ Unduh Kontribusi SHAP Lokal",
    data=contribution_df.to_csv(index=False).encode("utf-8"),
    file_name=f"shap_local_customer_{selected_position + 1}.csv",
    mime="text/csv"
)


# =========================================================
# FITUR PALING BERPENGARUH
# =========================================================
st.divider()
st.subheader("5. Faktor yang Paling Berpengaruh")

top_features = contribution_df.head(5)

for i, row in enumerate(top_features.itertuples(index=False), start=1):
    st.markdown(
        f"**{i}. {row[0]}** — "
        f"Nilai SHAP: `{row[2]:.6f}`  \n"
        f"{row[4]}"
    )

st.info(
    "Fitur dengan nilai absolut SHAP terbesar merupakan fitur yang "
    "paling banyak berkontribusi terhadap keluaran model untuk pelanggan "
    "ini. Kontribusi SHAP tidak membuktikan hubungan sebab-akibat."
)


# =========================================================
# CATATAN
# =========================================================
with st.expander("Catatan Interpretasi"):
    st.markdown(
        """
        - SHAP Local menjelaskan satu pelanggan pada satu waktu.
        - Nilai SHAP positif mendorong keluaran model ke arah nilai
          yang lebih tinggi; nilai negatif mendorongnya ke arah lebih rendah.
        - Karena grafik menggunakan keluaran raw XGBoost, arah tersebut
          merujuk pada log-odds kelas churn, bukan perubahan langsung
          dalam persentase probabilitas.
        - Fitur kategorikal yang diubah dengan OrdinalEncoder ditampilkan
          sebagai nilai hasil encoding.
        - Hasil ini dapat menjadi bahan pertimbangan strategi retensi,
          tetapi keputusan tindakan sebaiknya mempertimbangkan konteks bisnis.
        """
    )
