
import streamlit as st
import pandas as pd

# ==========================================================
# UPLOAD DATASET
# ==========================================================

st.markdown("## 📤 Upload Dataset")

uploaded_file = st.file_uploader(
    "Pilih file dataset Customer Churn",
    type=["csv"]
)

# ==========================================================
# READ DATASET
# ==========================================================

if uploaded_file is not None:

    try:
        # Membaca CSV dengan delimiter titik koma
        df = pd.read_csv(uploaded_file, sep=";")

        # Membersihkan spasi pada nama kolom
        df.columns = df.columns.str.strip()

        st.success("Dataset berhasil diunggah.")

        # Informasi dataset
        col1, col2 = st.columns(2)

        with col1:
            st.metric("Jumlah Data", f"{df.shape[0]:,}")

        with col2:
            st.metric("Jumlah Kolom", df.shape[1])

        # Preview dataset
        st.markdown("### Preview Dataset")

        st.dataframe(
            df.head(10),
            use_container_width=True,
            hide_index=True
        )

        # Simpan dataset
        st.session_state["dataset"] = df

    except Exception as e:
        st.error(f"Dataset gagal dibaca: {e}")

else:
    st.info("Silakan upload dataset Customer Churn dalam format CSV.")
