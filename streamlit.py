# ==================================================
# 1. IMPORT LIBRARY
# ==================================================
import pickle
from datetime import date, time
from pathlib import Path

import altair as alt
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn import preprocessing
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    silhouette_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
# ==================================================
# 2. KONFIGURASI HALAMAN
# ==================================================
st.set_page_config(
    page_title="Wholesale Customer Analysis",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ==================================================
# 2B. STYLE / TAMPILAN (CSS KUSTOM)
# ==================================================
st.markdown(
    """
    <style>
    :root {
        --navy: #1E293B;
        --muted: #64748B;
        --border: #E2E8F0;
        --sidebar-bg: #E6EEFB;
        --nav-active: #C9DAF8;
    }

    /* Area utama */
    .block-container {
        padding-top: 3.5rem;
        max-width: 1200px;
    }

    /* Judul halaman */
    .stApp h1 {
        font-size: 3.2rem;
        font-weight: 800;
        color: var(--navy);
        letter-spacing: -0.5px;
    }
    .stApp h2, .stApp h3 {
        color: var(--navy);
        font-weight: 700;
    }
    [data-testid="stCaptionContainer"] {
        font-size: 1.05rem;
        color: var(--muted);
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background-color: var(--sidebar-bg);
        border-right: 1px solid #D5E0F5;
    }
    [data-testid="stSidebarNavSeparator"] {
        display: none;
    }
    [data-testid="stNavSectionHeader"] {
        color: var(--navy);
        font-size: 1.05rem;
        margin-top: 0.8rem;
    }
    [data-testid="stSidebarNavLink"] {
        border-radius: 10px;
        padding: 0.45rem 0.75rem;
        color: var(--navy);
    }
    [data-testid="stSidebarNavLink"][aria-current="page"] {
        background-color: var(--nav-active);
        font-weight: 600;
    }
    [data-testid="stSidebar"] hr {
        border-color: #C5D3EE;
    }
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
        font-size: 0.95rem;
        line-height: 1.7;
    }

    /* Kartu metrik */
    [data-testid="stMetric"] {
        background-color: #FFFFFF;
        border: 1px solid var(--border);
        border-radius: 18px;
        padding: 1.2rem 1.5rem;
        box-shadow: 0 1px 4px rgba(15, 23, 42, 0.05);
    }
    [data-testid="stMetricLabel"] {
        color: var(--navy);
        font-size: 1.05rem;
    }
    [data-testid="stMetricValue"] {
        color: var(--navy);
        font-size: 2.6rem;
        font-weight: 500;
    }

    /* Kartu alur pengerjaan */
    .step-card {
        background-color: #FFFFFF;
        border: 1px solid var(--border);
        border-radius: 18px;
        padding: 1.4rem 1.5rem;
        min-height: 190px;
        box-shadow: 0 1px 4px rgba(15, 23, 42, 0.05);
    }
    .step-card h4 {
        margin: 0 0 0.9rem 0;
        font-size: 1.1rem;
        font-weight: 700;
        color: var(--navy);
    }
    .step-card p {
        margin: 0;
        font-size: 1.05rem;
        line-height: 1.6;
        color: var(--navy);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def kartu_langkah(judul, isi):
    """Menampilkan kartu langkah bergaya card (dipakai di Beranda)."""
    st.markdown(
        f"""
        <div class="step-card">
            <h4>{judul}</h4>
            <p>{isi}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
# ==================================================
# 3. MEMBACA DATASET
# ==================================================
NAMA_FILE = "Wholesale customers data.csv"
FITUR_KLASIFIKASI = [
    "Region",
    "Fresh",
    "Milk",
    "Grocery",
    "Frozen",
    "Detergents_Paper",
    "Delicassen",
]
FITUR_PENGELUARAN = [
    "Fresh",
    "Milk",
    "Grocery",
    "Frozen",
    "Detergents_Paper",
    "Delicassen",
]
LABEL_CHANNEL = {1: "Horeca", 2: "Retail"}
LABEL_REGION = {
    1: "1 - Lisbon",
    2: "2 - Oporto",
    3: "3 - Wilayah Lainnya (Other Region)",
}


@st.cache_data
def load_data(file):
    return pd.read_csv(file)


def load_default_data():
    file_path = Path(__file__).parent / NAMA_FILE

    if not file_path.exists():
        return None

    return load_data(file_path)


df = load_default_data()


# ==================================================
# 4. FUNGSI PELATIHAN MODEL MACHINE LEARNING (CACHE)
# ==================================================
@st.cache_resource
def latih_model_klasifikasi(data: pd.DataFrame, jenis_model: str):
    """Melatih model klasifikasi Channel (Horeca vs Retail) dengan split 70:30."""
    X = data[FITUR_KLASIFIKASI]
    y = data["Channel"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    if jenis_model == "svm":
        model = make_pipeline(
            StandardScaler(),
            SVC(kernel="linear", probability=True, random_state=42),
        )
    elif jenis_model == "dt":
        model = DecisionTreeClassifier(criterion="entropy", random_state=42)
    elif jenis_model == "rf":
        model = RandomForestClassifier(n_estimators=40, random_state=42)
    elif jenis_model == "nb":
        model = GaussianNB()
    else:
        raise ValueError(f"Jenis model tidak dikenali: {jenis_model}")

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
    rec = recall_score(y_test, y_pred, average="weighted", zero_division=0)
    report_dict = classification_report(
        y_test,
        y_pred,
        target_names=["Horeca (1)", "Retail (2)"],
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_test, y_pred, labels=[1, 2])

    return {
        "model": model,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "y_pred": y_pred,
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "report_df": pd.DataFrame(report_dict).transpose(),
        "cm": cm,
    }


@st.cache_resource
def latih_model_kmeans(data: pd.DataFrame, n_clusters: int):
    """Melatih model K-Means Clustering sesuai alur Bab 6 buku referensi."""
    X = data[FITUR_PENGELUARAN].copy()
    X_train, X_test = train_test_split(X, test_size=0.3, random_state=0)

    X_train_norm = preprocessing.normalize(X_train)
    X_test_norm = preprocessing.normalize(X_test)

    kmeans = KMeans(n_clusters=n_clusters, random_state=0, n_init="auto")
    kmeans.fit(X_train_norm)

    sil_score = silhouette_score(X_train_norm, kmeans.labels_, metric="euclidean")

    # Evaluasi rentang K = 2 sampai 7 untuk menentukan klaster optimal
    rentang_k = list(range(2, 8))
    daftar_skor = []
    for k in rentang_k:
        km_temp = KMeans(n_clusters=k, random_state=0, n_init="auto").fit(X_train_norm)
        daftar_skor.append(
            silhouette_score(X_train_norm, km_temp.labels_, metric="euclidean")
        )

    df_eval_k = pd.DataFrame(
        {"Jumlah Klaster (K)": rentang_k, "Silhouette Score": daftar_skor}
    )

    df_train_cluster = X_train.copy()
    df_train_cluster["Cluster"] = kmeans.labels_.astype(str)
    df_train_cluster["Total_Pengeluaran"] = df_train_cluster[FITUR_PENGELUARAN].sum(
        axis=1
    )

    return {
        "model": kmeans,
        "X_train": X_train,
        "X_test": X_test,
        "X_train_norm": X_train_norm,
        "X_test_norm": X_test_norm,
        "silhouette": sil_score,
        "df_eval_k": df_eval_k,
        "df_train_cluster": df_train_cluster,
    }


def simpan_dan_tombol_unduh_pickle(model_obj, nama_file_pkl: str, label_tombol: str):
    """Menyimpan model ke file .pkl di folder proyek dan menyediakan tombol unduh."""
    model_bytes = pickle.dumps(model_obj)
    target_path = Path(__file__).parent / nama_file_pkl
    try:
        with open(target_path, "wb") as f:
            f.write(model_bytes)
    except OSError:
        pass

    st.download_button(
        label=label_tombol,
        data=model_bytes,
        file_name=nama_file_pkl,
        mime="application/octet-stream",
    )


def render_form_prediksi_channel(model, kunci_form: str):
    """Menampilkan form prediksi tipe pelanggan (Horeca / Retail) dengan default rata-rata dataset."""
    st.subheader("Prediksi Tipe Pelanggan (Channel)")
    st.write(
        "Masukkan wilayah (`Region`) dan nilai pengeluaran pelanggan pada 6 kategori produk. "
        "Nilai awal pada form menggunakan **rata-rata dataset** sebagai contoh."
    )

    with st.form(key=kunci_form):
        region = st.selectbox(
            "Pilih Wilayah (Region):",
            options=[1, 2, 3],
            index=2,
            format_func=lambda r: LABEL_REGION[r],
        )

        col1, col2, col3 = st.columns(3)
        with col1:
            fresh = st.number_input(
                "Fresh (Produk Segar)",
                min_value=0.0,
                value=float(round(df["Fresh"].mean(), 2)),
                step=100.0,
            )
            milk = st.number_input(
                "Milk (Produk Susu)",
                min_value=0.0,
                value=float(round(df["Milk"].mean(), 2)),
                step=100.0,
            )

        with col2:
            grocery = st.number_input(
                "Grocery (Bahan Pokok)",
                min_value=0.0,
                value=float(round(df["Grocery"].mean(), 2)),
                step=100.0,
            )
            frozen = st.number_input(
                "Frozen (Produk Beku)",
                min_value=0.0,
                value=float(round(df["Frozen"].mean(), 2)),
                step=100.0,
            )

        with col3:
            detergents = st.number_input(
                "Detergents_Paper (Deterjen & Kertas)",
                min_value=0.0,
                value=float(round(df["Detergents_Paper"].mean(), 2)),
                step=100.0,
            )
            delicassen = st.number_input(
                "Delicassen (Produk Delicatessen)",
                min_value=0.0,
                value=float(round(df["Delicassen"].mean(), 2)),
                step=100.0,
            )

        submit = st.form_submit_button("Jalankan Prediksi")

    if submit:
        data_input = pd.DataFrame(
            [
                {
                    "Region": int(region),
                    "Fresh": fresh,
                    "Milk": milk,
                    "Grocery": grocery,
                    "Frozen": frozen,
                    "Detergents_Paper": detergents,
                    "Delicassen": delicassen,
                }
            ]
        )

        hasil_pred = int(model.predict(data_input)[0])
        nama_channel = LABEL_CHANNEL.get(hasil_pred, str(hasil_pred))

        st.success(
            f"Hasil Prediksi Tipe Pelanggan: **{nama_channel}** (Channel = {hasil_pred})"
        )

        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(data_input)[0]
            kelas = list(model.classes_)
            c1, c2 = st.columns(2)
            for idx, k in enumerate(kelas):
                target_col = c1 if idx == 0 else c2
                with target_col:
                    st.metric(
                        f"Probabilitas {LABEL_CHANNEL.get(int(k), k)}",
                        f"{proba[idx] * 100:.2f}%",
                    )

        st.write("Ringkasan Data Input:")
        st.dataframe(data_input, use_container_width=True)


# ==================================================
# 5. BERANDA
# ==================================================
def halaman_beranda():
    st.title("Wholesale Customer Analysis")
    st.caption("Implementasi Machine Learning berbasis web dengan Streamlit")

    st.write(
        """
        Aplikasi ini merupakan implementasi framework
        **Streamlit** menggunakan *Wholesale Customer Dataset*.
        Dataset ini berisi informasi pengeluaran pelanggan
        grosir pada beberapa kategori produk, mulai dari produk
        segar, susu, hingga deterjen dan kertas, serta klasifikasi
        dan segmentasi pelanggan menggunakan algoritma **Machine Learning**.
        """
    )

    if df is not None:
        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric("Jumlah Data", f"{len(df):,}")

        with col2:
            st.metric("Jumlah Atribut", len(df.columns))

        with col3:
            st.metric("Data Kosong", int(df.isnull().sum().sum()))

        with col4:
            st.metric("Data Duplikat", int(df.duplicated().sum()))

        st.divider()

        st.header("Alur pengerjaan")

        k1, k2, k3, k4 = st.columns(4)

        with k1:
            kartu_langkah(
                "1. Dataset",
                f"Karakteristik data: {len(df):,} baris, "
                f"{len(df.columns)} kolom, pengeluaran pelanggan grosir.",
            )

        with k2:
            kartu_langkah(
                "2. Elemen & Data",
                "Elemen teks, tabel, dataframe, dan data editor "
                "untuk menampilkan data.",
            )

        with k3:
            kartu_langkah(
                "3. Visualisasi",
                "Grafik Plotly, Matplotlib, dan Altair untuk "
                "mengeksplorasi pengeluaran pelanggan.",
            )

        with k4:
            kartu_langkah(
                "4. Machine Learning",
                "Klasifikasi (SVM, Decision Tree, Random Forest, Naive Bayes) "
                "dan Clustering (K-Means).",
            )

        st.divider()

        st.subheader("Preview Dataset")
        st.dataframe(df.head(10), use_container_width=True)

    else:
        st.error(
            f"File {NAMA_FILE} tidak ditemukan. "
            "Letakkan file CSV di folder yang sama dengan streamlit.py."
        )


# ==================================================
# 6. DASAR DAN ELEMEN TEKS
# ==================================================
def halaman_dasar_teks():
    st.title("Dasar dan Elemen Teks Streamlit")

    st.header("Contoh Penggunaan Elemen Teks")

    st.text("Ini merupakan contoh st.text()")

    st.markdown(
        """
        **Wholesale Customer Dataset** digunakan untuk
        menganalisis pola pengeluaran pelanggan grosir.
        """
    )

    st.caption("Contoh penggunaan caption pada Streamlit.")

    st.code(
        """
        import streamlit as st

        st.title("Judul Aplikasi")
        st.header("Subjudul")
        st.write("Hello Streamlit")
        """
    )

    st.subheader("Rumus Rata-rata Pengeluaran")

    st.latex(r"\bar{x} = \frac{1}{n}\sum_{i=1}^{n}x_i")

    st.success("Contoh pesan berhasil ditampilkan.")

    st.info("Informasi mengenai penggunaan Streamlit.")

    st.warning("Perhatikan kualitas dan kelengkapan dataset.")

    st.error("Contoh pesan kesalahan.")


# ==================================================
# 7. MENAMPILKAN DATA
# ==================================================
def halaman_menampilkan_data():
    st.title("Menampilkan Wholesale Customer Dataset")

    if df is not None:
        st.subheader("Seluruh Dataset")
        st.dataframe(df, use_container_width=True)

        st.subheader("Menampilkan Tabel")
        st.table(df.head(10))

        st.subheader("Informasi Dataset")

        col1, col2 = st.columns(2)

        with col1:
            st.write("Jumlah Baris:", df.shape[0])
            st.write("Jumlah Kolom:", df.shape[1])

        with col2:
            st.write("Tipe Data:")
            st.write(df.dtypes.astype(str))

        st.subheader("Statistik Deskriptif")
        st.write(df.describe())

        st.subheader("Pemeriksaan Data Kosong")
        st.write(df.isnull().sum())

        st.subheader("Download Dataset")

        csv = df.to_csv(index=False).encode("utf-8")

        st.download_button(
            label="Download Dataset CSV",
            data=csv,
            file_name="wholesale_customer.csv",
            mime="text/csv",
        )

        st.subheader("Mengedit Data")

        edited_df = st.data_editor(df.head(20), use_container_width=True)

        st.write("Hasil Preview Data yang Diedit")
        st.dataframe(edited_df, use_container_width=True)

    else:
        st.error("Dataset tidak ditemukan.")


# ==================================================
# 8. MENAMPILKAN GRAFIK
# ==================================================
def halaman_grafik():
    st.title("Visualisasi Wholesale Customer Dataset")

    if df is not None:
        kolom = FITUR_PENGELUARAN

        atribut = st.selectbox("Pilih kategori pengeluaran:", kolom)

        st.subheader(f"Grafik Pengeluaran {atribut}")

        fig_bar = px.bar(
            df.head(30),
            x=df.head(30).index,
            y=atribut,
            title=f"Pengeluaran {atribut} pada 30 Data Pertama",
            labels={"index": "Data Pelanggan", atribut: "Jumlah Pengeluaran"},
        )

        st.plotly_chart(fig_bar, use_container_width=True)

        st.divider()

        st.subheader("Distribusi Pengeluaran")

        fig_hist = px.histogram(
            df,
            x=atribut,
            nbins=30,
            title=f"Distribusi Pengeluaran {atribut}",
        )

        st.plotly_chart(fig_hist, use_container_width=True)

        st.divider()

        st.subheader("Rata-rata Pengeluaran Setiap Kategori")

        rata_rata = df[kolom].mean().reset_index()
        rata_rata.columns = ["Kategori", "Rata-rata"]

        fig_avg = px.bar(
            rata_rata,
            x="Kategori",
            y="Rata-rata",
            title="Rata-rata Pengeluaran Pelanggan",
            color="Kategori",
        )

        st.plotly_chart(fig_avg, use_container_width=True)

        st.divider()

        st.subheader("Grafik Menggunakan Matplotlib")

        fig, ax = plt.subplots(figsize=(10, 5))

        ax.hist(df[atribut], bins=30)

        ax.set_title(f"Histogram {atribut}")
        ax.set_xlabel("Jumlah Pengeluaran")
        ax.set_ylabel("Frekuensi")

        st.pyplot(fig)
        plt.close(fig)

        st.divider()

        st.subheader("Grafik Menggunakan Altair")

        chart_data = df.head(50).reset_index()
        chart_data = chart_data.rename(columns={"index": "Pelanggan"})

        chart = (
            alt.Chart(chart_data)
            .mark_line()
            .encode(
                x="Pelanggan:Q",
                y=alt.Y(f"{atribut}:Q"),
                tooltip=["Pelanggan", atribut],
            )
            .properties(
                title=f"Grafik {atribut} Menggunakan Altair",
                height=350,
            )
        )

        st.altair_chart(chart, use_container_width=True)

    else:
        st.error("Dataset tidak ditemukan.")


# ==================================================
# 9. INPUT DAN INTERAKSI
# ==================================================
def halaman_input():
    st.title("Input dan Interaksi Streamlit")

    st.subheader("Button")

    if st.button("Klik Tombol"):
        st.success("Tombol berhasil ditekan!")

    st.divider()

    st.subheader("Checkbox")

    tampilkan = st.checkbox("Tampilkan Dataset")

    if tampilkan and df is not None:
        st.dataframe(df.head(10))

    st.divider()

    st.subheader("Radio Button")

    pilihan = st.radio(
        "Pilih kategori:", ["Fresh", "Milk", "Grocery", "Frozen"]
    )

    st.write("Kategori yang dipilih:", pilihan)

    st.divider()

    st.subheader("Selectbox")

    pilihan_select = st.selectbox(
        "Pilih atribut pengeluaran:", FITUR_PENGELUARAN
    )

    st.write("Pilihan:", pilihan_select)

    st.divider()

    st.subheader("Multiselect")

    pilihan_multi = st.multiselect(
        "Pilih beberapa kategori:",
        FITUR_PENGELUARAN,
        default=["Fresh", "Milk"],
    )

    st.write("Kategori yang dipilih:", pilihan_multi)

    st.divider()

    st.subheader("Slider")

    nilai = st.slider(
        "Pilih batas pengeluaran Fresh:",
        min_value=0,
        max_value=100000,
        value=20000,
        step=1000,
    )

    st.write("Batas pengeluaran:", nilai)

    if df is not None:
        hasil_filter = df[df["Fresh"] <= nilai]

        st.write(
            f"Jumlah pelanggan dengan Fresh maksimal {nilai:,}: "
            f"{len(hasil_filter)}"
        )

        st.dataframe(hasil_filter.head(20))

    st.divider()

    st.subheader("Text Input")

    nama = st.text_input("Masukkan nama:")

    if nama:
        st.write("Halo,", nama)

    st.divider()

    st.subheader("Number Input")

    umur = st.number_input(
        "Masukkan angka:", min_value=0, max_value=100, value=20
    )

    st.write("Angka yang dimasukkan:", umur)

    st.divider()

    st.subheader("Text Area")

    komentar = st.text_area("Masukkan komentar:")

    if komentar:
        st.write("Komentar:", komentar)

    st.divider()

    st.subheader("Date Input")

    tanggal = st.date_input("Pilih tanggal:", value=date.today())

    st.write("Tanggal:", tanggal)

    st.divider()

    st.subheader("Time Input")

    waktu = st.time_input("Pilih waktu:", value=time(12, 0))

    st.write("Waktu:", waktu)

    st.divider()

    st.subheader("Color Picker")

    warna = st.color_picker("Pilih warna:", "#00AEEF")

    st.write("Warna yang dipilih:", warna)

    st.markdown(
        f"""
        <div style="
            background-color:{warna};
            padding:30px;
            border-radius:10px;
            color:white;
            text-align:center;">
            Contoh Tampilan Warna
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.divider()

    st.subheader("Form Input")

    with st.form("form_pelanggan"):
        nama_pelanggan = st.text_input("Nama Pelanggan")

        kategori = st.selectbox("Kategori Pelanggan:", ["Horeca", "Retail"])

        submit = st.form_submit_button("Simpan")

        if submit:
            st.success("Data berhasil dikirim!")

            st.write("Nama:", nama_pelanggan)
            st.write("Kategori:", kategori)


# ==================================================
# 10. MEDIA
# ==================================================
def halaman_media():
    st.title("Penggunaan Media pada Streamlit")

    st.subheader("Upload Gambar")

    gambar = st.file_uploader(
        "Upload gambar:", type=["png", "jpg", "jpeg"]
    )

    if gambar is not None:
        st.image(
            gambar, caption="Gambar yang Diunggah", use_container_width=True
        )

    st.divider()

    st.subheader("Upload Audio")

    audio = st.file_uploader("Upload file audio:", type=["mp3", "wav"])

    if audio is not None:
        st.audio(audio)

    st.divider()

    st.subheader("Upload Video")

    video = st.file_uploader("Upload file video:", type=["mp4", "mov"])

    if video is not None:
        st.video(video)

    st.info(
        "Dataset Wholesale Customer hanya berisi data numerik "
        "dan kategori, sehingga media diunggah secara terpisah "
        "untuk mencoba fitur Streamlit."
    )


# ==================================================
# 11. LAYOUT DAN CONTAINER
# ==================================================
def halaman_layout():
    st.title("Layout dan Container Streamlit")

    st.subheader("Columns")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Fresh", "Produk Segar")

    with col2:
        st.metric("Milk", "Produk Susu")

    with col3:
        st.metric("Grocery", "Bahan Pokok")

    st.divider()

    st.subheader("Tabs")

    tab1, tab2, tab3 = st.tabs(["Dataset", "Statistik", "Grafik"])

    with tab1:
        if df is not None:
            st.dataframe(df.head(10))

    with tab2:
        if df is not None:
            st.write(df.describe())

    with tab3:
        if df is not None:
            st.bar_chart(df[["Fresh", "Milk", "Grocery", "Frozen"]].head(20))

    st.divider()

    st.subheader("Expander")

    with st.expander("Lihat Penjelasan Dataset"):
        st.write(
            """
            Wholesale Customer Dataset merupakan dataset
            yang berisi informasi pengeluaran pelanggan grosir
            pada beberapa kategori produk.
            """
        )

    st.divider()

    st.subheader("Container")

    with st.container(border=True):
        st.write("Informasi Dataset")

        if df is not None:
            st.write("Jumlah data:", len(df))
            st.write("Jumlah atribut:", len(df.columns))

    st.divider()

    st.subheader("Empty Container")

    placeholder = st.empty()

    placeholder.info("Ini merupakan placeholder Streamlit.")


# ==================================================
# 12. CONTROL FLOW
# ==================================================
def halaman_control_flow():
    st.title("Control Flow Streamlit")

    if df is not None:
        st.subheader("Percabangan If dan Else")

        rata_fresh = df["Fresh"].mean()

        st.write(f"Rata-rata pengeluaran Fresh: {rata_fresh:,.2f}")

        if rata_fresh > 10000:
            st.success("Rata-rata pengeluaran Fresh lebih dari 10.000.")
        else:
            st.warning(
                "Rata-rata pengeluaran Fresh tidak lebih dari 10.000."
            )

        st.divider()

        st.subheader("Filtering Dataset")

        batas = st.number_input(
            "Masukkan batas pengeluaran Fresh:",
            min_value=0,
            max_value=int(df["Fresh"].max()),
            value=int(df["Fresh"].median()),
        )

        if st.button("Tampilkan Hasil Filter"):
            hasil = df[df["Fresh"] >= batas]

            st.write(
                f"Ditemukan {len(hasil)} pelanggan "
                f"dengan Fresh minimal {batas:,}."
            )

            st.dataframe(hasil, use_container_width=True)

        st.divider()

        st.subheader("Perulangan")

        for kolom in df.columns:
            st.write(
                f"Nama atribut: {kolom} | "
                f"Tipe data: {df[kolom].dtype}"
            )

        st.divider()

        st.subheader("Form dengan Kondisi")

        with st.form("form_filter"):
            minimum = st.number_input(
                "Minimal pengeluaran Milk:", min_value=0, value=1000
            )

            proses = st.form_submit_button("Proses Data")

            if proses:
                hasil = df[df["Milk"] >= minimum]

                if len(hasil) > 0:
                    st.success("Data berhasil ditemukan.")
                    st.dataframe(hasil)
                else:
                    st.warning("Tidak ada data yang sesuai.")

    else:
        st.error("Dataset tidak ditemukan.")


# ==================================================
# 13. TENTANG DATASET
# ==================================================
def halaman_tentang_dataset():
    st.title("Tentang Tim & Dataset")
    st.caption("Informasi Kelompok 4, Dosen Pengampu, Referensi, dan Dataset")

    col_kiri, col_kanan = st.columns(2)

    with col_kiri:
        st.subheader("Identitas Akademik")
        st.markdown(
            """
            * **Program Studi:** S1 Teknik Informatika
            * **Fakultas:** Fakultas Ilmu Komputer
            * **Perguruan Tinggi:** Universitas Pamulang
            """
        )

        st.subheader("Anggota Tim (Kelompok 4)")
        st.markdown(
            """
            1. **Dimas Dwi Dirgantara** — NIM: `241011400690`  
               Email: dimasdwidirgantara5@gmail.com
            2. **Hasbih Habsyi Hamidy** — NIM: `241011402270`  
               Email: hasbihhabsyihamidy47@gmail.com
            3. **Ridho Fadzli Anwar** — NIM: `241011401733`  
               Email: ridhofadzli415@gmail.com
            """
        )

        st.subheader("Dosen Pengampu")
        st.markdown("* **Farizi Ilham, M.Kom.**")

    with col_kanan:
        st.subheader("Referensi & Struktur Implementasi")
        st.markdown(
            """
            * **Buku Referensi:** *Implementasi Algoritma Machine Learning Berbasis Web dengan Framework Streamlit*
            * **Penulis:** Abu Tholib, M.Kom.
            * **Penerbit:** Pustaka Nurja, LP3M Universitas Nurul Jadid (2023)
            * **Struktur Implementasi:**
              * **Bab 1 & Bab 2:** Pengantar, Eksplorasi Data, Visualisasi, dan Komponen Dasar Streamlit
              * **Bab 3:** Support Vector Machine (SVM)
              * **Bab 4:** Decision Tree (C4.5)
              * **Bab 5:** Random Forest
              * **Bab 6:** K-Means Clustering
              * **Bab 7:** Naïve Bayes
            """
        )

    st.divider()

    st.subheader("Tentang Wholesale Customer Dataset")
    st.write(
        """
        Wholesale Customer Dataset digunakan untuk
        mempelajari pola pengeluaran pelanggan grosir
        berdasarkan beberapa kategori produk.
        """
    )

    st.subheader("Penjelasan Atribut")

    penjelasan = {
        "Channel": "Jenis saluran pelanggan (1 = Horeca, 2 = Retail).",
        "Region": "Wilayah pelanggan (1 = Lisbon, 2 = Oporto, 3 = Lainnya).",
        "Fresh": "Pengeluaran untuk produk segar.",
        "Milk": "Pengeluaran untuk produk susu.",
        "Grocery": "Pengeluaran untuk bahan kebutuhan sehari-hari.",
        "Frozen": "Pengeluaran untuk produk beku.",
        "Detergents_Paper": "Pengeluaran untuk deterjen dan produk kertas.",
        "Delicassen": "Pengeluaran untuk produk delicatessen.",
    }

    for kolom, keterangan in penjelasan.items():
        st.write(f"**{kolom}:** {keterangan}")

    st.divider()

    if df is not None:
        st.subheader("Ringkasan Dataset")

        st.write("Jumlah baris:", df.shape[0])
        st.write("Jumlah kolom:", df.shape[1])
        st.write("Jumlah data kosong:", df.isnull().sum().sum())
        st.write("Jumlah data duplikat:", df.duplicated().sum())

        st.subheader("Rata-rata Pengeluaran")

        st.bar_chart(df[FITUR_PENGELUARAN].mean())
        st.divider()
        st.subheader("Kesimpulan Dataset")

        rata_kategori = df[FITUR_PENGELUARAN].mean()
        kategori_tertinggi = rata_kategori.idxmax()
        kategori_terendah = rata_kategori.idxmin()
        jml_horeca = int((df["Channel"] == 1).sum())
        jml_retail = int((df["Channel"] == 2).sum())

        st.markdown(
            f"""
            Berdasarkan eksplorasi pada **Wholesale Customer Dataset** ({len(df)} data pelanggan), diperoleh beberapa kesimpulan utama:

            1. **Kualitas Data Bersih:** Dataset terdiri atas **{len(df)} baris** dan **{df.shape[1]} atribut** tanpa nilai kosong (*missing value* = 0) maupun data duplikat, sehingga siap digunakan untuk pemodelan *Machine Learning*.
            2. **Dominasi Tipe & Wilayah Pelanggan:** Pelanggan didominasi oleh sektor **Horeca (Hotel/Restaurant/Cafe)** sebanyak **{jml_horeca} pelanggan ({jml_horeca / len(df) * 100:.1f}%)**, sedangkan **Retail** berjumlah **{jml_retail} pelanggan ({jml_retail / len(df) * 100:.1f}%)**, dengan persebaran terbanyak berada di **Region 3 (Wilayah Lainnya)**.
            3. **Pola Pengeluaran Produk:** Kategori **{kategori_tertinggi}** mencatat rata-rata pengeluaran tertinggi (**{rata_kategori[kategori_tertinggi]:,.2f}**), sedangkan **{kategori_terendah}** memiliki rata-rata terendah (**{rata_kategori[kategori_terendah]:,.2f}**).
            4. **Karakteristik Pembeda Antar-Channel:** Pelanggan **Horeca** cenderung memiliki pengeluaran besar pada produk segar (*Fresh*) dan beku (*Frozen*), sementara pelanggan **Retail** lebih dominan pada bahan pokok (*Grocery*), produk susu (*Milk*), serta deterjen dan kertas (*Detergents_Paper*).
            5. **Kesesuaian Pemodelan Machine Learning:** Perbedaan pola belanja yang kontras antar-kategori menjadikan dataset ini sangat efektif untuk **klasifikasi tipe pelanggan (`Channel`)** menggunakan algoritma SVM, Decision Tree, Random Forest, maupun Naïve Bayes, serta **segmentasi pelanggan** dengan K-Means Clustering.
            """
        )
# ==================================================
# 14. BAB 3 - SUPPORT VECTOR MACHINE (SVM)
# ==================================================
def halaman_bab3_svm():
    st.title("Bab 3 - Support Vector Machine (SVM)")
    st.caption(
        "Klasifikasi Tipe Pelanggan (Horeca vs Retail) menggunakan Support Vector Machine"
    )

    if df is None:
        st.error(f"File {NAMA_FILE} tidak ditemukan.")
        return

    hasil_svm = latih_model_klasifikasi(df, "svm")

    tab_dataset, tab_eval, tab_prediksi = st.tabs(
        ["Dataset", "Pelatihan & Evaluasi", "Prediksi"]
    )

    # --- TAB 1: DATASET ---
    with tab_dataset:
        st.subheader("Dataset Klasifikasi Pelanggan")
        st.write(
            "Model memprediksi atribut target **Channel** (`1 = Horeca`, `2 = Retail`) "
            "berdasarkan wilayah (`Region`) dan pengeluaran pada enam kategori produk."
        )
        st.dataframe(df, use_container_width=True)

        st.subheader("Ringkasan Dataset")
        c1, c2, c3 = st.columns(3)
        with c1:
            st.metric("Total Sampel", len(df))
        with c2:
            st.metric("Fitur Prediksi", len(FITUR_KLASIFIKASI))
        with c3:
            st.metric("Tipe Channel", df["Channel"].nunique())

        st.info(
            f"Distribusi Kelas Target: **Horeca (1)** = {(df['Channel'] == 1).sum()} data | "
            f"**Retail (2)** = {(df['Channel'] == 2).sum()} data."
        )

    # --- TAB 2: PELATIHAN & EVALUASI ---
    with tab_eval:
        st.subheader("Pembagian Data (Train-Test Split)")
        col_tr, col_te = st.columns(2)
        with col_tr:
            st.metric("Data Training (70%)", f"{len(hasil_svm['X_train'])} data")
        with col_te:
            st.metric("Data Testing (30%)", f"{len(hasil_svm['X_test'])} data")

        st.subheader("Konfigurasi Model SVM")
        st.code(
            """
from sklearn.svm import SVC

model = SVC(kernel="linear", probability=True, random_state=42)
model.fit(X_train, y_train)
            """.strip(),
            language="python",
        )

        st.divider()

        st.subheader("Hasil Evaluasi Model")
        m1, m2, m3 = st.columns(3)
        with m1:
            st.metric("Akurasi", f"{hasil_svm['accuracy'] * 100:.2f}%")
        with m2:
            st.metric("Precision", f"{hasil_svm['precision'] * 100:.2f}%")
        with m3:
            st.metric("Recall", f"{hasil_svm['recall'] * 100:.2f}%")

        st.subheader("Classification Report")
        st.dataframe(
            hasil_svm["report_df"].style.format(
                {
                    "precision": "{:.4f}",
                    "recall": "{:.4f}",
                    "f1-score": "{:.4f}",
                    "support": "{:.0f}",
                }
            ),
            use_container_width=True,
        )

        st.divider()

        st.subheader("Confusion Matrix")
        cm = hasil_svm["cm"]
        fig_cm = px.imshow(
            cm,
            text_auto=True,
            x=["Prediksi Horeca (1)", "Prediksi Retail (2)"],
            y=["Aktual Horeca (1)", "Aktual Retail (2)"],
            color_continuous_scale="Blues",
            labels=dict(x="Label Prediksi", y="Label Aktual", color="Jumlah Data"),
            title="Confusion Matrix Model SVM (Data Testing = 132)",
        )
        st.plotly_chart(fig_cm, use_container_width=True)

        st.subheader("Simpan & Unduh Model Pickle")
        st.write(
            "Model SVM yang telah dilatih disimpan dalam format pickle (`svm_pickle.pkl`)."
        )
        simpan_dan_tombol_unduh_pickle(
            hasil_svm["model"],
            "svm_pickle.pkl",
            "Unduh Model svm_pickle.pkl",
        )

    # --- TAB 3: PREDIKSI ---
    with tab_prediksi:
        render_form_prediksi_channel(hasil_svm["model"], kunci_form="form_prediksi_svm")


# ==================================================
# 15. LANJUTAN BAB 4 - DECISION TREE (C4.5)
# ==================================================
def halaman_bab4_dt():
    st.title("Bab 4 - Decision Tree (C4.5)")
    st.caption(
        "Klasifikasi Tipe Pelanggan menggunakan Decision Tree (Criterion: Entropy)"
    )

    if df is None:
        st.error(f"File {NAMA_FILE} tidak ditemukan.")
        return

    hasil_dt = latih_model_klasifikasi(df, "dt")

    tab1, tab2, tab3 = st.tabs(["Dataset", "Pelatihan & Evaluasi", "Prediksi"])

    with tab1:
        st.subheader("Dataset untuk Klasifikasi Decision Tree")
        st.dataframe(df, use_container_width=True)
        c1, c2, c3 = st.columns(3)
        c1.metric("Total Sampel", len(df))
        c2.metric("Fitur Prediksi", len(FITUR_KLASIFIKASI))
        c3.metric("Tipe Channel", df["Channel"].nunique())

    with tab2:
        st.subheader("Pembagian Data & Konfigurasi Model")
        c_tr, c_te = st.columns(2)
        c_tr.metric("Data Training (70%)", f"{len(hasil_dt['X_train'])} data")
        c_te.metric("Data Testing (30%)", f"{len(hasil_dt['X_test'])} data")

        st.code(
            """
from sklearn.tree import DecisionTreeClassifier

model = DecisionTreeClassifier(criterion="entropy", random_state=42)
model.fit(X_train, y_train)
            """.strip(),
            language="python",
        )

        st.subheader("Hasil Evaluasi Model")
        m1, m2, m3 = st.columns(3)
        m1.metric("Akurasi", f"{hasil_dt['accuracy'] * 100:.2f}%")
        m2.metric("Precision", f"{hasil_dt['precision'] * 100:.2f}%")
        m3.metric("Recall", f"{hasil_dt['recall'] * 100:.2f}%")

        st.subheader("Classification Report")
        st.dataframe(
            hasil_dt["report_df"].style.format("{:.4f}"), use_container_width=True
        )

        st.subheader("Confusion Matrix")
        fig_cm = px.imshow(
            hasil_dt["cm"],
            text_auto=True,
            x=["Prediksi Horeca (1)", "Prediksi Retail (2)"],
            y=["Aktual Horeca (1)", "Aktual Retail (2)"],
            color_continuous_scale="Greens",
            title="Confusion Matrix Model Decision Tree",
        )
        st.plotly_chart(fig_cm, use_container_width=True)

        simpan_dan_tombol_unduh_pickle(
            hasil_dt["model"],
            "dt_pickle.pkl",
            "Unduh Model dt_pickle.pkl",
        )

    with tab3:
        render_form_prediksi_channel(hasil_dt["model"], kunci_form="form_prediksi_dt")


# ==================================================
# 16. LANJUTAN BAB 5 - RANDOM FOREST
# ==================================================
def halaman_bab5_rf():
    st.title("Bab 5 - Random Forest")
    st.caption(
        "Klasifikasi Tipe Pelanggan menggunakan Ensemble Random Forest (n_estimators=40)"
    )

    if df is None:
        st.error(f"File {NAMA_FILE} tidak ditemukan.")
        return

    hasil_rf = latih_model_klasifikasi(df, "rf")

    tab1, tab2, tab3 = st.tabs(["Dataset", "Pelatihan & Evaluasi", "Prediksi"])

    with tab1:
        st.subheader("Dataset untuk Klasifikasi Random Forest")
        st.dataframe(df, use_container_width=True)
        c1, c2, c3 = st.columns(3)
        c1.metric("Total Sampel", len(df))
        c2.metric("Fitur Prediksi", len(FITUR_KLASIFIKASI))
        c3.metric("Tipe Channel", df["Channel"].nunique())

    with tab2:
        st.subheader("Pembagian Data & Konfigurasi Model")
        c_tr, c_te = st.columns(2)
        c_tr.metric("Data Training (70%)", f"{len(hasil_rf['X_train'])} data")
        c_te.metric("Data Testing (30%)", f"{len(hasil_rf['X_test'])} data")

        st.code(
            """
from sklearn.ensemble import RandomForestClassifier

model = RandomForestClassifier(n_estimators=40, random_state=42)
model.fit(X_train, y_train)
            """.strip(),
            language="python",
        )

        st.subheader("Hasil Evaluasi Model")
        m1, m2, m3 = st.columns(3)
        m1.metric("Akurasi", f"{hasil_rf['accuracy'] * 100:.2f}%")
        m2.metric("Precision", f"{hasil_rf['precision'] * 100:.2f}%")
        m3.metric("Recall", f"{hasil_rf['recall'] * 100:.2f}%")

        st.subheader("Classification Report")
        st.dataframe(
            hasil_rf["report_df"].style.format("{:.4f}"), use_container_width=True
        )

        st.subheader("Tingkat Kepentingan Fitur (Feature Importance)")
        df_imp = pd.DataFrame(
            {
                "Fitur": FITUR_KLASIFIKASI,
                "Importance": hasil_rf["model"].feature_importances_,
            }
        ).sort_values("Importance", ascending=False)
        fig_imp = px.bar(
            df_imp,
            x="Fitur",
            y="Importance",
            color="Fitur",
            title="Kontribusi Setiap Fitur pada Random Forest",
        )
        st.plotly_chart(fig_imp, use_container_width=True)

        st.subheader("Confusion Matrix")
        fig_cm = px.imshow(
            hasil_rf["cm"],
            text_auto=True,
            x=["Prediksi Horeca (1)", "Prediksi Retail (2)"],
            y=["Aktual Horeca (1)", "Aktual Retail (2)"],
            color_continuous_scale="Purples",
            title="Confusion Matrix Model Random Forest",
        )
        st.plotly_chart(fig_cm, use_container_width=True)

        simpan_dan_tombol_unduh_pickle(
            hasil_rf["model"],
            "rf_pickle.pkl",
            "Unduh Model rf_pickle.pkl",
        )

    with tab3:
        render_form_prediksi_channel(hasil_rf["model"], kunci_form="form_prediksi_rf")


# ==================================================
# 17. LANJUTAN BAB 6 - K-MEANS CLUSTERING
# ==================================================
def halaman_bab6_kmeans():
    st.title("Bab 6 - K-Means Clustering")
    st.caption(
        "Segmentasi Pelanggan Grosir (Unsupervised Learning) berdasarkan Pola Pengeluaran"
    )

    if df is None:
        st.error(f"File {NAMA_FILE} tidak ditemukan.")
        return

    jumlah_k = st.slider(
        "Pilih Jumlah Klaster (K):", min_value=2, max_value=7, value=3
    )
    hasil_km = latih_model_kmeans(df, n_clusters=jumlah_k)

    tab1, tab2, tab3 = st.tabs(
        ["Dataset", "Pelatihan & Evaluasi Klaster", "Prediksi Klaster"]
    )

    with tab1:
        st.subheader("Fitur Pengeluaran untuk Clustering")
        st.dataframe(df[FITUR_PENGELUARAN], use_container_width=True)
        c1, c2, c3 = st.columns(3)
        c1.metric("Total Sampel", len(df))
        c2.metric("Fitur Pengeluaran", len(FITUR_PENGELUARAN))
        c3.metric("Jumlah Klaster (K)", jumlah_k)

    with tab2:
        st.subheader("Normalisasi & Konfigurasi Model K-Means")
        c_tr, c_te, c_sil = st.columns(3)
        c_tr.metric("Data Training (70%)", f"{len(hasil_km['X_train'])} data")
        c_te.metric("Data Testing (30%)", f"{len(hasil_km['X_test'])} data")
        c_sil.metric("Silhouette Score", f"{hasil_km['silhouette']:.4f}")

        st.code(
            f"""
from sklearn import preprocessing
from sklearn.cluster import KMeans

X_train_norm = preprocessing.normalize(X_train)
kmeans = KMeans(n_clusters={jumlah_k}, random_state=0, n_init="auto")
kmeans.fit(X_train_norm)
            """.strip(),
            language="python",
        )

        st.subheader("Evaluasi Jumlah Klaster Terbaik (K = 2 sampai 7)")
        fig_eval = px.line(
            hasil_km["df_eval_k"],
            x="Jumlah Klaster (K)",
            y="Silhouette Score",
            markers=True,
            title="Perbandingan Silhouette Score pada Rentang K = 2..7",
        )
        st.plotly_chart(fig_eval, use_container_width=True)

        st.subheader("Visualisasi Sebaran Klaster (Grocery vs Fresh)")
        fig_scatter = px.scatter(
            hasil_km["df_train_cluster"],
            x="Grocery",
            y="Fresh",
            color="Cluster",
            title=f"Scatter Plot Hasil K-Means ({jumlah_k} Klaster)",
        )
        st.plotly_chart(fig_scatter, use_container_width=True)

        st.subheader("Distribusi Total Pengeluaran per Klaster")
        fig_box = px.box(
            hasil_km["df_train_cluster"],
            x="Cluster",
            y="Total_Pengeluaran",
            color="Cluster",
            title="Boxplot Total Pengeluaran Tiap Klaster",
        )
        st.plotly_chart(fig_box, use_container_width=True)

        simpan_dan_tombol_unduh_pickle(
            hasil_km["model"],
            "km_pickle.pkl",
            "Unduh Model km_pickle.pkl",
        )

    with tab3:
        st.subheader("Prediksi Klaster Pelanggan Baru")
        with st.form("form_prediksi_kmeans"):
            col1, col2, col3 = st.columns(3)
            with col1:
                fresh = st.number_input(
                    "Fresh", min_value=0.0, value=float(round(df["Fresh"].mean(), 2)), step=100.0
                )
                milk = st.number_input(
                    "Milk", min_value=0.0, value=float(round(df["Milk"].mean(), 2)), step=100.0
                )
            with col2:
                grocery = st.number_input(
                    "Grocery", min_value=0.0, value=float(round(df["Grocery"].mean(), 2)), step=100.0
                )
                frozen = st.number_input(
                    "Frozen", min_value=0.0, value=float(round(df["Frozen"].mean(), 2)), step=100.0
                )
            with col3:
                detergents = st.number_input(
                    "Detergents_Paper",
                    min_value=0.0,
                    value=float(round(df["Detergents_Paper"].mean(), 2)),
                    step=100.0,
                )
                delicassen = st.number_input(
                    "Delicassen",
                    min_value=0.0,
                    value=float(round(df["Delicassen"].mean(), 2)),
                    step=100.0,
                )

            submit_km = st.form_submit_button("Tentukan Klaster")

        if submit_km:
            input_arr = np.array(
                [[fresh, milk, grocery, frozen, detergents, delicassen]]
            )
            input_norm = preprocessing.normalize(input_arr)
            klaster_pred = int(hasil_km["model"].predict(input_norm)[0])
            st.success(f"Pelanggan masuk ke dalam **Klaster {klaster_pred}**.")


# ==================================================
# 18. LANJUTAN BAB 7 - NAIVE BAYES
# ==================================================
def halaman_bab7_nb():
    st.title("Bab 7 - Naïve Bayes")
    st.caption(
        "Klasifikasi Tipe Pelanggan menggunakan Gaussian Naïve Bayes"
    )

    if df is None:
        st.error(f"File {NAMA_FILE} tidak ditemukan.")
        return

    hasil_nb = latih_model_klasifikasi(df, "nb")

    tab1, tab2, tab3 = st.tabs(["Dataset", "Pelatihan & Evaluasi", "Prediksi"])

    with tab1:
        st.subheader("Dataset untuk Klasifikasi Naïve Bayes")
        st.dataframe(df, use_container_width=True)
        c1, c2, c3 = st.columns(3)
        c1.metric("Total Sampel", len(df))
        c2.metric("Fitur Prediksi", len(FITUR_KLASIFIKASI))
        c3.metric("Tipe Channel", df["Channel"].nunique())

    with tab2:
        st.subheader("Pembagian Data & Konfigurasi Model")
        c_tr, c_te = st.columns(2)
        c_tr.metric("Data Training (70%)", f"{len(hasil_nb['X_train'])} data")
        c_te.metric("Data Testing (30%)", f"{len(hasil_nb['X_test'])} data")

        st.code(
            """
from sklearn.naive_bayes import GaussianNB

model = GaussianNB()
model.fit(X_train, y_train)
            """.strip(),
            language="python",
        )

        st.subheader("Hasil Evaluasi Model")
        m1, m2, m3 = st.columns(3)
        m1.metric("Akurasi", f"{hasil_nb['accuracy'] * 100:.2f}%")
        m2.metric("Precision", f"{hasil_nb['precision'] * 100:.2f}%")
        m3.metric("Recall", f"{hasil_nb['recall'] * 100:.2f}%")

        st.subheader("Classification Report")
        st.dataframe(
            hasil_nb["report_df"].style.format("{:.4f}"), use_container_width=True
        )

        st.subheader("Confusion Matrix")
        fig_cm = px.imshow(
            hasil_nb["cm"],
            text_auto=True,
            x=["Prediksi Horeca (1)", "Prediksi Retail (2)"],
            y=["Aktual Horeca (1)", "Aktual Retail (2)"],
            color_continuous_scale="Oranges",
            title="Confusion Matrix Model Gaussian Naïve Bayes",
        )
        st.plotly_chart(fig_cm, use_container_width=True)

        simpan_dan_tombol_unduh_pickle(
            hasil_nb["model"],
            "bayes_pickle.pkl",
            "Unduh Model bayes_pickle.pkl",
        )

    with tab3:
        render_form_prediksi_channel(hasil_nb["model"], kunci_form="form_prediksi_nb")


# ==================================================
# 19. NAVIGASI SIDEBAR DAN FOOTER
# ==================================================
halaman = st.navigation(
    {
        "Pengantar": [
            st.Page(
                halaman_beranda,
                title="Beranda",
                icon=":material/home:",
                default=True,
            ),
            st.Page(
                halaman_tentang_dataset,
                title="Tentang Tim & Dataset",
                icon=":material/groups:",
            ),
        ],
        "Data & Visualisasi": [
            st.Page(
                halaman_menampilkan_data,
                title="Menampilkan Data",
                icon=":material/table_chart:",
            ),
            st.Page(
                halaman_grafik,
                title="Menampilkan Grafik",
                icon=":material/bar_chart:",
            ),
        ],
        "Dasar Streamlit": [
            st.Page(
                halaman_dasar_teks,
                title="Dasar dan Elemen Teks",
                icon=":material/text_fields:",
            ),
            st.Page(
                halaman_input,
                title="Input dan Interaksi",
                icon=":material/touch_app:",
            ),
            st.Page(
                halaman_media,
                title="Media",
                icon=":material/perm_media:",
            ),
            st.Page(
                halaman_layout,
                title="Layout dan Container",
                icon=":material/dashboard:",
            ),
            st.Page(
                halaman_control_flow,
                title="Control Flow",
                icon=":material/account_tree:",
            ),
        ],
        "Machine Learning": [
            st.Page(
                halaman_bab3_svm,
                title="Bab 3 - SVM",
                icon=":material/psychology:",
            ),
            st.Page(
                halaman_bab4_dt,
                title="Bab 4 - Decision Tree",
                icon=":material/lan:",
            ),
            st.Page(
                halaman_bab5_rf,
                title="Bab 5 - Random Forest",
                icon=":material/forest:",
            ),
            st.Page(
                halaman_bab6_kmeans,
                title="Bab 6 - K-Means",
                icon=":material/bubble_chart:",
            ),
            st.Page(
                halaman_bab7_nb,
                title="Bab 7 - Naive Bayes",
                icon=":material/analytics:",
            ),
        ],
    }
)

st.sidebar.divider()

st.sidebar.caption(
    "Tugas Machine Learning - Kelompok 4 "
    "Informatika, Universitas Pamulang"
)

halaman.run()