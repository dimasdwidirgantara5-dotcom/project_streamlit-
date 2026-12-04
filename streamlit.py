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
import plotly.graph_objects as go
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
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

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
        padding: 1.1rem 1.3rem;
        box-shadow: 0 1px 4px rgba(15, 23, 42, 0.05);
    }
    [data-testid="stMetricLabel"] {
        color: var(--navy);
        font-size: 0.98rem;
    }
    [data-testid="stMetricValue"] {
        color: var(--navy);
        font-size: 2.1rem;
        font-weight: 600;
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
def evaluasi_rentang_k(
    data: pd.DataFrame, k_max: int = 8, metode_scaling: str = "Normalisasi L2"
):
    """Menghitung Inertia (Elbow Method) dan Silhouette Score untuk K = 2 sampai k_max."""
    X = data[FITUR_PENGELUARAN].copy()
    X_train, _ = train_test_split(X, test_size=0.3, random_state=0)

    if metode_scaling == "Normalisasi L2":
        X_proc = preprocessing.normalize(X_train)
    else:
        X_proc = StandardScaler().fit_transform(X_train)

    rentang_k = list(range(2, k_max + 1))
    daftar_inertia = []
    daftar_silhouette = []

    for k in rentang_k:
        km_temp = KMeans(n_clusters=k, random_state=0, n_init="auto").fit(X_proc)
        daftar_inertia.append(float(km_temp.inertia_))
        daftar_silhouette.append(
            float(silhouette_score(X_proc, km_temp.labels_, metric="euclidean"))
        )

    # Deteksi titik siku (Elbow) menggunakan jarak tegak lurus maksimum
    p1 = np.array([rentang_k[0], daftar_inertia[0]], dtype=float)
    p2 = np.array([rentang_k[-1], daftar_inertia[-1]], dtype=float)
    jarak_siku = []
    for k_val, iner_val in zip(rentang_k, daftar_inertia):
        p = np.array([k_val, iner_val], dtype=float)
        dist = float(np.abs((p2[0] - p1[0]) * (p1[1] - p[1]) - (p2[1] - p1[1]) * (p1[0] - p[0])) / np.linalg.norm(p2 - p1))
        jarak_siku.append(dist)

    k_elbow = rentang_k[int(np.argmax(jarak_siku))]
    k_silhouette = rentang_k[int(np.argmax(daftar_silhouette))]

    penurunan_inertia = [None] + [
        round(daftar_inertia[i - 1] - daftar_inertia[i], 4)
        for i in range(1, len(daftar_inertia))
    ]

    keterangan = []
    for k_val in rentang_k:
        label_ket = []
        if k_val == k_elbow:
            label_ket.append("Titik Elbow (Siku)")
        if k_val == k_silhouette:
            label_ket.append("Silhouette Tertinggi")
        keterangan.append(" & ".join(label_ket) if label_ket else "-")

    df_eval = pd.DataFrame(
        {
            "Jumlah Klaster (K)": rentang_k,
            "Inertia (WCSS)": [round(v, 4) for v in daftar_inertia],
            "Penurunan Inertia": penurunan_inertia,
            "Silhouette Score": [round(v, 4) for v in daftar_silhouette],
            "Keterangan": keterangan,
        }
    )

    return {
        "df_eval": df_eval,
        "k_elbow": k_elbow,
        "k_silhouette": k_silhouette,
        "best_silhouette": max(daftar_silhouette),
        "elbow_inertia": daftar_inertia[int(np.argmax(jarak_siku))],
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
    eval_k = evaluasi_rentang_k(data, k_max=7, metode_scaling="Normalisasi L2")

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
        "df_eval_k": eval_k["df_eval"],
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
        hasil_svm = latih_model_klasifikasi(df, "svm")
        hasil_dt = latih_model_klasifikasi(df, "dt")
        hasil_rf = latih_model_klasifikasi(df, "rf")
        hasil_nb = latih_model_klasifikasi(df, "nb")

        akurasi_terbaik = max(
            hasil_svm["accuracy"],
            hasil_dt["accuracy"],
            hasil_rf["accuracy"],
            hasil_nb["accuracy"],
        )

        col1, col2, col3, col4, col5 = st.columns(5)

        with col1:
            st.metric("Jumlah Data", f"{len(df):,}")

        with col2:
            st.metric("Jumlah Atribut", len(df.columns))

        with col3:
            st.metric("Data Kosong", int(df.isnull().sum().sum()))

        with col4:
            st.metric("Data Duplikat", int(df.duplicated().sum()))

        with col5:
            st.metric("Akurasi Terbaik", f"{akurasi_terbaik * 100:.2f}%")

        st.divider()

        st.subheader("Ringkasan Akurasi Model Klasifikasi")
        a1, a2, a3, a4 = st.columns(4)
        with a1:
            st.metric("Akurasi SVM", f"{hasil_svm['accuracy'] * 100:.2f}%")
        with a2:
            st.metric("Akurasi Decision Tree", f"{hasil_dt['accuracy'] * 100:.2f}%")
        with a3:
            st.metric("Akurasi Random Forest", f"{hasil_rf['accuracy'] * 100:.2f}%")
        with a4:
            st.metric("Akurasi Naïve Bayes", f"{hasil_nb['accuracy'] * 100:.2f}%")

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
                "mengeksplorasi distribusi normal pengeluaran pelanggan.",
            )

        with k4:
            kartu_langkah(
                "4. Machine Learning",
                "Klasifikasi (SVM, Decision Tree, Random Forest, Naive Bayes) "
                "dan Clustering (K-Means, Elbow & Silhouette).",
            )

        st.divider()

        st.subheader("Preview Dataset")
        st.dataframe(df.head(10), use_container_width=True)

    else:
        st.error(
            f"File {NAMA_FILE} tidak ditemukan. "
            "Letakkan file CSV di folder yang sama dengan streamlit_2.py."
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

        df_30 = (
            df.head(30)
            .reset_index()
            .rename(columns={"index": "Data Pelanggan"})
        )

        fig_bar = px.bar(
            df_30,
            x="Data Pelanggan",
            y=atribut,
            title=f"Pengeluaran {atribut} pada 30 Data Pertama",
        )
        fig_bar.update_layout(
            xaxis_title="Data Pelanggan",
            yaxis_title=atribut,
        )

        st.plotly_chart(fig_bar, use_container_width=True)

        st.divider()

        st.subheader(f"Distribusi Normal (Kurva Lonceng) - {atribut}")

        mu = float(df[atribut].mean())
        sigma = float(df[atribut].std())
        x_bell = np.linspace(mu - 4 * sigma, mu + 4 * sigma, 300)
        y_bell = (1 / (sigma * np.sqrt(2 * np.pi))) * np.exp(
            -0.5 * ((x_bell - mu) / sigma) ** 2
        )

        fig_dist = go.Figure()
        fig_dist.add_trace(
            go.Scatter(
                x=x_bell,
                y=y_bell,
                mode="lines",
                fill="tozeroy",
                name=f"Kurva Normal {atribut}",
                line=dict(color="#2563EB", width=3),
                fillcolor="rgba(37, 99, 235, 0.25)",
            )
        )
        fig_dist.add_vline(
            x=mu,
            line_dash="dash",
            line_color="#DC2626",
            annotation_text=f"Mean (μ) = {mu:,.2f}",
            annotation_position="top right",
        )
        fig_dist.update_layout(
            title=f"Kurva Distribusi Normal (Bell Curve) - {atribut}",
            xaxis_title=atribut,
            yaxis_title="Kepadatan Probabilitas (Density)",
            showlegend=False,
        )

        st.plotly_chart(fig_dist, use_container_width=True)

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

        ax.plot(x_bell, y_bell, color="#2563EB", linewidth=2.5, label="Kurva Normal")
        ax.fill_between(x_bell, y_bell, color="#2563EB", alpha=0.25)
        ax.axvline(
            mu,
            color="#DC2626",
            linestyle="--",
            linewidth=1.5,
            label=f"Mean (μ) = {mu:,.2f}",
        )

        ax.set_title(f"Kurva Distribusi Normal {atribut}")
        ax.set_xlabel(atribut)
        ax.set_ylabel("Kepadatan Probabilitas (Density)")
        ax.legend()
        ax.grid(alpha=0.25)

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
                y=alt.Y(f"{atribut}:Q", title=atribut),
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
              * **Bab 6:** K-Means Clustering (Elbow Method & Silhouette Score)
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

    df_penjelasan_atribut = pd.DataFrame(
        [
            {
                "No": 1,
                "Nama Atribut": "Channel",
                "Tipe Data": "Kategorikal (Integer)",
                "Keterangan": "Jenis saluran pelanggan (1 = Horeca, 2 = Retail).",
            },
            {
                "No": 2,
                "Nama Atribut": "Region",
                "Tipe Data": "Kategorikal (Integer)",
                "Keterangan": "Wilayah pelanggan (1 = Lisbon, 2 = Oporto, 3 = Wilayah Lainnya).",
            },
            {
                "No": 3,
                "Nama Atribut": "Fresh",
                "Tipe Data": "Numerik (Integer)",
                "Keterangan": "Pengeluaran tahunan untuk produk segar.",
            },
            {
                "No": 4,
                "Nama Atribut": "Milk",
                "Tipe Data": "Numerik (Integer)",
                "Keterangan": "Pengeluaran tahunan untuk produk susu.",
            },
            {
                "No": 5,
                "Nama Atribut": "Grocery",
                "Tipe Data": "Numerik (Integer)",
                "Keterangan": "Pengeluaran tahunan untuk bahan kebutuhan sehari-hari.",
            },
            {
                "No": 6,
                "Nama Atribut": "Frozen",
                "Tipe Data": "Numerik (Integer)",
                "Keterangan": "Pengeluaran tahunan untuk produk beku.",
            },
            {
                "No": 7,
                "Nama Atribut": "Detergents_Paper",
                "Tipe Data": "Numerik (Integer)",
                "Keterangan": "Pengeluaran tahunan untuk deterjen dan produk kertas.",
            },
            {
                "No": 8,
                "Nama Atribut": "Delicassen",
                "Tipe Data": "Numerik (Integer)",
                "Keterangan": "Pengeluaran tahunan untuk produk delicatessen.",
            },
        ]
    )

    st.dataframe(df_penjelasan_atribut, hide_index=True, use_container_width=True)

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
# 14. TAMPILAN DETAIL MASING-MASING ALGORITMA ML
# ==================================================
def render_tampilan_klasifikasi(
    kode_model: str,
    nama_judul: str,
    subjudul: str,
    kode_konfigurasi: str,
    skala_warna_cm: str,
    nama_pickle: str,
    kunci_form: str,
    tampilkan_feature_importance: bool = False,
):
    """Menampilkan tab Dataset, Evaluasi, dan Prediksi untuk algoritma klasifikasi."""
    st.subheader(nama_judul)
    st.caption(subjudul)

    hasil = latih_model_klasifikasi(df, kode_model)

    tab_dataset, tab_eval, tab_prediksi = st.tabs(
        ["Dataset", "Pelatihan & Evaluasi", "Prediksi"]
    )

    with tab_dataset:
        st.subheader("Dataset Klasifikasi Pelanggan")
        st.write(
            "Model memprediksi atribut target **Channel** (`1 = Horeca`, `2 = Retail`) "
            "berdasarkan wilayah (`Region`) dan pengeluaran pada enam kategori produk."
        )
        st.dataframe(df, use_container_width=True)

        c1, c2, c3 = st.columns(3)
        c1.metric("Total Sampel", len(df))
        c2.metric("Fitur Prediksi", len(FITUR_KLASIFIKASI))
        c3.metric("Tipe Channel", df["Channel"].nunique())

        st.info(
            f"Distribusi Kelas Target: **Horeca (1)** = {(df['Channel'] == 1).sum()} data | "
            f"**Retail (2)** = {(df['Channel'] == 2).sum()} data."
        )

    with tab_eval:
        st.subheader("Pembagian Data (Train-Test Split)")
        col_tr, col_te = st.columns(2)
        col_tr.metric("Data Training (70%)", f"{len(hasil['X_train'])} data")
        col_te.metric("Data Testing (30%)", f"{len(hasil['X_test'])} data")

        st.subheader("Konfigurasi Model")
        st.code(kode_konfigurasi.strip(), language="python")

        st.divider()

        st.subheader("Hasil Evaluasi Model")
        m1, m2, m3 = st.columns(3)
        m1.metric("Akurasi", f"{hasil['accuracy'] * 100:.2f}%")
        m2.metric("Precision", f"{hasil['precision'] * 100:.2f}%")
        m3.metric("Recall", f"{hasil['recall'] * 100:.2f}%")

        st.subheader("Classification Report")
        st.dataframe(
            hasil["report_df"].style.format(
                {
                    "precision": "{:.4f}",
                    "recall": "{:.4f}",
                    "f1-score": "{:.4f}",
                    "support": "{:.0f}",
                }
            ),
            use_container_width=True,
        )

        if tampilkan_feature_importance:
            st.subheader("Tingkat Kepentingan Fitur (Feature Importance)")
            df_imp = pd.DataFrame(
                {
                    "Fitur": FITUR_KLASIFIKASI,
                    "Importance": hasil["model"].feature_importances_,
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

        st.divider()

        st.subheader("Confusion Matrix")
        fig_cm = px.imshow(
            hasil["cm"],
            text_auto=True,
            x=["Prediksi Horeca (1)", "Prediksi Retail (2)"],
            y=["Aktual Horeca (1)", "Aktual Retail (2)"],
            color_continuous_scale=skala_warna_cm,
            labels=dict(x="Label Prediksi", y="Label Aktual", color="Jumlah Data"),
            title=f"Confusion Matrix {nama_judul} (Data Testing = {len(hasil['X_test'])})",
        )
        st.plotly_chart(fig_cm, use_container_width=True)

        st.subheader("Simpan & Unduh Model Pickle")
        simpan_dan_tombol_unduh_pickle(
            hasil["model"],
            nama_pickle,
            f"Unduh Model {nama_pickle}",
        )

    with tab_prediksi:
        render_form_prediksi_channel(hasil["model"], kunci_form=kunci_form)


def render_tampilan_kmeans():
    """Menampilkan tab Dataset, Evaluasi, dan Prediksi Klaster untuk K-Means Clustering."""
    st.subheader("Bab 6 - K-Means Clustering")
    st.caption(
        "Segmentasi Pelanggan Grosir (Unsupervised Learning) berdasarkan Pola Pengeluaran"
    )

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
        c_tr, c_te, c_sil, c_iner = st.columns(4)
        c_tr.metric("Data Training (70%)", f"{len(hasil_km['X_train'])} data")
        c_te.metric("Data Testing (30%)", f"{len(hasil_km['X_test'])} data")
        c_sil.metric("Silhouette Score", f"{hasil_km['silhouette']:.4f}")
        c_iner.metric("Inertia (WCSS)", f"{hasil_km['model'].inertia_:.2f}")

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

        col_el, col_sil = st.columns(2)
        with col_el:
            fig_elbow = px.line(
                hasil_km["df_eval_k"],
                x="Jumlah Klaster (K)",
                y="Inertia (WCSS)",
                markers=True,
                title="Elbow Method (Inertia vs K)",
            )
            st.plotly_chart(fig_elbow, use_container_width=True)

        with col_sil:
            fig_eval = px.line(
                hasil_km["df_eval_k"],
                x="Jumlah Klaster (K)",
                y="Silhouette Score",
                markers=True,
                title="Silhouette Score vs K",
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
                    "Fresh",
                    min_value=0.0,
                    value=float(round(df["Fresh"].mean(), 2)),
                    step=100.0,
                )
                milk = st.number_input(
                    "Milk",
                    min_value=0.0,
                    value=float(round(df["Milk"].mean(), 2)),
                    step=100.0,
                )
            with col2:
                grocery = st.number_input(
                    "Grocery",
                    min_value=0.0,
                    value=float(round(df["Grocery"].mean(), 2)),
                    step=100.0,
                )
                frozen = st.number_input(
                    "Frozen",
                    min_value=0.0,
                    value=float(round(df["Frozen"].mean(), 2)),
                    step=100.0,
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
# 15. MENU GABUNGAN ALGORITMA MACHINE LEARNING
# ==================================================
def halaman_machine_learning():
    st.title("Algoritma Machine Learning")
    st.caption(
        "Pilih algoritma Machine Learning untuk pelatihan, evaluasi, dan prediksi pelanggan grosir"
    )

    if df is None:
        st.error(f"File {NAMA_FILE} tidak ditemukan.")
        return

    daftar_algoritma = [
        "Support Vector Machine (SVM) - Bab 3",
        "Decision Tree (C4.5) - Bab 4",
        "Random Forest - Bab 5",
        "K-Means Clustering - Bab 6",
        "Naïve Bayes - Bab 7",
    ]

    algoritma_dipilih = st.selectbox(
        "Pilih Algoritma Machine Learning:",
        daftar_algoritma,
    )

    st.divider()

    if algoritma_dipilih == "Support Vector Machine (SVM) - Bab 3":
        render_tampilan_klasifikasi(
            kode_model="svm",
            nama_judul="Bab 3 - Support Vector Machine (SVM)",
            subjudul="Klasifikasi Tipe Pelanggan (Horeca vs Retail) menggunakan Support Vector Machine",
            kode_konfigurasi="""
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

model = make_pipeline(StandardScaler(), SVC(kernel="linear", probability=True, random_state=42))
model.fit(X_train, y_train)
            """,
            skala_warna_cm="Blues",
            nama_pickle="svm_pickle.pkl",
            kunci_form="form_prediksi_svm",
        )

    elif algoritma_dipilih == "Decision Tree (C4.5) - Bab 4":
        render_tampilan_klasifikasi(
            kode_model="dt",
            nama_judul="Bab 4 - Decision Tree (C4.5)",
            subjudul="Klasifikasi Tipe Pelanggan menggunakan Decision Tree (Criterion: Entropy)",
            kode_konfigurasi="""
from sklearn.tree import DecisionTreeClassifier

model = DecisionTreeClassifier(criterion="entropy", random_state=42)
model.fit(X_train, y_train)
            """,
            skala_warna_cm="Greens",
            nama_pickle="dt_pickle.pkl",
            kunci_form="form_prediksi_dt",
        )

    elif algoritma_dipilih == "Random Forest - Bab 5":
        render_tampilan_klasifikasi(
            kode_model="rf",
            nama_judul="Bab 5 - Random Forest",
            subjudul="Klasifikasi Tipe Pelanggan menggunakan Ensemble Random Forest (n_estimators=40)",
            kode_konfigurasi="""
from sklearn.ensemble import RandomForestClassifier

model = RandomForestClassifier(n_estimators=40, random_state=42)
model.fit(X_train, y_train)
            """,
            skala_warna_cm="Purples",
            nama_pickle="rf_pickle.pkl",
            kunci_form="form_prediksi_rf",
            tampilkan_feature_importance=True,
        )

    elif algoritma_dipilih == "K-Means Clustering - Bab 6":
        render_tampilan_kmeans()

    elif algoritma_dipilih == "Naïve Bayes - Bab 7":
        render_tampilan_klasifikasi(
            kode_model="nb",
            nama_judul="Bab 7 - Naïve Bayes",
            subjudul="Klasifikasi Tipe Pelanggan menggunakan Gaussian Naïve Bayes",
            kode_konfigurasi="""
from sklearn.naive_bayes import GaussianNB

model = GaussianNB()
model.fit(X_train, y_train)
            """,
            skala_warna_cm="Oranges",
            nama_pickle="bayes_pickle.pkl",
            kunci_form="form_prediksi_nb",
        )


# ==================================================
# 16. MENU PENENTUAN K (ELBOW METHOD & SILHOUETTE SCORE)
# ==================================================
def halaman_penentuan_k():
    st.title("Penentuan K (Elbow Method & Silhouette Score)")
    st.caption(
        "Evaluasi jumlah klaster (K) optimal pada metode K-Means Clustering"
    )

    if df is None:
        st.error(f"File {NAMA_FILE} tidak ditemukan.")
        return

    col_ctrl1, col_ctrl2 = st.columns(2)
    with col_ctrl1:
        k_max = st.slider(
            "Rentang Maksimal Jumlah Klaster (K):",
            min_value=4,
            max_value=10,
            value=8,
        )
    with col_ctrl2:
        metode_scaling = st.selectbox(
            "Metode Pra-pemrosesan Fitur:",
            ["Normalisasi L2", "StandardScaler"],
            index=0,
        )

    hasil_eval = evaluasi_rentang_k(
        df, k_max=k_max, metode_scaling=metode_scaling
    )
    df_eval = hasil_eval["df_eval"]

    st.divider()

    m1, m2, m3 = st.columns(3)
    with m1:
        st.metric("K Optimal (Elbow Method)", f"K = {hasil_eval['k_elbow']}")
    with m2:
        st.metric(
            "K Optimal (Silhouette Tertinggi)",
            f"K = {hasil_eval['k_silhouette']}",
        )
    with m3:
        st.metric(
            "Silhouette Score Tertinggi",
            f"{hasil_eval['best_silhouette']:.4f}",
        )

    st.divider()

    col_g1, col_g2 = st.columns(2)

    with col_g1:
        st.subheader("1. Elbow Method (WCSS / Inertia)")
        fig_elbow = px.line(
            df_eval,
            x="Jumlah Klaster (K)",
            y="Inertia (WCSS)",
            markers=True,
            title="Grafik Elbow Method (Inertia vs Jumlah Klaster K)",
        )
        fig_elbow.update_traces(line=dict(color="#2563EB", width=3), marker=dict(size=9))
        fig_elbow.add_vline(
            x=hasil_eval["k_elbow"],
            line_dash="dash",
            line_color="#DC2626",
            annotation_text=f"Titik Elbow (K = {hasil_eval['k_elbow']})",
            annotation_position="top right",
        )
        st.plotly_chart(fig_elbow, use_container_width=True)

    with col_g2:
        st.subheader("2. Silhouette Score")
        fig_sil = px.line(
            df_eval,
            x="Jumlah Klaster (K)",
            y="Silhouette Score",
            markers=True,
            title="Grafik Silhouette Score vs Jumlah Klaster K",
        )
        fig_sil.update_traces(line=dict(color="#059669", width=3), marker=dict(size=9))
        fig_sil.add_vline(
            x=hasil_eval["k_silhouette"],
            line_dash="dash",
            line_color="#D97706",
            annotation_text=f"Tertinggi (K = {hasil_eval['k_silhouette']})",
            annotation_position="top right",
        )
        st.plotly_chart(fig_sil, use_container_width=True)

    st.divider()

    st.subheader("Tabel Perbandingan Elbow Method & Silhouette Score")
    st.dataframe(df_eval, hide_index=True, use_container_width=True)

    st.info(
        f"**Interpretasi Penentuan K:**\n"
        f"- **Elbow Method (WCSS/Inertia)** mengukur total jarak kuadrat setiap titik data ke pusat klasternya. "
        f"Penurunan nilai Inertia mulai melandai (membentuk sudut siku) pada **K = {hasil_eval['k_elbow']}** "
        f"(Inertia = **{hasil_eval['elbow_inertia']:.4f}**).\n"
        f"- **Silhouette Score** mengukur seberapa baik setiap data berada di dalam klasternya sendiri dibandingkan klaster lain "
        f"(rentang -1 hingga 1). Nilai tertinggi diperoleh pada **K = {hasil_eval['k_silhouette']}** "
        f"dengan skor **{hasil_eval['best_silhouette']:.4f}**."
    )


# ==================================================
# 17. NAVIGASI SIDEBAR DAN FOOTER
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
                halaman_machine_learning,
                title="Algoritma Machine Learning",
                icon=":material/psychology:",
            ),
            st.Page(
                halaman_penentuan_k,
                title="Penentuan K (Elbow & Silhouette)",
                icon=":material/tune:",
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