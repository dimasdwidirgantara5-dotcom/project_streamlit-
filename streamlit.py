# ==================================================
# 1. IMPORT LIBRARY
# ==================================================
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.express as px
import altair as alt
from pathlib import Path
from datetime import date, time

# ==================================================
# 2. KONFIGURASI HALAMAN
# ==================================================
st.set_page_config(
    page_title="Wholesale Customer Analysis",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==================================================
# 3. MEMBACA DATASET
# ==================================================
NAMA_FILE = "Wholesale customers data.csv"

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
# 4. SIDEBAR DAN NAVIGASI
# ==================================================

st.sidebar.title("📊 Wholesale Customer")
st.sidebar.write("Implementasi Streamlit BAB 1–2")

menu = st.sidebar.radio(
    "Pilih Menu:",
    [
        "Beranda",
        "Dasar dan Elemen Teks",
        "Menampilkan Data",
        "Menampilkan Grafik",
        "Input dan Interaksi",
        "Media",
        "Layout dan Container",
        "Control Flow",
        "Tentang Dataset"
    ]
)

# ==================================================
# 5. BERANDA
# ==================================================

if menu == "Beranda":

    st.title("Wholesale Customer Analysis")
    st.subheader("Implementasi Machine Learning Berbasis Web")

    st.write(
        """
        Aplikasi ini merupakan implementasi dasar framework
        Streamlit menggunakan Wholesale Customer Dataset.

        Dataset ini berisi informasi pengeluaran pelanggan
        grosir pada beberapa kategori produk.
        """
    )

    st.divider()

    if df is not None:

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Jumlah Data", f"{len(df):,}")

        with col2:
            st.metric("Jumlah Atribut", len(df.columns))

        with col3:
            st.metric("Data Kosong", int(df.isnull().sum().sum()))

        st.subheader("Preview Dataset")
        st.dataframe(df.head(10), use_container_width=True)

    else:
        st.error(
            f"File {NAMA_FILE} tidak ditemukan. "
            "Letakkan file CSV di folder yang sama dengan app.py."
        )

# ==================================================
# 6. DASAR DAN ELEMEN TEKS
# ==================================================

elif menu == "Dasar dan Elemen Teks":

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

elif menu == "Menampilkan Data":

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
            mime="text/csv"
        )

        st.subheader("Mengedit Data")

        edited_df = st.data_editor(
            df.head(20),
            use_container_width=True
        )

        st.write("Hasil Preview Data yang Diedit")
        st.dataframe(edited_df, use_container_width=True)

    else:
        st.error("Dataset tidak ditemukan.")

# ==================================================
# 8. MENAMPILKAN GRAFIK
# ==================================================

elif menu == "Menampilkan Grafik":

    st.title("Visualisasi Wholesale Customer Dataset")

    if df is not None:

        # Memilih atribut
        kolom = [
            "Fresh",
            "Milk",
            "Grocery",
            "Frozen",
            "Detergents_Paper",
            "Delicassen"
        ]

        atribut = st.selectbox(
            "Pilih kategori pengeluaran:",
            kolom
        )

        st.subheader(f"Grafik Pengeluaran {atribut}")

        # Grafik batang
        fig_bar = px.bar(
            df.head(30),
            x=df.head(30).index,
            y=atribut,
            title=f"Pengeluaran {atribut} pada 30 Data Pertama",
            labels={
                "index": "Data Pelanggan",
                atribut: "Jumlah Pengeluaran"
            }
        )

        st.plotly_chart(fig_bar, use_container_width=True)

        st.divider()

        # Grafik histogram
        st.subheader("Distribusi Pengeluaran")

        fig_hist = px.histogram(
            df,
            x=atribut,
            nbins=30,
            title=f"Distribusi Pengeluaran {atribut}"
        )

        st.plotly_chart(fig_hist, use_container_width=True)

        st.divider()

        # Grafik rata-rata
        st.subheader("Rata-rata Pengeluaran Setiap Kategori")

        rata_rata = df[kolom].mean().reset_index()
        rata_rata.columns = ["Kategori", "Rata-rata"]

        fig_avg = px.bar(
            rata_rata,
            x="Kategori",
            y="Rata-rata",
            title="Rata-rata Pengeluaran Pelanggan",
            color="Kategori"
        )

        st.plotly_chart(fig_avg, use_container_width=True)

        st.divider()

        # Grafik Matplotlib
        st.subheader("Grafik Menggunakan Matplotlib")

        fig, ax = plt.subplots(figsize=(10, 5))

        ax.hist(df[atribut], bins=30)

        ax.set_title(f"Histogram {atribut}")
        ax.set_xlabel("Jumlah Pengeluaran")
        ax.set_ylabel("Frekuensi")

        st.pyplot(fig)
        plt.close(fig)

        st.divider()

        # Grafik Altair
        st.subheader("Grafik Menggunakan Altair")

        chart_data = df.head(50).reset_index()
        chart_data = chart_data.rename(
            columns={"index": "Pelanggan"}
        )

        chart = alt.Chart(chart_data).mark_line().encode(
            x="Pelanggan:Q",
            y=alt.Y(f"{atribut}:Q"),
            tooltip=["Pelanggan", atribut]
        ).properties(
            title=f"Grafik {atribut} Menggunakan Altair",
            height=350
        )

        st.altair_chart(chart, use_container_width=True)

    else:
        st.error("Dataset tidak ditemukan.")

# ==================================================
# 9. INPUT DAN INTERAKSI
# ==================================================

elif menu == "Input dan Interaksi":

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
        "Pilih kategori:",
        ["Fresh", "Milk", "Grocery", "Frozen"]
    )

    st.write("Kategori yang dipilih:", pilihan)

    st.divider()

    st.subheader("Selectbox")

    pilihan_select = st.selectbox(
        "Pilih atribut pengeluaran:",
        [
            "Fresh",
            "Milk",
            "Grocery",
            "Frozen",
            "Detergents_Paper",
            "Delicassen"
        ]
    )

    st.write("Pilihan:", pilihan_select)

    st.divider()

    st.subheader("Multiselect")

    pilihan_multi = st.multiselect(
        "Pilih beberapa kategori:",
        [
            "Fresh",
            "Milk",
            "Grocery",
            "Frozen",
            "Detergents_Paper",
            "Delicassen"
        ],
        default=["Fresh", "Milk"]
    )

    st.write("Kategori yang dipilih:", pilihan_multi)

    st.divider()

    st.subheader("Slider")

    nilai = st.slider(
        "Pilih batas pengeluaran Fresh:",
        min_value=0,
        max_value=100000,
        value=20000,
        step=1000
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
        "Masukkan angka:",
        min_value=0,
        max_value=100,
        value=20
    )

    st.write("Angka yang dimasukkan:", umur)

    st.divider()

    st.subheader("Text Area")

    komentar = st.text_area("Masukkan komentar:")

    if komentar:
        st.write("Komentar:", komentar)

    st.divider()

    st.subheader("Date Input")

    tanggal = st.date_input(
        "Pilih tanggal:",
        value=date.today()
    )

    st.write("Tanggal:", tanggal)

    st.divider()

    st.subheader("Time Input")

    waktu = st.time_input(
        "Pilih waktu:",
        value=time(12, 0)
    )

    st.write("Waktu:", waktu)

    st.divider()

    st.subheader("Color Picker")

    warna = st.color_picker(
        "Pilih warna:",
        "#00AEEF"
    )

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
        unsafe_allow_html=True
    )

    st.divider()

    st.subheader("Form Input")

    with st.form("form_pelanggan"):

        nama_pelanggan = st.text_input("Nama Pelanggan")

        kategori = st.selectbox(
            "Kategori Pelanggan:",
            ["Horeca", "Retail"]
        )

        submit = st.form_submit_button("Simpan")

        if submit:
            st.success("Data berhasil dikirim!")

            st.write("Nama:", nama_pelanggan)
            st.write("Kategori:", kategori)

# ==================================================
# 10. MEDIA
# ==================================================

elif menu == "Media":

    st.title("Penggunaan Media pada Streamlit")

    st.subheader("Upload Gambar")

    gambar = st.file_uploader(
        "Upload gambar:",
        type=["png", "jpg", "jpeg"]
    )

    if gambar is not None:
        st.image(
            gambar,
            caption="Gambar yang Diunggah",
            use_container_width=True
        )

    st.divider()

    st.subheader("Upload Audio")

    audio = st.file_uploader(
        "Upload file audio:",
        type=["mp3", "wav"]
    )

    if audio is not None:
        st.audio(audio)

    st.divider()

    st.subheader("Upload Video")

    video = st.file_uploader(
        "Upload file video:",
        type=["mp4", "mov"]
    )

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

elif menu == "Layout dan Container":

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

    tab1, tab2, tab3 = st.tabs(
        ["Dataset", "Statistik", "Grafik"]
    )

    with tab1:
        if df is not None:
            st.dataframe(df.head(10))

    with tab2:
        if df is not None:
            st.write(df.describe())

    with tab3:
        if df is not None:
            st.bar_chart(
                df[
                    [
                        "Fresh",
                        "Milk",
                        "Grocery",
                        "Frozen"
                    ]
                ].head(20)
            )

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

elif menu == "Control Flow":

    st.title("Control Flow Streamlit")

    if df is not None:

        st.subheader("Percabangan If dan Else")

        rata_fresh = df["Fresh"].mean()

        st.write(
            f"Rata-rata pengeluaran Fresh: {rata_fresh:,.2f}"
        )

        if rata_fresh > 10000:
            st.success(
                "Rata-rata pengeluaran Fresh lebih dari 10.000."
            )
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
            value=int(df["Fresh"].median())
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
                "Minimal pengeluaran Milk:",
                min_value=0,
                value=1000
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

elif menu == "Tentang Dataset":

    st.title("Tentang Wholesale Customer Dataset")

    st.write(
        """
        Wholesale Customer Dataset digunakan untuk
        mempelajari pola pengeluaran pelanggan grosir
        berdasarkan beberapa kategori produk.
        """
    )

    st.subheader("Penjelasan Atribut")

    penjelasan = {
        "Channel": "Jenis saluran pelanggan.",
        "Region": "Wilayah pelanggan.",
        "Fresh": "Pengeluaran untuk produk segar.",
        "Milk": "Pengeluaran untuk produk susu.",
        "Grocery": "Pengeluaran untuk bahan kebutuhan sehari-hari.",
        "Frozen": "Pengeluaran untuk produk beku.",
        "Detergents_Paper": "Pengeluaran untuk deterjen dan produk kertas.",
        "Delicassen": "Pengeluaran untuk produk delicatessen."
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

        st.bar_chart(
            df[
                [
                    "Fresh",
                    "Milk",
                    "Grocery",
                    "Frozen",
                    "Detergents_Paper",
                    "Delicassen"
                ]
            ].mean()
        )

# ==================================================
# 14. FOOTER
# ==================================================

st.sidebar.divider()

st.sidebar.caption(
    "Implementasi Streamlit | Wholesale Customer Dataset"
)
