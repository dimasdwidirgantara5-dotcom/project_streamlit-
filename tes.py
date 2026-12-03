import streamlit as st

st.title("My Streamlit App")
with st.form(key="my_form"):
    nama = st.text_input("Masukkan Nama Anda")
    jenis_kelamin = st.radio("Jenis Kelamin:", ["Laki-laki", "Perempuan"])
    submit = st.form_submit_button(label="kirim")