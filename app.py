import streamlit as st
import pandas as pd
import numpy as np
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier

# 1. Konfigurasi halaman
st.set_page_config(page_title="Sentimen Ulasan Film", layout="wide")

# 2. Fungsi pembersihan teks
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    return text

# 3. Muat dan latih model (cache agar tidak diulang tiap interaksi)
@st.cache_resource
def load_and_train_models():
    # Muat data
    df = pd.read_csv("imdb_tvshows.csv")
    if 'Unnamed: 0' in df.columns:
        df = df.drop(columns=['Unnamed: 0'])
    # Definisikan label sentimen: rating >=7 positif, else negatif:contentReference[oaicite:9]{index=9}.
    df['sentiment'] = df['Rating (out of 10)'].apply(lambda x: 1 if x >= 7 else 0)
    # Bersihkan teks
    df['Review_clean'] = df['Review'].astype(str).apply(clean_text)
    # Vektorisasi teks dengan TF-IDF
    vectorizer = TfidfVectorizer(stop_words='english', max_features=5000)
    X = vectorizer.fit_transform(df['Review_clean'])
    y = df['sentiment'].values
    # Latih model SVM dan Random Forest
    svm_model = LinearSVC(random_state=42, max_iter=5000)
    rf_model = RandomForestClassifier(random_state=42)
    svm_model.fit(X, y)
    rf_model.fit(X, y)
    return vectorizer, svm_model, rf_model

vectorizer, svm_model, rf_model = load_and_train_models()

# 4. Antarmuka pengguna
st.title("Analisis Sentimen Ulasan Film")
st.write("Masukkan teks ulasan di bawah ini dan pilih model untuk memprediksi sentimen ulasannya.")

# Input dan pilihan model
review_input = st.text_area("Masukkan ulasan film:", height=150)
model_choice = st.selectbox("Pilih model:", ("SVM", "Random Forest"))

# Tombol prediksi
if st.button("Prediksi"):
    if not review_input.strip():
        st.warning("Silakan masukkan teks ulasan terlebih dahulu.")
    else:
        # Proses input
        review_clean = clean_text(review_input)
        X_input = vectorizer.transform([review_clean])
        # Prediksi berdasarkan model terpilih
        if model_choice == "SVM":
            pred = svm_model.predict(X_input)[0]
        else:
            pred = rf_model.predict(X_input)[0]
        # Tampilkan hasil
        if pred == 1:
            st.success("Sentimen Positif")
        else:
            st.error("Sentimen Negatif")
