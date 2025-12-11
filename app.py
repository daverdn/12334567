import streamlit as st
import joblib
import pandas as pd
import time 

# 1. Load Model (Model yang sudah dikompresi)
@st.cache_resource 
def load_model():
    # Coba load model, kalau gagal kasih error keras
    try:
        with st.spinner('Loading model super-compressed...'):
            time.sleep(1) 
            # PENTING: Pastikan nama file ini benar!
            model = joblib.load('random_forest_model_compressed.pkl')
            return model
    except FileNotFoundError:
        st.error("ERROR KRITIS: File 'random_forest_model_compressed.pkl' tidak ditemukan. Pastikan sudah menjalankan script kompresi!")
        return None
    except Exception as e:
        st.error(f"ERROR KRITIS: Model gagal di-load. Detail: {e}")
        return None

model = load_model()

# --- Urutan Fitur (WAJIB SAMA DENGAN SAAT TRAINING!) ---
FEATURE_COLUMNS = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age']

# --- KONFIGURASI TAMPILAN ---
st.set_page_config(page_title="Prediksi Diabetes - Streamlit", layout="wide")
st.title("🏥 Aplikasi Prediksi Diabetes Random Forest")
st.markdown("---")

# Cek Ketersediaan Model SEBELUM mencoba render input
if model is None:
    st.warning("Aplikasi tidak bisa berjalan. Model gagal di-load.")

else:
    st.header("Input Data Pasien")
    
    with st.form("prediction_form"):
        col1, col2 = st.columns(2)
        
        # Ambil input data
        with col1:
            st.subheader("Informasi Utama")
            Glucose = st.number_input('Glukosa (mg/dL)', min_value=0.0, max_value=250.0, value=100.0)
            BloodPressure = st.number_input('Tekanan Darah (mmHg)', min_value=0.0, max_value=120.0, value=70.0)
            SkinThickness = st.number_input('Ketebalan Kulit (mm)', min_value=0.0, max_value=100.0, value=20.0)
            
        with col2:
            st.subheader("Data Tambahan")
            Insulin = st.number_input('Insulin (mu/mL)', min_value=0.0, max_value=850.0, value=100.0)
            BMI = st.number_input('BMI', min_value=0.0, max_value=70.0, value=25.0)
            DiabetesPedigreeFunction = st.number_input('DPF', min_value=0.0, max_value=2.5, value=0.3)
            Age = st.number_input('Umur (tahun)', min_value=1, max_value=120, value=30)
            
        st.markdown("---")
        submit_button = st.form_submit_button("Prediksi Hasil")

    # Logika Prediksi
    if submit_button:
        with st.spinner('Menganalisis data...'):
            time.sleep(1.5) 
            
            # Susun input data sesuai urutan kolom
            input_data = [
                Glucose, BloodPressure, SkinThickness, Insulin, 
                BMI, DiabetesPedigreeFunction, Age
            ]
            
            # Buat DataFrame, ini langkah krusial agar model menerima format yang benar
            final_features = pd.DataFrame([input_data], columns=FEATURE_COLUMNS, dtype='float64')

            # --- BAGIAN KRITIS (Tempat Error Lo) ---
            # Kita pastikan model ada sebelum memanggil predict
            if model is not None:
                try:
                    # Lakukan Prediksi
                    prediction = model.predict(final_features)[0]
                    prediction_proba = model.predict_proba(final_features)[0]
                    # --- BAGIAN KRITIS SELESAI ---

                    st.subheader("📊 Hasil Analisis")
                    
                    if prediction == 1:
                        st.error(f"Prediksi: **BERDIAMETER POSITIF** 🚨")
                        st.metric("Probabilitas Diabetes", f"{prediction_proba[1]*100:.2f}%")
                    else:
                        st.success(f"Prediksi: **BERDIAMETER NEGATIF** 👍")
                        st.metric("Probabilitas Tidak Diabetes", f"{prediction_proba[0]*100:.2f}%")
                    
                    st.info("Disclaimer: Hasil ini hanya prediksi model ML.")

                except Exception as e:
                    # Menangkap error saat prediksi untuk debugging
                    st.error(f"ERROR saat melakukan prediksi: Model lo bermasalah dengan input. Detail: {e}")
                    # Tampilkan struktur data yang masuk buat debugging
                    st.json({'Input Data Shape': final_features.shape, 'Input Columns': list(final_features.columns)})