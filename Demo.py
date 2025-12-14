import streamlit as st
import cv2
import os
from thresholds import get_thresholds_beginner, get_thresholds_pro
from enhanced_process_frame import EnhancedProcessFrame
from utils import get_mediapipe_pose
from calorie_calculator import CalorieCalculator # Ensure this is imported

# Set page config
st.set_page_config(
    page_title="AI Fitness Trainer: Squats Analysis",
    page_icon="💪",
    layout="wide"
)

# Title and description
st.title('AI Fitness Trainer: Squats Analysis')
st.markdown("""
    Selamat datang di AI Fitness Trainer Anda! Aplikasi ini menggunakan pembelajaran mesin untuk menganalisis gerakan squat Anda dan memberikan umpan balik yang berharga.
    Lihat demo di bawah untuk melihat bagaimana AI Fitness Trainer bekerja.
    """)

# Sidebar for global settings (weight, mode)
st.sidebar.header("Pengaturan Global")
user_weight = st.sidebar.slider("Berat badan Anda (kg)", 40, 150, 70, key='global_weight_slider')
mode = st.sidebar.radio("Pilih Mode", ["Beginner", "Pro"], key='global_mode_radio')

# --- Demo Video Section ---
st.header("Video Demo Analisis Squat")
st.markdown("Berikut adalah contoh video squat yang sudah dianalisis oleh AI Fitness Trainer kami.")

recorded_file = 'output_sample.mp4' # Pastikan file ini ada di root proyek Anda

# Placeholders for video and analysis results
video_col, metrics_col = st.columns([2, 1])

with video_col:
    if os.path.exists(recorded_file):
        st.video(recorded_file, format="video/mp4", start_time=0)
    else:
        st.warning(f"Video demo '{recorded_file}' tidak ditemukan. Harap pastikan file ada di direktori yang sama.")

# Untuk menampilkan hasil analisis untuk video demo, secara ideal ini akan dimuat dari data yang sudah disimpan.
# Karena tidak ada data analisis yang disimpan, saya akan menampilkan nilai placeholder.
# Dalam aplikasi nyata, Anda akan memproses video ini sebelumnya dan menyimpan hasilnya, atau memiliki fungsi untuk menganalisisnya sekali.
with metrics_col:
    st.subheader("Hasil Analisis Demo")
    st.metric("Squat Benar", "10") # Contoh nilai
    st.metric("Squat Salah", "0")  # Contoh nilai
    st.metric("Kalori Terbakar", "50.5 kcal") # Contoh nilai
    st.metric("Efisiensi Gerakan", "95%") # Contoh nilai
    st.info("Catatan: Metrik ini adalah contoh hasil analisis dari video demo.")

st.markdown("""
    Untuk analisis squat secara real-time dengan kamera Anda atau mengunggah video Anda sendiri,
    silakan gunakan menu 'Live Stream' atau 'Upload Video' di bilah sisi kiri.
    """)

with st.expander("Pelajari Lebih Lanjut Tentang AI Fitness Trainer"):
    st.markdown("""
        ### Apa itu AI Fitness Trainer?
        AI Fitness Trainer adalah aplikasi yang menggunakan teknologi pembelajaran mesin untuk menganalisis gerakan olahraga Anda
        dan memberikan umpan balik real-time untuk membantu meningkatkan teknik dan mencegah cedera.

        ### Teknologi yang Digunakan
        -   **MediaPipe**: Framework untuk deteksi pose tubuh.
        -   **Jaringan Saraf Tiruan Konvolusional (CNN)**: Model pembelajaran mesin untuk analisis gerakan.
        -   **Computer Vision**: Teknologi untuk memproses dan menganalisis gambar dan video.

        ### Fitur Utama
        -   Deteksi dan analisis gerakan squat secara real-time.
        -   Feedback tentang postur dan teknik.
        -   Penghitungan repetisi yang benar dan salah.
        -   Perhitungan kalori yang terbakar.
        -   Analisis efisiensi gerakan.

        ### Cara Menggunakan
        1.  Pilih mode "Pemula" atau "Pro" di sidebar.
        2.  Masukkan berat badan Anda untuk perhitungan kalori yang akurat.
        3.  Gunakan halaman "Live Stream" untuk analisis real-time dengan kamera.
        4.  Gunakan halaman "Upload Video" untuk menganalisis video yang sudah direkam.
        """)