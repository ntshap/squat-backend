import streamlit as st
import cv2
import numpy as np
import mediapipe as mp
import time
from PIL import Image
from thresholds import get_thresholds_beginner, get_thresholds_pro
from enhanced_process_frame import EnhancedProcessFrame
from utils import get_mediapipe_pose


# --- Helper Functions ---
def get_available_cameras():
    """Check available camera indexes"""
    available_cameras = []
    # Check a reasonable number of camera indexes, typically 0-4
    for i in range(5):
        try:
            # Use CAP_DSHOW for DirectShow on Windows for better compatibility
            # For Linux/macOS, it might just be cv2.VideoCapture(i)
            cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
            if cap.isOpened():
                ret, _ = cap.read()
                if ret:  # Check if a frame can actually be read
                    available_cameras.append(i)
                cap.release()
        except Exception as e:
            # Log the error but don't stop the process
            print(f"Error checking camera {i}: {e}")
    return available_cameras


# Set page config
st.set_page_config(
    page_title="AI Personal Trainer - Squat Analysis",
    page_icon="💪",
    layout="wide"
)

# Title and description
st.title("AI Personal Trainer - Enhanced Squat Analysis")
st.markdown("""
Aplikasi ini menggunakan pembelajaran mesin untuk menganalisis bentuk squat Anda dan memberikan umpan balik waktu nyata.
Versi yang disempurnakan ini mencakup pelacakan kalori dan metrik efisiensi gerakan.
""")

# Sidebar for user settings
st.sidebar.header("Pengaturan")

# User weight input for calorie calculation
user_weight = st.sidebar.slider("Berat badan Anda (kg)", 40, 150, 70)

# Mode selection
mode = st.sidebar.radio("Pilih Mode", ["Beginner", "Pro"])

# Get appropriate thresholds based on mode
thresholds = get_thresholds_beginner() if mode == "Beginner" else get_thresholds_pro()

# Initialize MediaPipe Pose (once)
# Using a fixed model complexity for consistency
pose = get_mediapipe_pose(
    static_image_mode=False,
    model_complexity=2,
    smooth_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# Initialize the enhanced frame processor (once)
processor = EnhancedProcessFrame(thresholds=thresholds, flip_frame=True)

# Set processor's calorie calculator weight
if hasattr(processor, 'calorie_calculator'):
    processor.calorie_calculator.set_user_weight(user_weight)

# Main app functionality
st.header("Analisis Squat Langsung")

# Camera selection
available_cameras = get_available_cameras()
if not available_cameras:
    st.error("""
    Tidak ada kamera yang ditemukan! Harap periksa:
    1. Kamera terhubung dengan benar.
    2. Kamera tidak digunakan oleh aplikasi lain.
    3. Izin kamera diberikan.
    """)
    # st.stop() # Stop the app if no camera is found, or allow it to run without camera functionality

camera_index = None
if available_cameras:
    camera_index = st.selectbox(
        'Pilih Kamera',
        options=available_cameras,
        format_func=lambda x: f"Kamera {x}"
    )
else:
    st.warning("Tidak ada kamera yang tersedia untuk dipilih.")

# Create placeholders for video and stats
video_placeholder = st.empty()
stats_col1, stats_col2, stats_col3 = st.columns(3)

with stats_col1:
    correct_count_metric = st.metric("Squat Benar", 0)
    incorrect_count_metric = st.metric("Squat Salah", 0)

with stats_col2:
    calories_burned_metric = st.metric("Kalori Terbakar", "0.0 kcal")
    calories_per_rep_metric = st.metric("Kalori/Rep", "0.0 kcal")

with stats_col3:
    efficiency_score_metric = st.metric("Efisiensi Gerakan", "100%")
    # Placeholder for general textual feedback below metrics
    feedback_text_placeholder = st.empty()

# Button to start/stop the camera
if 'camera_running' not in st.session_state:
    st.session_state.camera_running = False

col_start_stop, col_dummy = st.columns([1, 4])
with col_start_stop:
    if st.button("Mulai Kamera", key="start_camera_btn",
                 disabled=st.session_state.camera_running or not available_cameras):
        st.session_state.camera_running = True
    if st.button("Stop Kamera", key="stop_camera_btn", disabled=not st.session_state.camera_running):
        st.session_state.camera_running = False

cap = None  # Initialize cap outside the loop

if st.session_state.camera_running and camera_index is not None:
    try:
        cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)  # Try with CAP_DSHOW for Windows
        # If it fails, try without (for Linux/macOS)
        if not cap.isOpened():
            cap = cv2.VideoCapture(camera_index)

        # Set camera properties for better quality and performance
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_FPS, 30)
        time.sleep(1)  # Give camera a moment to warm up

        if not cap.isOpened():
            st.error(
                f"Error: Tidak dapat membuka kamera {camera_index}. Harap periksa koneksi kamera Anda atau coba kamera lain.")
            st.session_state.camera_running = False  # Stop trying to run if camera fails
        else:
            st.success(f"Kamera {camera_index} berhasil dimulai!")
            while st.session_state.camera_running:
                ret, frame = cap.read()
                if not ret:
                    st.warning(
                        "Gagal mendapatkan frame dari kamera. Mungkin kamera terputus atau digunakan oleh aplikasi lain.")
                    st.session_state.camera_running = False  # Stop if no frame is read
                    break

                # Process the frame
                # The process method now returns the frame and a feedback string
                processed_frame, current_feedback = processor.process(frame, pose)

                # Convert BGR to RGB for display
                rgb_frame = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB)

                # Display the frame
                video_placeholder.image(rgb_frame, channels="RGB", use_column_width=True)

                # Update metrics
                correct_count_metric.metric("Squat Benar", processor.state_tracker['SQUAT_COUNT'])
                incorrect_count_metric.metric("Squat Salah", processor.state_tracker['IMPROPER_SQUAT'])
                calories_burned_metric.metric("Kalori Terbakar",
                                              f"{processor.state_tracker['TOTAL_CALORIES']:.1f} kcal")
                calories_per_rep_metric.metric("Kalori/Rep", f"{processor.state_tracker['CALORIES_PER_REP']:.2f}")
                efficiency_score_metric.metric("Efisiensi Gerakan",
                                               f"{processor.state_tracker['LAST_EFFICIENCY']:.0f}%")

                # Display dynamic feedback
                if current_feedback:
                    feedback_text_placeholder.info(f"Feedback: {current_feedback}")
                else:
                    feedback_text_placeholder.empty()  # Clear feedback if none is present

                # Add a small delay to reduce CPU usage
                time.sleep(0.01)

    except Exception as e:
        st.error(f"Terjadi kesalahan saat streaming kamera: {e}")
        st.session_state.camera_running = False
    finally:
        if cap is not None:
            cap.release()
            st.warning("Kamera dihentikan.")
            cap = None  # Ensure cap is reset after releasing
        video_placeholder.empty()  # Clear video placeholder
        feedback_text_placeholder.empty()  # Clear feedback

elif not st.session_state.camera_running:
    st.info("Klik 'Mulai Kamera' untuk memulai analisis squat Anda.")
    if cap is not None:
        cap.release()
        cap = None  # Ensure cap is reset when not running
    video_placeholder.empty()  # Clear video placeholder
    feedback_text_placeholder.empty()  # Clear feedback

# Additional information section in an expander
st.header("Tentang Versi yang Ditingkatkan Ini")
with st.expander("Klik untuk mempelajari lebih lanjut tentang fitur-fitur yang ditingkatkan"):
    st.markdown("""
    ### Peningkatan dalam Versi Ini:
    1.  **Model Pembelajaran Mesin yang Ditingkatkan**: Peningkatan akurasi deteksi pose menggunakan model yang lebih kompleks.
    2.  **Perhitungan Kalori**: Pelacakan kalori yang terbakar secara real-time selama latihan squat.
    3.  **Analisis Efisiensi Gerakan**: Evaluasi kehalusan dan konsistensi bentuk gerakan.
    4.  **Umpan Balik yang Dipersonalisasi**: Penyesuaian berdasarkan berat badan dan kinerja pengguna.

    ### Cara Kerjanya:
    Sistem ini menggunakan Jaringan Saraf Tiruan (CNN) yang ditingkatkan melalui estimasi pose MediaPipe,
    dikombinasikan dengan algoritma kustom untuk menganalisis bentuk squat, menghitung pengeluaran energi, dan memberikan
    umpan balik waktu nyata tentang teknik dan efisiensi.
    """)

    st.markdown("""
    #### Detail Teknis:
    -   **Estimasi Pose**: MediaPipe Pose dengan kompleksitas model yang ditingkatkan.
    -   **Analisis Bentuk**: Perhitungan sudut kustom dan algoritma pelacakan status.
    -   **Perhitungan Kalori**: Estimasi pengeluaran energi berbasis MET dengan deteksi intensitas.
    -   **Penilaian Efisiensi**: Analisis kehalusan lintasan menggunakan riwayat titik penanda.
    """)