import cv2
import streamlit as st
import mediapipe as mp
import os
import sys
import time

BASE_DIR = os.path.abspath(os.path.join(__file__, '../../'))
sys.path.append(BASE_DIR)

from utils import get_mediapipe_pose, draw_text  # Pastikan draw_text diimpor dari utils
from enhanced_process_frame import EnhancedProcessFrame  # Menggunakan EnhancedProcessFrame
from thresholds import get_thresholds_beginner, get_thresholds_pro
from calorie_calculator import CalorieCalculator  # Mengimpor calorie calculator


# --- Helper Functions ---
def get_available_cameras():
    """Check available camera indexes"""
    available_cameras = []
    for i in range(5):  # Check a reasonable number of camera indexes
        try:
            cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)  # Coba DirectShow backend untuk Windows
            if cap.isOpened():
                ret, _ = cap.read()
                if ret:  # Pastikan bisa membaca frame
                    available_cameras.append(i)
                cap.release()
        except Exception as e:
            print(f"Error checking camera {i}: {e}")  # Log error tapi jangan hentikan proses
    return available_cameras


def main():
    st.title('AI Fitness Trainer: Analisis Squat Langsung')
    st.markdown(
        "Gunakan kamera Anda untuk mendapatkan umpan balik real-time tentang bentuk squat Anda, termasuk metrik kalori dan efisiensi.")

    # Sidebar for global settings (weight, mode) - diambil dari 🏠️_Demo.py untuk konsistensi
    st.sidebar.header("Pengaturan")
    user_weight = st.sidebar.slider("Berat badan Anda (kg)", 40, 150, 70, key='live_weight_slider')
    mode = st.sidebar.radio('Pilih Mode', ['Beginner', 'Pro'], horizontal=True, key='live_mode_radio')

    # Get available cameras
    available_cameras = get_available_cameras()

    camera_index = None
    if not available_cameras:
        st.error("""
        Tidak ada kamera yang ditemukan! Harap periksa:
        1. Kamera terhubung dengan benar.
        2. Kamera tidak digunakan oleh aplikasi lain.
        3. Izin kamera diberikan.
        """)
    else:
        camera_index = st.selectbox(
            'Pilih Kamera',
            options=available_cameras,
            format_func=lambda x: f"Kamera {x}",
            key='live_camera_select'
        )

    # Set thresholds based on mode
    thresholds = get_thresholds_beginner() if mode == 'Beginner' else get_thresholds_pro()

    # Initialize pose detection and frame processor
    try:
        # Gunakan EnhancedProcessFrame untuk live stream
        process_frame_obj = EnhancedProcessFrame(thresholds=thresholds,
                                                 flip_frame=True)  # Menggunakan nama objek yang berbeda
        process_frame_obj.calorie_calculator.set_user_weight(user_weight)  # Set berat badan pengguna
        pose = get_mediapipe_pose()
        st.success("Deteksi pose berhasil diinisialisasi!")
    except Exception as e:
        st.error(f"Error saat menginisialisasi deteksi pose: {str(e)}")
        return

    # Create a button to start/stop the camera
    if 'live_camera_on' not in st.session_state:
        st.session_state.live_camera_on = False

    col1, col2 = st.columns(2)
    with col1:
        if st.button('Mulai Kamera' if not st.session_state.live_camera_on else 'Stop Kamera', key='toggle_live_camera',
                     disabled=(camera_index is None)):
            st.session_state.live_camera_on = not st.session_state.live_camera_on
            # Reset counters saat kamera dihentikan atau dimulai
            if not st.session_state.live_camera_on:
                process_frame_obj.calorie_calculator.reset_tracking()  # Reset untuk sesi berikutnya
                # Reset state_tracker manual agar tampilan metrik di UI kembali 0
                process_frame_obj.state_tracker['SQUAT_COUNT'] = 0
                process_frame_obj.state_tracker['IMPROPER_SQUAT'] = 0
                process_frame_obj.state_tracker['TOTAL_CALORIES'] = 0.0
                process_frame_obj.state_tracker['CALORIES_PER_REP'] = 0.0
                process_frame_obj.state_tracker['LAST_EFFICIENCY'] = 100.0
                st.info("Kamera dihentikan. Metrik direset.")
            else:
                st.info("Kamera dimulai.")

    # Placeholder untuk video feed
    video_placeholder = st.empty()

    # Placeholders untuk metrik (diatur dalam kolom)
    stats_col1, stats_col2, stats_col3 = st.columns(3)
    correct_count_metric = stats_col1.metric("Squat Benar", 0)
    incorrect_count_metric = stats_col1.metric("Squat Salah", 0)
    calories_burned_metric = stats_col2.metric("Kalori Terbakar", "0.0 kcal")
    calories_per_rep_metric = stats_col2.metric("Kalori/Rep", "0.0 kcal")
    efficiency_score_metric = stats_col3.metric("Efisiensi Gerakan", "100%")

    # Placeholder untuk textual feedback (tambahan)
    feedback_text_placeholder = st.empty()

    cap = None  # Inisialisasi cap di luar loop

    if st.session_state.live_camera_on and camera_index is not None:
        try:
            # Inisialisasi video capture dengan DirectShow backend (percobaan utama)
            cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
            # Fallback jika DirectShow gagal (misalnya, Linux/macOS)
            if not cap.isOpened():
                cap = cv2.VideoCapture(camera_index)

            # Set properti kamera
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            cap.set(cv2.CAP_PROP_FPS, 30)

            # Tambahkan penundaan kecil untuk memastikan kamera diinisialisasi
            time.sleep(1)

            if not cap.isOpened():
                st.error(f"""
                Tidak dapat membuka kamera {camera_index}. Harap periksa:
                1. Koneksi kamera
                2. Kamera tidak digunakan oleh aplikasi lain
                3. Coba pilih kamera yang berbeda
                """)
                st.session_state.live_camera_on = False  # Hentikan percobaan jika kamera gagal
                return

            st.success("Kamera berhasil dimulai!")

            while st.session_state.live_camera_on:
                # Baca frame dari kamera
                ret, frame = cap.read()
                if not ret:
                    st.warning("Gagal mendapatkan frame dari kamera. Menghentikan stream.")
                    st.session_state.live_camera_on = False
                    break

                # Proses frame
                try:
                    # Konversi BGR ke RGB
                    # Metode `process` mengembalikan frame yang sudah digambar dan string feedback
                    processed_frame, current_feedback = process_frame_obj.process(frame, pose)

                    # Tampilkan frame
                    video_placeholder.image(processed_frame, channels="RGB", use_column_width=True)

                    # Perbarui metrik
                    correct_count_metric.metric("Squat Benar", process_frame_obj.state_tracker['SQUAT_COUNT'])
                    incorrect_count_metric.metric("Squat Salah", process_frame_obj.state_tracker['IMPROPER_SQUAT'])
                    calories_burned_metric.metric("Kalori Terbakar",
                                                  f"{process_frame_obj.state_tracker['TOTAL_CALORIES']:.1f} kcal")
                    calories_per_rep_metric.metric("Kalori/Rep",
                                                   f"{process_frame_obj.state_tracker['CALORIES_PER_REP']:.2f}")
                    efficiency_score_metric.metric("Efisiensi Gerakan",
                                                   f"{process_frame_obj.state_tracker['LAST_EFFICIENCY']:.0f}%")

                    # Tampilkan feedback real-time di placeholder
                    if current_feedback:
                        feedback_text_placeholder.info(f"Feedback: {current_feedback}")
                    else:
                        feedback_text_placeholder.empty()

                    # Tambahkan penundaan kecil untuk mengurangi penggunaan CPU
                    time.sleep(0.01)

                except Exception as e:
                    st.error(f"Error saat memproses frame: {str(e)}")
                    st.session_state.live_camera_on = False
                    break

            # Lepaskan kamera setelah selesai
            if cap is not None:
                cap.release()
            st.warning("Kamera dihentikan.")

        except Exception as e:
            st.error(f"""
            Terjadi kesalahan kamera: {str(e)}

            Penyelesaian masalah:
            1. Coba pilih kamera yang berbeda
            2. Mulai ulang aplikasi
            3. Periksa apakah kamera berfungsi di aplikasi lain
            4. Verifikasi driver kamera sudah diperbarui
            """)
            st.session_state.live_camera_on = False  # Pastikan status mati saat terjadi error

    else:
        video_placeholder.info("Klik 'Mulai Kamera' untuk memulai analisis.")
        if cap is not None:
            cap.release()
            cap = None  # Pastikan cap direset saat tidak berjalan
        # Hapus metrik saat kamera mati
        correct_count_metric.metric("Squat Benar", 0)
        incorrect_count_metric.metric("Squat Salah", 0)
        calories_burned_metric.metric("Kalori Terbakar", "0.0 kcal")
        calories_per_rep_metric.metric("Kalori/Rep", "0.0 kcal")
        efficiency_score_metric.metric("Efisiensi Gerakan", "100%")
        feedback_text_placeholder.empty()

    # Help section
    with st.expander("Butuh Bantuan?"):
        st.markdown("""
        **Langkah-langkah Penyelesaian Masalah:**
        1. Pastikan kamera Anda terhubung dengan benar.
        2. Coba cabut dan colokkan kembali kamera Anda.
        3. Periksa apakah kamera berfungsi di aplikasi lain.
        4. Perbarui driver kamera Anda.
        5. Pastikan tidak ada aplikasi lain yang menggunakan kamera.
        6. Coba pilih kamera yang berbeda jika tersedia.
        7. Mulai ulang aplikasi.
        """)


if __name__ == "__main__":
    main()