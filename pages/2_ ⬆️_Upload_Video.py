import av
import os
import sys
import streamlit as st
import cv2
import tempfile

BASE_DIR = os.path.abspath(os.path.join(__file__, '../../'))
sys.path.append(BASE_DIR)

from utils import get_mediapipe_pose, draw_text  # Pastikan draw_text diimpor
from enhanced_process_frame import EnhancedProcessFrame  # Menggunakan EnhancedProcessFrame
from thresholds import get_thresholds_beginner, get_thresholds_pro
from calorie_calculator import CalorieCalculator  # Mengimpor calorie calculator

st.title('AI Fitness Trainer: Analisis Squat Video')
st.markdown(
    "Unggah video squat Anda untuk mendapatkan analisis detail, termasuk hitungan, kalori, dan efisiensi gerakan.")

# Sidebar for global settings (weight, mode)
st.sidebar.header("Pengaturan")
user_weight = st.sidebar.slider("Berat badan Anda (kg)", 40, 150, 70, key='upload_weight_slider')
mode = st.sidebar.radio('Pilih Mode', ['Beginner', 'Pro'], horizontal=True, key='upload_mode_radio')

thresholds = None

if mode == 'Beginner':
    thresholds = get_thresholds_beginner()
elif mode == 'Pro':
    thresholds = get_thresholds_pro()

# Initialize process_frame with enhanced features
upload_process_frame = EnhancedProcessFrame(thresholds=thresholds)
upload_process_frame.calorie_calculator.set_user_weight(user_weight)  # Set berat badan pengguna

# Initialize MediaPipe pose solution
pose = get_mediapipe_pose()

download = None

if 'download' not in st.session_state:
    st.session_state['download'] = False

output_video_file = f'output_recorded.mp4'

# Pastikan file output dihapus sebelum memulai upload baru
if os.path.exists(output_video_file):
    os.remove(output_video_file)

with st.form('Unggah Video', clear_on_submit=True):
    up_file = st.file_uploader("Unggah Video Anda", ['mp4', 'mov', 'avi'])
    uploaded = st.form_submit_button("Analisis Video")

stframe = st.empty()

ip_vid_str = '<p style="font-family:Helvetica; font-weight: bold; font-size: 16px;">Video Input</p>'
warning_str = '<p style="font-family:Helvetica; font-weight: bold; color: Red; font-size: 17px;">Harap Unggah Video terlebih dahulu!!!</p>'

warn = st.empty()
download_button = st.empty()

# Placeholders untuk metrik di bawah area pemrosesan video
metric_cols = st.columns(3)
correct_count_metric = metric_cols[0].metric("Squat Benar", 0)
incorrect_count_metric = metric_cols[0].metric("Squat Salah", 0)
calories_burned_metric = metric_cols[1].metric("Kalori Terbakar", "0.0 kcal")
calories_per_rep_metric = metric_cols[1].metric("Kalori/Rep", "0.0 kcal")
efficiency_score_metric = metric_cols[2].metric("Efisiensi Gerakan Rata-rata", "100%")  # Ubah nama agar lebih jelas

if up_file and uploaded:
    download_button.empty()
    tfile = tempfile.NamedTemporaryFile(delete=False)

    try:
        warn.empty()
        tfile.write(up_file.read())
        tfile.close()  # Tutup handle file sebelum meneruskan nama ke OpenCV

        vf = cv2.VideoCapture(tfile.name)

        # ---------------------  Tulis frame video yang diproses. --------------------
        fps = int(vf.get(cv2.CAP_PROP_FPS))
        width = int(vf.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(vf.get(cv2.CAP_PROP_FRAME_HEIGHT))
        frame_size = (width, height)
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # Gunakan codec 'mp4v' untuk MP4
        video_output = cv2.VideoWriter(output_video_file, fourcc, fps, frame_size)
        # -----------------------------------------------------------------------------

        st.sidebar.markdown(ip_vid_str, unsafe_allow_html=True)
        st.sidebar.video(tfile.name)  # Tampilkan video input di sidebar

        # Reset status prosesor untuk analisis video baru
        upload_process_frame.calorie_calculator.reset_tracking()
        upload_process_frame.state_tracker['SQUAT_COUNT'] = 0
        upload_process_frame.state_tracker['IMPROPER_SQUAT'] = 0
        upload_process_frame.state_tracker['TOTAL_CALORIES'] = 0.0
        upload_process_frame.state_tracker['CALORIES_PER_REP'] = 0.0
        upload_process_frame.state_tracker['LAST_EFFICIENCY'] = 100.0
        upload_process_frame.landmarks_history = []  # Bersihkan riwayat untuk efisiensi

        frame_count = 0
        total_efficiency = 0

        progress_bar = st.progress(0)
        status_text = st.empty()

        while vf.isOpened():
            ret, frame = vf.read()
            if not ret:
                break

            # Konversi frame dari BGR ke RGB sebelum memprosesnya.
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # Proses frame untuk mendapatkan frame yang digambar dan feedback (feedback tidak digunakan di sini)
            out_frame_rgb, _ = upload_process_frame.process(frame_rgb, pose)

            stframe.image(out_frame_rgb, channels="RGB", use_column_width=True)
            video_output.write(out_frame_rgb[..., ::-1])  # Konversi kembali ke BGR untuk penulisan

            # Perbarui metrik secara dinamis selama pemrosesan
            correct_count_metric.metric("Squat Benar", upload_process_frame.state_tracker['SQUAT_COUNT'])
            incorrect_count_metric.metric("Squat Salah", upload_process_frame.state_tracker['IMPROPER_SQUAT'])
            calories_burned_metric.metric("Kalori Terbakar",
                                          f"{upload_process_frame.state_tracker['TOTAL_CALORIES']:.1f} kcal")
            calories_per_rep_metric.metric("Kalori/Rep",
                                           f"{upload_process_frame.state_tracker['CALORIES_PER_REP']:.2f}")

            # Akumulasikan efisiensi untuk rata-rata
            if upload_process_frame.state_tracker['LAST_EFFICIENCY'] is not None:
                total_efficiency += upload_process_frame.state_tracker['LAST_EFFICIENCY']
                frame_count += 1

            # Perbarui progress bar
            current_frame_pos = vf.get(cv2.CAP_PROP_POS_FRAMES)
            total_frames = vf.get(cv2.CAP_PROP_FRAME_COUNT)
            progress = int(current_frame_pos / total_frames * 100)
            progress_bar.progress(progress)
            status_text.text(f"Memproses frame: {int(current_frame_pos)}/{int(total_frames)}")

        vf.release()
        video_output.release()
        progress_bar.empty()
        status_text.empty()
        stframe.empty()
        st.sidebar.empty()  # Bersihkan video input dari sidebar

        # Hitung efisiensi rata-rata akhir setelah memproses seluruh video
        avg_efficiency = total_efficiency / frame_count if frame_count > 0 else 100
        efficiency_score_metric.metric("Efisiensi Gerakan Rata-rata", f"{avg_efficiency:.0f}%")

        st.success("Analisis video selesai!")

    except AttributeError:
        warn.markdown(warning_str, unsafe_allow_html=True)
    except Exception as e:
        st.error(f"Terjadi kesalahan saat memproses video: {e}")
    finally:
        if os.path.exists(tfile.name):
            os.remove(tfile.name)  # Bersihkan file temp

# Tampilkan tombol download jika video output ada
if os.path.exists(output_video_file):
    with open(output_video_file, 'rb') as op_vid:
        download = download_button.download_button(
            'Unduh Video yang Dianalisis',
            data=op_vid,
            file_name='output_analyzed_squat.mp4',
            mime='video/mp4'
        )

    if download:
        st.session_state['download'] = True

# Bersihkan file video output setelah diunduh
if os.path.exists(output_video_file) and st.session_state['download']:
    os.remove(output_video_file)
    st.session_state['download'] = False
    download_button.empty()
    st.success("Video berhasil diunduh dan file sementara dihapus.")