import time
import cv2
import numpy as np
from utils import find_angle, get_landmark_features, draw_text, draw_dotted_line  # Pastikan draw_text diimpor
from calorie_calculator import CalorieCalculator


class EnhancedProcessFrame:
    def __init__(self, thresholds, flip_frame=False):

        # Set apakah frame harus dibalik atau tidak.
        self.flip_frame = flip_frame

        # Thresholds dari mode (Beginner/Pro)
        self.thresholds = thresholds

        # Tipe font untuk teks
        self.font = cv2.FONT_HERSHEY_SIMPLEX

        # Tipe garis
        self.linetype = cv2.LINE_AA

        # Radius untuk menggambar busur (angles)
        self.radius = 20

        # Warna dalam format BGR.
        self.COLORS = {
            'blue': (0, 127, 255),
            'red': (255, 50, 50),
            'green': (0, 255, 127),
            'light_green': (100, 233, 127),
            'yellow': (255, 255, 0),
            'magenta': (255, 0, 255),
            'white': (255, 255, 255),
            'cyan': (0, 255, 255),
            'light_blue': (102, 204, 255)
        }

        # Kamus untuk menyimpan fitur-fitur landmark yang berbeda.
        self.dict_features = {}
        self.left_features = {
            'shoulder': 11, 'elbow': 13, 'wrist': 15,
            'hip': 23, 'knee': 25, 'ankle': 27, 'foot': 31
        }
        self.right_features = {
            'shoulder': 12, 'elbow': 14, 'wrist': 16,
            'hip': 24, 'knee': 26, 'ankle': 28, 'foot': 32
        }
        self.dict_features['left'] = self.left_features
        self.dict_features['right'] = self.right_features
        self.dict_features['nose'] = 0

        # Inisialisasi kalkulator kalori
        self.calorie_calculator = CalorieCalculator()

        # Untuk melacak riwayat landmark (untuk efisiensi gerakan)
        self.landmarks_history = []
        self.max_history_length = 30  # Contoh: simpan 30 frame terakhir

        # Untuk melacak counter dan berbagi status di dalam dan di luar callback.
        self.state_tracker = {
            'state_seq': [],  # Urutan status squat (s1, s2, s3)

            'start_inactive_time': time.perf_counter(),  # Waktu mulai tidak aktif (samping)
            'start_inactive_time_front': time.perf_counter(),  # Waktu mulai tidak aktif (depan)
            'INACTIVE_TIME': 0.0,  # Durasi tidak aktif (samping)
            'INACTIVE_TIME_FRONT': 0.0,  # Durasi tidak aktif (depan)

            # Flags untuk menampilkan teks feedback di frame:
            # 0 --> Bend Backwards, 1 --> Bend Forward, 2 --> Keep shin straight, 3 --> Deep squat
            'DISPLAY_TEXT': np.full((4,), False),
            'COUNT_FRAMES': np.zeros((4,), dtype=np.int64),  # Counter untuk berapa lama feedback ditampilkan

            'LOWER_HIPS': False,  # Flag untuk feedback 'LOWER YOUR HIPS'

            'INCORRECT_POSTURE': False,  # Flag apakah postur saat ini salah

            'prev_state': None,  # Status squat sebelumnya
            'curr_state': None,  # Status squat saat ini

            'SQUAT_COUNT': 0,  # Jumlah squat yang benar
            'IMPROPER_SQUAT': 0,  # Jumlah squat yang salah

            # Pelacakan kalori dan efisiensi
            'TOTAL_CALORIES': 0.0,
            'CALORIES_PER_REP': 0.0,
            'LAST_EFFICIENCY': 100.0,
            'CURRENT_FEEDBACK': ""  # Untuk feedback tekstual yang dikirim ke Streamlit UI
        }

        # Peta ID feedback ke pesan, posisi, dan warna
        self.FEEDBACK_ID_MAP = {
            0: ('BEND BACKWARDS', 215, (0, 153, 255)),
            1: ('BEND FORWARD', 215, (0, 153, 255)),
            2: ('KNEE FALLING OVER TOE', 170, (255, 80, 80)),
            3: ('SQUAT TOO DEEP', 125, (255, 80, 80))
        }

    def _get_state(self, knee_angle):
        """Menentukan status squat berdasarkan sudut lutut vertikal."""
        knee = None
        if self.thresholds['HIP_KNEE_VERT']['NORMAL'][0] <= knee_angle <= self.thresholds['HIP_KNEE_VERT']['NORMAL'][1]:
            knee = 1  # Status 1: Posisi berdiri/atas
        elif self.thresholds['HIP_KNEE_VERT']['TRANS'][0] <= knee_angle <= self.thresholds['HIP_KNEE_VERT']['TRANS'][1]:
            knee = 2  # Status 2: Transisi (menurun atau menaik)
        elif self.thresholds['HIP_KNEE_VERT']['PASS'][0] <= knee_angle <= self.thresholds['HIP_KNEE_VERT']['PASS'][1]:
            knee = 3  # Status 3: Posisi squat dalam/bawah
        return f's{knee}' if knee else None

    def _update_state_sequence(self, state):
        """Memperbarui urutan status untuk deteksi repetisi."""
        if state == 's2':
            if (('s3' not in self.state_tracker['state_seq']) and (self.state_tracker['state_seq'].count('s2')) == 0) or \
                    (('s3' in self.state_tracker['state_seq']) and (self.state_tracker['state_seq'].count('s2') == 1)):
                self.state_tracker['state_seq'].append(state)
        elif state == 's3':
            if (state not in self.state_tracker['state_seq']) and 's2' in self.state_tracker['state_seq']:
                self.state_tracker['state_seq'].append(state)

    def _show_feedback_on_frame(self, frame, c_frame, dict_maps, lower_hips_disp):
        """Menggambar pesan feedback postur langsung di frame."""
        if lower_hips_disp:
            draw_text(
                frame,
                'LOWER YOUR HIPS',
                pos=(30, 80),  # Posisi di kiri atas
                text_color=(0, 0, 0),
                font_scale=0.6,
                text_color_bg=(255, 255, 0)  # Kuning
            )

        for idx in np.where(c_frame)[0]:
            draw_text(
                frame,
                dict_maps[idx][0],
                pos=(30, dict_maps[idx][1]),  # Posisi berdasarkan map ID
                text_color=(255, 255, 230),
                font_scale=0.6,
                text_color_bg=dict_maps[idx][2]
            )
        return frame

    def _determine_text_feedback_for_streamlit(self, c_frame, dict_maps, lower_hips_disp):
        """Menentukan pesan feedback gabungan untuk ditampilkan di Streamlit UI."""
        feedback_messages = []
        if lower_hips_disp:
            feedback_messages.append('LOWER YOUR HIPS')

        for idx in np.where(c_frame)[0]:
            feedback_messages.append(dict_maps[idx][0])

        if feedback_messages:
            # Prioritaskan feedback atau gabungkan
            if 'LOWER YOUR HIPS' in feedback_messages and len(feedback_messages) > 1:
                feedback_messages.remove('LOWER YOUR HIPS')
                return "LOWER YOUR HIPS & " + ", ".join(feedback_messages)
            elif 'KNEE FALLING OVER TOE' in feedback_messages:
                return 'KNEE FALLING OVER TOE'
            elif 'SQUAT TOO DEEP' in feedback_messages:
                return 'SQUAT TOO DEEP'
            else:
                return ", ".join(feedback_messages)
        return ""

    def process(self, frame: np.array, pose):
        """Memproses satu frame untuk analisis squat."""
        play_sound = None
        frame_height, frame_width, _ = frame.shape
        self.state_tracker['CURRENT_FEEDBACK'] = ""  # Reset feedback di awal setiap frame

        # Proses gambar untuk mendapatkan landmark pose.
        keypoints = pose.process(frame)

        if keypoints.pose_landmarks:
            ps_lm = keypoints.pose_landmarks

            # Dapatkan koordinat landmark penting
            nose_coord = get_landmark_features(ps_lm.landmark, self.dict_features, 'nose', frame_width, frame_height)
            left_shldr_coord, left_elbow_coord, left_wrist_coord, left_hip_coord, left_knee_coord, left_ankle_coord, left_foot_coord = \
                get_landmark_features(ps_lm.landmark, self.dict_features, 'left', frame_width, frame_height)
            right_shldr_coord, right_elbow_coord, right_wrist_coord, right_hip_coord, right_knee_coord, right_ankle_coord, right_foot_coord = \
                get_landmark_features(ps_lm.landmark, self.dict_features, 'right', frame_width, frame_height)

            # Hitung sudut offset (depan/samping kamera)
            offset_angle = find_angle(left_shldr_coord, right_shldr_coord, nose_coord)

            # Jika kamera tidak sejajar (pandangan depan)
            if offset_angle > self.thresholds['OFFSET_THRESH']:
                display_inactivity = False
                end_time = time.perf_counter()
                self.state_tracker['INACTIVE_TIME_FRONT'] += end_time - self.state_tracker['start_inactive_time_front']
                self.state_tracker['start_inactive_time_front'] = end_time

                if self.state_tracker['INACTIVE_TIME_FRONT'] >= self.thresholds['INACTIVE_THRESH']:
                    self.state_tracker['SQUAT_COUNT'] = 0
                    self.state_tracker['IMPROPER_SQUAT'] = 0
                    self.calorie_calculator.reset_tracking()
                    self.state_tracker['TOTAL_CALORIES'] = 0.0
                    self.state_tracker['CALORIES_PER_REP'] = 0.0
                    display_inactivity = True
                    self.state_tracker['CURRENT_FEEDBACK'] = "RESETTING COUNTERS (INACTIVITY)"

                # Gambar landmark untuk pandangan depan
                cv2.circle(frame, nose_coord, 7, self.COLORS['white'], -1)
                cv2.circle(frame, left_shldr_coord, 7, self.COLORS['yellow'], -1)
                cv2.circle(frame, right_shldr_coord, 7, self.COLORS['magenta'], -1)

                # Balik frame jika diperlukan (untuk selfie view)
                if self.flip_frame:
                    frame = cv2.flip(frame, 1)

                if display_inactivity:
                    play_sound = 'reset_counters'
                    self.state_tracker['INACTIVE_TIME_FRONT'] = 0.0
                    self.state_tracker['start_inactive_time_front'] = time.perf_counter()

                # Teks ini akan digambar di frame untuk feedback kamera
                draw_text(
                    frame,
                    'KAMERA TIDAK SEJAJAR!!!',
                    pos=(30, frame_height - 60),
                    text_color=(255, 255, 230),
                    font_scale=0.65,
                    text_color_bg=(255, 153, 0),
                )
                draw_text(
                    frame,
                    f'SUDUT OFFSET: {offset_angle}',
                    pos=(30, frame_height - 30),
                    text_color=(255, 255, 230),
                    font_scale=0.65,
                    text_color_bg=(255, 153, 0),
                )
                self.state_tracker['CURRENT_FEEDBACK'] = f"KAMERA TIDAK SEJAJAR! Sudut Offset: {offset_angle:.0f}°"

                # Reset inactivity times for side view.
                self.state_tracker['start_inactive_time'] = time.perf_counter()
                self.state_tracker['INACTIVE_TIME'] = 0.0
                self.state_tracker['prev_state'] = None
                self.state_tracker['curr_state'] = None

            # Jika kamera sejajar dengan benar (pandangan samping)
            else:
                self.state_tracker['INACTIVE_TIME_FRONT'] = 0.0
                self.state_tracker['start_inactive_time_front'] = time.perf_counter()

                # Tentukan sisi mana yang menghadap kamera
                dist_l_sh_hip = abs(left_foot_coord[1] - left_shldr_coord[1])
                dist_r_sh_hip = abs(right_foot_coord[1] - right_shldr_coord[1])

                shldr_coord = None;
                elbow_coord = None;
                wrist_coord = None
                hip_coord = None;
                knee_coord = None;
                ankle_coord = None;
                foot_coord = None
                multiplier = 1  # Digunakan untuk arah busur sudut

                if dist_l_sh_hip > dist_r_sh_hip:  # Sisi kiri lebih terlihat
                    shldr_coord, elbow_coord, wrist_coord = left_shldr_coord, left_elbow_coord, left_wrist_coord
                    hip_coord, knee_coord, ankle_coord, foot_coord = left_hip_coord, left_knee_coord, left_ankle_coord, left_foot_coord
                    multiplier = -1  # Balik arah busur untuk sisi kiri
                else:  # Sisi kanan lebih terlihat
                    shldr_coord, elbow_coord, wrist_coord = right_shldr_coord, right_elbow_coord, right_wrist_coord
                    hip_coord, knee_coord, ankle_coord, foot_coord = right_hip_coord, right_knee_coord, right_ankle_coord, right_foot_coord

                # Simpan landmark untuk perhitungan efisiensi gerakan
                if len(self.landmarks_history) >= self.max_history_length:
                    self.landmarks_history.pop(0)
                self.landmarks_history.append((knee_coord[0], knee_coord[1]))

                # Hitung sudut vertikal di pinggul, lutut, dan pergelangan kaki
                hip_vertical_angle = find_angle(shldr_coord, np.array([hip_coord[0], 0]), hip_coord)
                cv2.ellipse(frame, hip_coord, (30, 30), angle=0, startAngle=-90,
                            endAngle=-90 + multiplier * hip_vertical_angle, color=self.COLORS['white'], thickness=3,
                            lineType=self.linetype)
                draw_dotted_line(frame, hip_coord, start=hip_coord[1] - 80, end=hip_coord[1] + 20,
                                 line_color=self.COLORS['blue'])

                knee_vertical_angle = find_angle(hip_coord, np.array([knee_coord[0], 0]), knee_coord)
                cv2.ellipse(frame, knee_coord, (20, 20), angle=0, startAngle=-90,
                            endAngle=-90 - multiplier * knee_vertical_angle, color=self.COLORS['white'], thickness=3,
                            lineType=self.linetype)
                draw_dotted_line(frame, knee_coord, start=knee_coord[1] - 50, end=knee_coord[1] + 20,
                                 line_color=self.COLORS['blue'])

                ankle_vertical_angle = find_angle(knee_coord, np.array([ankle_coord[0], 0]), ankle_coord)
                cv2.ellipse(frame, ankle_coord, (30, 30), angle=0, startAngle=-90,
                            endAngle=-90 + multiplier * ankle_vertical_angle, color=self.COLORS['white'], thickness=3,
                            lineType=self.linetype)
                draw_dotted_line(frame, ankle_coord, start=ankle_coord[1] - 50, end=ankle_coord[1] + 20,
                                 line_color=self.COLORS['blue'])

                # Gambar segmen tubuh
                cv2.line(frame, shldr_coord, elbow_coord, self.COLORS['light_blue'], 4, lineType=self.linetype)
                cv2.line(frame, wrist_coord, elbow_coord, self.COLORS['light_blue'], 4, lineType=self.linetype)
                cv2.line(frame, shldr_coord, hip_coord, self.COLORS['light_blue'], 4, lineType=self.linetype)
                cv2.line(frame, knee_coord, hip_coord, self.COLORS['light_blue'], 4, lineType=self.linetype)
                cv2.line(frame, ankle_coord, knee_coord, self.COLORS['light_blue'], 4, lineType=self.linetype)
                cv2.line(frame, ankle_coord, foot_coord, self.COLORS['light_blue'], 4, lineType=self.linetype)

                # Gambar titik landmark
                cv2.circle(frame, shldr_coord, 7, self.COLORS['yellow'], -1, lineType=self.linetype)
                cv2.circle(frame, elbow_coord, 7, self.COLORS['yellow'], -1, lineType=self.linetype)
                cv2.circle(frame, wrist_coord, 7, self.COLORS['yellow'], -1, lineType=self.linetype)
                cv2.circle(frame, hip_coord, 7, self.COLORS['yellow'], -1, lineType=self.linetype)
                cv2.circle(frame, knee_coord, 7, self.COLORS['yellow'], -1, lineType=self.linetype)
                cv2.circle(frame, ankle_coord, 7, self.COLORS['yellow'], -1, lineType=self.linetype)
                cv2.circle(frame, foot_coord, 7, self.COLORS['yellow'], -1, lineType=self.linetype)

                current_state = self._get_state(int(knee_vertical_angle))
                self.state_tracker['curr_state'] = current_state
                self._update_state_sequence(current_state)

                is_proper_form = not self.state_tracker['INCORRECT_POSTURE']
                _, total_calories, calories_per_rep = self.calorie_calculator.calculate_calories(
                    knee_angle=knee_vertical_angle, hip_angle=hip_vertical_angle,
                    is_proper_form=is_proper_form, repetition_count=self.state_tracker['SQUAT_COUNT']
                )
                self.state_tracker['TOTAL_CALORIES'] = total_calories
                self.state_tracker['CALORIES_PER_REP'] = calories_per_rep

                if len(self.landmarks_history) > 5:
                    efficiency = self.calorie_calculator.get_movement_efficiency(self.landmarks_history)
                    self.state_tracker['LAST_EFFICIENCY'] = efficiency

                # Hitung counters (Squat Correct/Incorrect)
                if current_state == 's1':  # Kembali ke posisi berdiri
                    if len(self.state_tracker['state_seq']) == 3 and not self.state_tracker['INCORRECT_POSTURE']:
                        self.state_tracker['SQUAT_COUNT'] += 1
                        play_sound = str(self.state_tracker['SQUAT_COUNT'])
                        self.state_tracker['CURRENT_FEEDBACK'] = "SQUAT BENAR!"
                    elif 's2' in self.state_tracker['state_seq'] and len(self.state_tracker['state_seq']) == 1:
                        self.state_tracker['IMPROPER_SQUAT'] += 1
                        play_sound = 'incorrect'
                        self.state_tracker['CURRENT_FEEDBACK'] = "SQUAT SALAH TERDETEKSI!"
                    elif self.state_tracker['INCORRECT_POSTURE']:
                        self.state_tracker['IMPROPER_SQUAT'] += 1
                        play_sound = 'incorrect'
                        self.state_tracker['CURRENT_FEEDBACK'] = "SQUAT SALAH TERDETEKSI!"

                    self.state_tracker['state_seq'] = []
                    self.state_tracker['INCORRECT_POSTURE'] = False

                else:  # Lakukan aksi feedback saat masih dalam gerakan squat
                    # Set DISPLAY_TEXT flags berdasarkan bentuk saat ini
                    self.state_tracker['DISPLAY_TEXT'][0] = hip_vertical_angle > self.thresholds['HIP_THRESH'][
                        1]  # Bend backwards
                    self.state_tracker['DISPLAY_TEXT'][1] = hip_vertical_angle < self.thresholds['HIP_THRESH'][0] and \
                                                            self.state_tracker['state_seq'].count(
                                                                's2') == 1  # Bend forward
                    self.state_tracker['DISPLAY_TEXT'][2] = ankle_vertical_angle > self.thresholds['ANKLE_THRESH'] and \
                                                            self.state_tracker['state_seq'].count(
                                                                's2') == 1  # Knee falling over toe
                    self.state_tracker['DISPLAY_TEXT'][3] = knee_vertical_angle > self.thresholds['KNEE_THRESH'][2] and \
                                                            self.state_tracker['state_seq'].count(
                                                                's2') == 1  # Squat too deep

                    if self.state_tracker['DISPLAY_TEXT'][2] or self.state_tracker['DISPLAY_TEXT'][3]:
                        self.state_tracker['INCORRECT_POSTURE'] = True

                    self.state_tracker['LOWER_HIPS'] = False
                    if self.thresholds['KNEE_THRESH'][0] <= knee_vertical_angle <= self.thresholds['KNEE_THRESH'][1] and \
                            self.state_tracker['state_seq'].count('s2') == 1:
                        self.state_tracker['LOWER_HIPS'] = True

                    # Dapatkan string feedback untuk Streamlit UI (placeholder)
                    self.state_tracker['CURRENT_FEEDBACK'] = self._determine_text_feedback_for_streamlit(
                        self.state_tracker['DISPLAY_TEXT'], self.FEEDBACK_ID_MAP, self.state_tracker['LOWER_HIPS']
                    )

                # Sesuaikan koordinat teks jika frame dibalik (untuk mirror effect)
                hip_text_coord_x = hip_coord[0] + 10
                knee_text_coord_x = knee_coord[0] + 15
                ankle_text_coord_x = ankle_coord[0] + 10

                if self.flip_frame:
                    # Balik frame terlebih dahulu untuk perhitungan koordinat yang benar
                    frame = cv2.flip(frame, 1)
                    # Sesuaikan posisi teks setelah frame dibalik untuk muncul di sisi yang tepat
                    hip_text_coord_x = frame_width - hip_coord[0] + 10
                    knee_text_coord_x = frame_width - knee_coord[0] + 15
                    ankle_text_coord_x = frame_width - ankle_coord[0] + 10

                # Gambar sudut di frame
                cv2.putText(frame, str(int(hip_vertical_angle)), (hip_text_coord_x, hip_coord[1]), self.font, 0.6,
                            self.COLORS['light_green'], 2, lineType=self.linetype)
                cv2.putText(frame, str(int(knee_vertical_angle)), (knee_text_coord_x, knee_coord[1] + 10), self.font,
                            0.6, self.COLORS['light_green'], 2, lineType=self.linetype)
                cv2.putText(frame, str(int(ankle_vertical_angle)), (ankle_text_coord_x, ankle_coord[1]), self.font, 0.6,
                            self.COLORS['light_green'], 2, lineType=self.linetype)

                # Gambar COUNTERS di frame (atas kanan)
                draw_text(
                    frame,
                    "BENAR: " + str(self.state_tracker['SQUAT_COUNT']),
                    pos=(int(frame_width * 0.68), 30),
                    text_color=(255, 255, 230),
                    font_scale=0.7,
                    text_color_bg=(18, 185, 0)
                )
                draw_text(
                    frame,
                    "SALAH: " + str(self.state_tracker['IMPROPER_SQUAT']),
                    pos=(int(frame_width * 0.68), 80),
                    text_color=(255, 255, 230),
                    font_scale=0.7,
                    text_color_bg=(221, 0, 0),

                )

                # Gambar FEEDBACK POSTUR di frame (kiri atas)
                frame = self._show_feedback_on_frame(frame, self.state_tracker['DISPLAY_TEXT'], self.FEEDBACK_ID_MAP,
                                                     self.state_tracker['LOWER_HIPS'])

                # Reset DISPLAY_TEXT flags setelah ditampilkan untuk periode waktu tertentu
                self.state_tracker['DISPLAY_TEXT'][
                    self.state_tracker['COUNT_FRAMES'] > self.thresholds['CNT_FRAME_THRESH']] = False
                self.state_tracker['COUNT_FRAMES'][
                    self.state_tracker['COUNT_FRAMES'] > self.thresholds['CNT_FRAME_THRESH']] = 0
                self.state_tracker['prev_state'] = current_state

        else:  # Tidak ada landmark pose terdeteksi
            if self.flip_frame:
                frame = cv2.flip(frame, 1)

            end_time = time.perf_counter()
            self.state_tracker['INACTIVE_TIME'] += end_time - self.state_tracker['start_inactive_time']

            if self.state_tracker['INACTIVE_TIME'] >= self.thresholds['INACTIVE_THRESH']:
                self.state_tracker['SQUAT_COUNT'] = 0
                self.state_tracker['IMPROPER_SQUAT'] = 0
                self.state_tracker['CURRENT_FEEDBACK'] = "RESETTING COUNTERS (TIDAK ADA ORANG TERDETEKSI)"
                play_sound = 'reset_counters'
                self.state_tracker['start_inactive_time'] = time.perf_counter()
                self.state_tracker['INACTIVE_TIME'] = 0.0

            # Gambar COUNTERS di frame bahkan saat tidak ada orang terdeteksi
            draw_text(
                frame,
                "BENAR: " + str(self.state_tracker['SQUAT_COUNT']),
                pos=(int(frame_width * 0.68), 30),
                text_color=(255, 255, 230),
                font_scale=0.7,
                text_color_bg=(18, 185, 0)
            )
            draw_text(
                frame,
                "SALAH: " + str(self.state_tracker['IMPROPER_SQUAT']),
                pos=(int(frame_width * 0.68), 80),
                text_color=(255, 255, 230),
                font_scale=0.7,
                text_color_bg=(221, 0, 0),

            )

            # Reset semua variabel state lainnya
            self.state_tracker['prev_state'] = None
            self.state_tracker['curr_state'] = None
            self.state_tracker['INACTIVE_TIME_FRONT'] = 0.0
            self.state_tracker['INCORRECT_POSTURE'] = False
            self.state_tracker['DISPLAY_TEXT'] = np.full((4,), False)
            self.state_tracker['COUNT_FRAMES'] = np.zeros((4,), dtype=np.int64)
            self.state_tracker['start_inactive_time_front'] = time.perf_counter()

        return frame, self.state_tracker['CURRENT_FEEDBACK']