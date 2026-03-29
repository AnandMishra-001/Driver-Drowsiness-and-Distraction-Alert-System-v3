import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import time
import os
import threading
from gtts import gTTS
import pygame
from collections import deque
import csv
from datetime import datetime

# ═══════════════════════════════════════════════════════════════
#  AUDIO
# ═══════════════════════════════════════════════════════════════
pygame.mixer.init()

def create_alert_sounds():
    alerts = {
        "drowsy":              "Wake up! Stay alert.",
        "yawn":                "You are yawning. Take a break.",
        "distracted":          "Eyes on the road.",
        "head_down":           "Keep your head up.",
        "microsleep":          "Microsleep detected! Pull over now.",
        "microsleep_critical": "Critical! You are falling asleep. Stop the vehicle immediately.",
    }
    for key, text in alerts.items():
        fname = f"{key}.mp3"
        if not os.path.exists(fname):
            print(f"Generating: {fname}")
            gTTS(text=text, lang='en').save(fname)

create_alert_sounds()

SOUND_PRIORITY = {
    "microsleep_critical": 3,
    "microsleep":          2,
    "drowsy":              2,
    "head_down":           1,
    "yawn":                1,
    "distracted":          1,
}
_current_priority = 0

def play_sound(kind):
    global _current_priority
    p = SOUND_PRIORITY.get(kind, 0)
    if not pygame.mixer.music.get_busy() or p > _current_priority:
        pygame.mixer.music.load(f"{kind}.mp3")
        pygame.mixer.music.play()
        _current_priority = p
    if not pygame.mixer.music.get_busy():
        _current_priority = 0

# ═══════════════════════════════════════════════════════════════
#  THREADED CAMERA
# ═══════════════════════════════════════════════════════════════
class CameraStream:
    def __init__(self, src=0, width=640, height=480):
        self.cap = cv2.VideoCapture(src)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,  width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.frame  = None
        self.lock   = threading.Lock()
        self.active = True
        self._thread = threading.Thread(target=self._reader, daemon=True)
        self._thread.start()

    def _reader(self):
        while self.active:
            ok, frame = self.cap.read()
            if ok:
                with self.lock:
                    self.frame = frame

    def read(self):
        with self.lock:
            return self.frame is not None, (self.frame.copy() if self.frame is not None else None)

    def release(self):
        self.active = False
        self._thread.join(timeout=1)
        self.cap.release()

# ═══════════════════════════════════════════════════════════════
#  KALMAN FILTER
# ═══════════════════════════════════════════════════════════════
class KalmanEAR:
    def __init__(self):
        self.x = 0.25
        self.P = 1.0
        self.Q = 5e-4
        self.R = 1e-3

    def update(self, z):
        self.P += self.Q
        K      = self.P / (self.P + self.R)
        self.x = self.x + K * (z - self.x)
        self.P = (1 - K) * self.P
        return self.x

# ═══════════════════════════════════════════════════════════════
#  DROWSINESS SCORER  — time-based, blink-immune
#
#  KEY IDEA: Instead of counting frames, we measure actual SECONDS
#  of sustained eye closure within a sliding time window.
#  Blinks (< BLINK_MAX_SEC) are recorded as 0 contribution.
#  Only closures >= BLINK_MAX_SEC accumulate toward the score.
# ═══════════════════════════════════════════════════════════════
class DrowsinessScorer:
    BLINK_MAX_SEC = 0.45   # closures shorter than this = blink, ignored
    WINDOW_SEC    = 8.0    # sliding window
    DROWSY_RATIO  = 0.25   # 25% of window closed = drowsy alert

    def __init__(self):
        self.sustained_closures = deque()  # list of (start, end) timestamps
        self.closure_start      = None
        self.is_closed          = False

    def update(self, eyes_closed: bool, now: float) -> float:
        if eyes_closed and not self.is_closed:
            self.closure_start = now
            self.is_closed     = True
        elif not eyes_closed and self.is_closed:
            duration = now - self.closure_start
            if duration >= self.BLINK_MAX_SEC:
                self.sustained_closures.append((self.closure_start, now))
            self.closure_start = None
            self.is_closed     = False

        # Prune old closures
        cutoff = now - self.WINDOW_SEC
        while self.sustained_closures and self.sustained_closures[0][1] < cutoff:
            self.sustained_closures.popleft()

        # Sum closed time in window
        closed_time = 0.0
        for (s, e) in self.sustained_closures:
            closed_time += min(e, now) - max(s, cutoff)

        # Add ongoing sustained closure
        if self.is_closed and self.closure_start is not None:
            ongoing = now - self.closure_start
            if ongoing >= self.BLINK_MAX_SEC:
                closed_time += ongoing - self.BLINK_MAX_SEC

        return closed_time / self.WINDOW_SEC

    def reset(self):
        self.sustained_closures.clear()
        self.closure_start = None
        self.is_closed     = False

# ═══════════════════════════════════════════════════════════════
#  CONSTANTS
# ═══════════════════════════════════════════════════════════════
MODEL_PATH       = "face_landmarker.task"
L_EYE            = [33,  160, 158, 133, 153, 144]
R_EYE            = [362, 385, 387, 263, 373, 380]
MOUTH            = [61,  146, 91,  181, 84,  17, 314, 405, 273, 287, 410, 321]
CALIBRATION_TIME = 5.0
GRACE_PERIOD     = 3.0
MICROSLEEP_MIN   = 0.65
MICROSLEEP_MAX   = 3.0
MICROSLEEP_COOLDOWN = 6.0

# ═══════════════════════════════════════════════════════════════
#  HELPERS
# ═══════════════════════════════════════════════════════════════
def ear_from_pts(pts):
    v1 = np.linalg.norm(pts[1] - pts[5])
    v2 = np.linalg.norm(pts[2] - pts[4])
    h  = np.linalg.norm(pts[0] - pts[3])
    return (v1 + v2) / (2.0 * h + 1e-6)

def lm_to_array(face_lms, w, h):
    return np.array([[lm.x * w, lm.y * h] for lm in face_lms])

def draw_label(frame, text, pos, color, scale=0.85, thickness=2):
    cv2.putText(frame, text, pos, cv2.FONT_HERSHEY_SIMPLEX,
                scale, color, thickness, cv2.LINE_AA)

def draw_ear_bar(frame, ear, threshold, w, h):
    bw, bh = 180, 14
    x, y   = 15, h - 35
    ratio  = min(ear / max(threshold * 1.4, 0.01), 1.0)
    r      = int(220 * (1 - ratio))
    g      = int(200 * ratio)
    cv2.rectangle(frame, (x, y), (x + bw, y + bh), (50, 50, 50), -1)
    cv2.rectangle(frame, (x, y), (x + int(bw * ratio), y + bh), (r, g, 30), -1)
    tx = x + int(bw * (2.0 / 3.0))
    cv2.line(frame, (tx, y - 3), (tx, y + bh + 3), (255, 255, 255), 1)
    cv2.putText(frame, f"EAR {ear:.3f} | thr {threshold:.3f}",
                (x, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180,180,180), 1, cv2.LINE_AA)

# ═══════════════════════════════════════════════════════════════
#  STATE
# ═══════════════════════════════════════════════════════════════
kalman_l      = KalmanEAR()
kalman_r      = KalmanEAR()
scorer        = DrowsinessScorer()
ear_buf       = deque(maxlen=300)
threshold     = 0.20

calib_ears    = []
nose_baseline = None
mar_baseline  = None

ms_count      = 0
ms_start      = None
ms_alert_time = 0

nod_times     = deque()

SKIP_N        = 2
frame_n       = 0
last_result   = None
start_time    = time.time()

# ═══════════════════════════════════════════════════════════════
#  MEDIAPIPE
# ═══════════════════════════════════════════════════════════════
base_opts = python.BaseOptions(model_asset_path=MODEL_PATH)
mp_opts   = vision.FaceLandmarkerOptions(
    base_options=base_opts,
    running_mode=vision.RunningMode.VIDEO,
    num_faces=1,
    min_face_detection_confidence=0.6,
    min_tracking_confidence=0.5,
)
detector = vision.FaceLandmarker.create_from_options(mp_opts)
cam      = CameraStream(src=0, width=640, height=480)

fps_t, fps_n, fps_val = time.time(), 0, 0.0
print("Driver Monitor v3 — press ESC to quit.")

# ═══════════════════════════════════════════════════════════════
#  MAIN LOOP
# ═══════════════════════════════════════════════════════════════
def log_session_stats(total_ms, session_duration):
    """
    Append session statistics to driver_logs.csv.
    Creates the file with a header row if it doesn't exist.
    """
    log_file = "driver_logs.csv"
    file_exists = os.path.exists(log_file)

    with open(log_file, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["Timestamp", "Total_Microsleeps", "Session_Duration_Sec"])
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        writer.writerow([timestamp, total_ms, round(session_duration, 2)])


while True:
    ok, frame = cam.read()
    if not ok or frame is None:
        time.sleep(0.005)
        continue

    frame   = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    now     = time.time()
    elapsed = now - start_time
    frame_n += 1

    # FPS display
    fps_n += 1
    if fps_n >= 20:
        fps_val = fps_n / (now - fps_t)
        fps_t, fps_n = now, 0
    cv2.putText(frame, f"FPS {fps_val:.0f}", (w - 90, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (160,160,160), 1, cv2.LINE_AA)

    # Frame skip
    if frame_n % SKIP_N == 0:
        small  = cv2.resize(frame, (320, 240))
        rgb    = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        res    = detector.detect_for_video(mp_img, int(elapsed * 1000))
        if res and res.face_landmarks:
            last_result = res

    result = last_result

    # ── CALIBRATION ─────────────────────────────────────────────
    if elapsed < CALIBRATION_TIME:
        prog = int(w * elapsed / CALIBRATION_TIME)
        cv2.rectangle(frame, (0, h - 8), (prog, h), (0, 220, 180), -1)
        draw_label(frame, f"CALIBRATING — keep eyes open  {CALIBRATION_TIME - elapsed:.1f}s",
                   (20, 45), (0, 255, 220), scale=0.75)

        if result and result.face_landmarks:
            lms    = result.face_landmarks[0]
            lm_arr = lm_to_array(lms, w, h)
            l_e    = ear_from_pts(lm_arr[L_EYE])
            r_e    = ear_from_pts(lm_arr[R_EYE])
            calib_ears.append((l_e + r_e) / 2.0)
            nose_baseline = lms[1].y
            mar_baseline  = ear_from_pts(lm_arr[MOUTH])

        if len(calib_ears) > 10:
            arr         = np.array(calib_ears)
            open_frames = arr[arr >= np.percentile(arr, 40)]
            if len(open_frames) > 5:
                threshold = float(np.mean(open_frames)) * 0.78

        cv2.imshow("Driver Monitor v3", frame)
        if cv2.waitKey(1) & 0xFF == 27:
            break
        continue

    # ── GRACE PERIOD ────────────────────────────────────────────
    post = elapsed - CALIBRATION_TIME
    if post < GRACE_PERIOD:
        draw_label(frame, f"Stabilising... {GRACE_PERIOD - post:.1f}s",
                   (20, 45), (0, 200, 160), scale=0.7)
        cv2.imshow("Driver Monitor v3", frame)
        if cv2.waitKey(1) & 0xFF == 27:
            break
        continue

    # ── DETECTION ────────────────────────────────────────────────
    if result and result.face_landmarks:
        lms    = result.face_landmarks[0]
        lm_arr = lm_to_array(lms, w, h)

        l_ear = kalman_l.update(ear_from_pts(lm_arr[L_EYE]))
        r_ear = kalman_r.update(ear_from_pts(lm_arr[R_EYE]))
        ear   = max(l_ear, r_ear) if abs(l_ear - r_ear) > 0.06 else (l_ear + r_ear) / 2.0
        mar   = ear_from_pts(lm_arr[MOUTH])

        # Update adaptive threshold
        ear_buf.append(ear)
        if len(ear_buf) >= 60:
            arr = np.array(ear_buf)
            top = arr[arr >= np.percentile(arr, 40)]
            if len(top) > 10:
                threshold = float(np.mean(top)) * 0.78

        eyes_closed  = (ear < threshold)
        drowsy_score = scorer.update(eyes_closed, now)

        # Microsleep timer
        if eyes_closed:
            if ms_start is None:
                ms_start = now
        else:
            if ms_start is not None:
                dur = now - ms_start
                if MICROSLEEP_MIN <= dur <= MICROSLEEP_MAX:
                    ms_count += 1
                    if now - ms_alert_time > MICROSLEEP_COOLDOWN:
                        ms_alert_time = now
                        play_sound("microsleep_critical" if ms_count >= 3 else "microsleep")
                ms_start = None

        # Head nod
        if nose_baseline:
            nose_drop = lms[1].y - nose_baseline
            if nose_drop > 0.07:
                nod_times.append(now)
        while nod_times and (now - nod_times[0]) > 5.0:
            nod_times.popleft()
        repeated_nod = len(nod_times) >= 3

        # HUD
        draw_ear_bar(frame, ear, threshold, w, h)

        bc = (0,200,80) if ms_count == 0 else (0,140,255) if ms_count < 3 else (0,0,220)
        draw_label(frame, f"Microsleeps: {ms_count}", (w - 220, 40), bc, scale=0.68)

        if ms_start is not None:
            draw_label(frame, f"Closed {now - ms_start:.2f}s",
                       (w - 180, 62), (0,200,255), scale=0.58)

        # Drowsy score bar
        sb_w = int(160 * min(drowsy_score / DrowsinessScorer.DROWSY_RATIO, 1.0))
        cv2.rectangle(frame, (w-175, h-35), (w-15, h-22), (50,50,50), -1)
        bar_c = (0,200,0) if drowsy_score < 0.12 else \
                (0,140,255) if drowsy_score < 0.25 else (0,0,220)
        cv2.rectangle(frame, (w-175, h-35), (w-175+sb_w, h-22), bar_c, -1)
        cv2.putText(frame, f"Drowsy {drowsy_score*100:.0f}%",
                    (w-175, h-38), cv2.FONT_HERSHEY_SIMPLEX,
                    0.42, (160,160,160), 1, cv2.LINE_AA)

        # Alerts
        y = 55
        if ms_count >= 3:
            draw_label(frame, "!! CRITICAL MICROSLEEPS !!", (20,y), (0,0,255), scale=1.0, thickness=3)
            y += 50
        elif ms_count >= 1:
            draw_label(frame, f"MICROSLEEP x{ms_count}", (20,y), (0,80,255), scale=0.9)
            y += 45

        if drowsy_score > DrowsinessScorer.DROWSY_RATIO:
            draw_label(frame, "DROWSY!", (20,y), (0,0,255), scale=1.05)
            play_sound("drowsy")
            y += 48

        if repeated_nod:
            draw_label(frame, "REPEATED NODDING", (20,y), (0,165,255), scale=0.85)
            play_sound("head_down")
            y += 40
        elif nose_baseline and (lms[1].y - nose_baseline) > 0.07:
            draw_label(frame, "HEAD DOWN!", (20,y), (0,165,255))
            play_sound("head_down")
            y += 40

        if mar_baseline and mar > mar_baseline * 1.7:
            draw_label(frame, "YAWNING!", (20,y), (0,200,0))
            play_sound("yawn")
            y += 40
        elif lms[1].x < 0.25 or lms[1].x > 0.75:
            draw_label(frame, "DISTRACTED!", (20,y), (255,60,0))
            play_sound("distracted")

    else:
        draw_label(frame, "No face detected", (20,30), (140,140,140), scale=0.7)
        scorer.reset()
        ms_start = None

    cv2.imshow("Driver Monitor v3", frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cam.release()
cv2.destroyAllWindows()
print(f"\nSession done. Microsleeps: {ms_count}")

# Log session statistics
total_elapsed = time.time() - start_time
log_session_stats(ms_count, total_elapsed)
print("Session statistics saved to driver_logs.csv.")