#!/usr/bin/env python3

import cv2
import time
import numpy as np
import os
import csv
import json
import urllib.request
import subprocess
import threading
from datetime import datetime
from collections import deque
from scipy.spatial import distance
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

try:
    import sounddevice as sd
    SOUNDDEVICE_AVAILABLE = True
except ImportError:
    SOUNDDEVICE_AVAILABLE = False


# --- Config ---

class Config:
    # All the settings live here
    
    # Camera Settings
    CAMERA_INDEX = 0              # Default webcam (change if you have multiple cameras)
    FRAME_WIDTH = 640             # Low resolution for performance
    FRAME_HEIGHT = 480
    TARGET_FPS = 30               # Target frames per second
    
    # Eye Aspect Ratio (EAR) Settings
    # Lower EAR = more closed eyes. Typical range: 0.15-0.30
    # This can be auto-calibrated using 'C' key
    EAR_THRESHOLD = 0.22          # Below this = eyes considered closed
    
    # Fatigue Score Settings
    FATIGUE_INCREMENT = 1.0       # How fast fatigue builds up
    FATIGUE_DECREMENT = 0.5       # How fast fatigue recovers
    
    # Alert Thresholds
    WARNING_THRESHOLD = 8         # Show "Getting sleepy" warning
    ALARM_THRESHOLD = 15          # Play audio alarm
    
    # Break Reminder (in minutes)
    BREAK_INTERVAL_MINUTES = 45   # Remind to take a break every 45 minutes
    
    # Blink Detection
    BLINK_FRAMES_THRESHOLD = 3    # Minimum frames for a blink
    CONSECUTIVE_FRAMES_FOR_CLOSURE = 6  # Frames to consider prolonged closure
    
    # Pomodoro Settings
    POMODORO_WORK_MINUTES = 25    # Work session duration
    POMODORO_BREAK_MINUTES = 5    # Break duration
    
    # Display Settings
    SHOW_LANDMARKS = False        # Set True to see eye landmarks
    SHOW_EAR_GRAPH = True         # Show real-time EAR graph
    WINDOW_NAME = "Rowsy"
    
    # Model Settings
    MODEL_PATH = "face_landmarker.task"
    MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
    
    # Logging Settings
    LOG_DIR = "session_logs"
    
    # Audio Settings
    ALARM_FREQUENCY = 800
    ALARM_DURATION = 0.5
    ALARM_VOLUME = 0.7
    
    # EAR Graph Settings
    EAR_HISTORY_SIZE = 100        # Number of EAR values to display
    
    # Calibration Settings
    CALIBRATION_DURATION = 10     # Seconds to calibrate
    
    # Colors (BGR format for OpenCV)
    COLOR_NORMAL = (0, 255, 0)      # Green
    COLOR_WARNING = (0, 165, 255)   # Orange
    COLOR_DANGER = (0, 0, 255)      # Red
    COLOR_INFO = (255, 255, 255)    # White
    COLOR_BACKGROUND = (40, 40, 40) # Dark gray
    COLOR_POMODORO_WORK = (0, 200, 100)   # Green
    COLOR_POMODORO_BREAK = (255, 150, 0)  # Blue-ish
    COLOR_FOCUS_MODE = (255, 100, 100)    # Light blue


# Eye landmark indices from MediaPipe's face mesh

LEFT_EYE_INDICES = [362, 385, 387, 263, 373, 380]
RIGHT_EYE_INDICES = [33, 160, 158, 133, 153, 144]


# Session logging stuff

class SessionLogger:
    # Handles CSV logging for each session
    
    def __init__(self):

        self.log_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), Config.LOG_DIR)
        os.makedirs(self.log_dir, exist_ok=True)
        
        # Create session file
        self.session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.csv_path = os.path.join(self.log_dir, f"session_{self.session_id}.csv")
        self.summary_path = os.path.join(self.log_dir, f"summary_{self.session_id}.json")
        
        # Initialize CSV
        with open(self.csv_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['timestamp', 'event_type', 'value', 'details'])
        
        # Session stats
        self.stats = {
            'start_time': datetime.now().isoformat(),
            'drowsy_events': 0,
            'total_blinks': 0,
            'pomodoro_sessions': 0,
            'focus_mode_time': 0,
            'avg_ear': 0,
            'ear_samples': 0
        }
        
        print(f"✓ Logging to: {self.csv_path}")
    
    def log_event(self, event_type, value=None, details=None):
        try:
            with open(self.csv_path, 'a', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([
                    datetime.now().isoformat(),
                    event_type,
                    value if value is not None else '',
                    details if details else ''
                ])
        except Exception as e:
            pass  # Don't crash if logging fails
    
    def update_stats(self, ear_value):
        self.stats['ear_samples'] += 1
        # Running average
        n = self.stats['ear_samples']
        self.stats['avg_ear'] = (self.stats['avg_ear'] * (n-1) + ear_value) / n
    
    def save_summary(self, end_stats):
        self.stats.update(end_stats)
        self.stats['end_time'] = datetime.now().isoformat()
        
        try:
            with open(self.summary_path, 'w') as f:
                json.dump(self.stats, f, indent=2)
        except Exception:
            pass


# Calibration

class Calibrator:
    
    def __init__(self):
        self.is_calibrating = False
        self.calibration_data = []
        self.calibration_start = None
        self.calibrated_threshold = None
    
    def start(self):
        self.is_calibrating = True
        self.calibration_data = []
        self.calibration_start = time.time()
        print("\n🎯 CALIBRATION STARTED")
        print("   Keep your eyes OPEN and look at the screen normally")
        print(f"   Calibrating for {Config.CALIBRATION_DURATION} seconds...")
    
    def add_sample(self, ear_value):
        if self.is_calibrating:
            self.calibration_data.append(ear_value)
    
    def get_progress(self):
        if not self.is_calibrating:
            return 0
        elapsed = time.time() - self.calibration_start
        return min(1.0, elapsed / Config.CALIBRATION_DURATION)
    
    def check_complete(self):
        # Returns True when calibration finishes
        if not self.is_calibrating:
            return False
        
        elapsed = time.time() - self.calibration_start
        if elapsed >= Config.CALIBRATION_DURATION:
            self.is_calibrating = False
            
            if len(self.calibration_data) > 10:
                # Calculate threshold as mean - 1.5 * std (to catch closed eyes)
                mean_ear = np.mean(self.calibration_data)
                std_ear = np.std(self.calibration_data)
                self.calibrated_threshold = mean_ear - 1.5 * std_ear
                
                # Clamp to reasonable range
                self.calibrated_threshold = max(0.15, min(0.30, self.calibrated_threshold))
                
                print(f"\n✅ CALIBRATION COMPLETE!")
                print(f"   Your open-eye EAR: {mean_ear:.3f} (±{std_ear:.3f})")
                print(f"   New threshold: {self.calibrated_threshold:.3f}")
                return True
            else:
                print("\n❌ Calibration failed - not enough samples. Try again.")
                return False
        
        return False


# Pomodoro timer

class PomodoroTimer:
    
    # Presets: (work_minutes, break_minutes, name)
    PRESETS = [
        (25, 5, "Classic"),      # Traditional Pomodoro
        (50, 10, "Extended"),    # Longer focus sessions
        (90, 20, "Deep Work"),   # Very long focus (Ultradian rhythm)
        (15, 3, "Short"),        # Quick tasks
    ]
    
    def __init__(self):
        self.is_active = False
        self.is_break = False
        self.start_time = None
        self.sessions_completed = 0
        self.preset_index = 0  # Current preset (default: Classic 25/5)
        self._update_durations()
    
    def _update_durations(self):
        self.work_minutes = self.PRESETS[self.preset_index][0]
        self.break_minutes = self.PRESETS[self.preset_index][1]
        self.preset_name = self.PRESETS[self.preset_index][2]
    
    def cycle_preset(self, direction=1):
        if self.is_active:
            print("⚠️  Cannot change preset while Pomodoro is running. Stop first.")
            return
        
        self.preset_index = (self.preset_index + direction) % len(self.PRESETS)
        self._update_durations()
        print(f"🍅 Pomodoro preset: {self.preset_name} ({self.work_minutes}min work / {self.break_minutes}min break)")
    
    def toggle(self):
        if self.is_active:
            self.is_active = False
            print("🍅 Pomodoro timer STOPPED")
        else:
            self.is_active = True
            self.is_break = False
            self.start_time = time.time()
            print(f"🍅 Pomodoro timer STARTED - {self.preset_name}: {self.work_minutes}min work session")
    
    def get_status(self):
        if not self.is_active:
            return None, 0, 0
        
        elapsed = time.time() - self.start_time
        
        if self.is_break:
            duration = self.break_minutes * 60
            remaining = max(0, duration - elapsed)
            
            if remaining == 0:
                # Break over, start new work session
                self.is_break = False
                self.start_time = time.time()
                self._notify("Break over! Time to work 💪")
                elapsed = 0
                remaining = self.work_minutes * 60
            
            return "BREAK", remaining, elapsed / duration if duration > 0 else 0
        else:
            duration = self.work_minutes * 60
            remaining = max(0, duration - elapsed)
            
            if remaining == 0:
                # Work over, start break
                self.is_break = True
                self.start_time = time.time()
                self.sessions_completed += 1
                self._notify(f"Great work! Take a {self.break_minutes}-min break 🎉 (Session #{self.sessions_completed})")
                elapsed = 0
                remaining = self.break_minutes * 60
                return "BREAK", remaining, 0
            
            return "WORK", remaining, elapsed / duration if duration > 0 else 0
    
    def get_preset_info(self):
        return f"{self.preset_name} ({self.work_minutes}/{self.break_minutes})"
    
    def _notify(self, message):
        print(f"🍅 {message}")
        try:
            subprocess.run([
                'osascript', '-e',
                f'display notification "{message}" with title "Pomodoro Timer"'
            ], capture_output=True)
        except Exception:
            pass


# Real-time graph for EAR values

class EARGraph:
    
    def __init__(self, width=150, height=60):
        self.width = width
        self.height = height
        self.history = deque(maxlen=Config.EAR_HISTORY_SIZE)
        self.threshold = Config.EAR_THRESHOLD
    
    def add_value(self, ear_value):
        self.history.append(ear_value)
    
    def update_threshold(self, threshold):
        self.threshold = threshold
    
    def draw(self, frame, x, y):
        if len(self.history) < 2:
            return
        
        # Create graph background
        overlay = frame.copy()
        cv2.rectangle(overlay, (x, y), (x + self.width, y + self.height + 20), 
                      (30, 30, 30), -1)
        frame[:] = cv2.addWeighted(overlay, 0.8, frame, 0.2, 0)
        
        # Draw border
        cv2.rectangle(frame, (x, y), (x + self.width, y + self.height), 
                      (80, 80, 80), 1)
        
        # Draw title
        cv2.putText(frame, "EAR", (x + 5, y + 12), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (150, 150, 150), 1)
        
        # Scale factors
        ear_min, ear_max = 0.1, 0.4
        
        # Draw threshold line
        thresh_y = int(y + self.height - (self.threshold - ear_min) / (ear_max - ear_min) * self.height)
        thresh_y = max(y, min(y + self.height, thresh_y))
        cv2.line(frame, (x, thresh_y), (x + self.width, thresh_y), 
                 (0, 100, 255), 1)
        
        # Draw EAR line
        points = []
        for i, ear in enumerate(self.history):
            px = x + int(i * self.width / Config.EAR_HISTORY_SIZE)
            py = int(y + self.height - (ear - ear_min) / (ear_max - ear_min) * self.height)
            py = max(y, min(y + self.height, py))
            points.append((px, py))
        
        if len(points) > 1:
            for i in range(len(points) - 1):
                color = Config.COLOR_NORMAL if self.history[i] > self.threshold else Config.COLOR_DANGER
                cv2.line(frame, points[i], points[i+1], color, 1)
        
        # Current value
        if self.history:
            current = self.history[-1]
            cv2.putText(frame, f"{current:.2f}", (x + self.width - 35, y + 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, Config.COLOR_INFO, 1)


# Audio alarm stuff

class AudioAlarm:
    
    def __init__(self):
        self.is_playing = False
        self.play_thread = None
        self.stop_flag = False
        
        self.sample_rate = 44100
        self._generate_waveform()
        self.audio_method = self._detect_audio_method()
        
    def _detect_audio_method(self):
        # Check what audio playback we can use on this system
        import platform
        if platform.system() == "Darwin":
            try:
                result = subprocess.run(["which", "afplay"], capture_output=True)
                if result.returncode == 0:
                    return "afplay"
            except Exception:
                pass
        
        if SOUNDDEVICE_AVAILABLE:
            try:
                sd.query_devices()
                return "sounddevice"
            except Exception:
                pass
        
        return "beep"
    
    def _generate_waveform(self):
        # Create a simple alarm tone
        duration = Config.ALARM_DURATION
        frequency = Config.ALARM_FREQUENCY
        
        t = np.linspace(0, duration, int(self.sample_rate * duration), False)
        wave = np.sin(2 * np.pi * frequency * t)
        wave += 0.5 * np.sin(2 * np.pi * (frequency * 2) * t)
        wave += 0.25 * np.sin(2 * np.pi * (frequency * 3) * t)
        wave = wave / np.max(np.abs(wave))
        
        envelope = np.ones_like(wave)
        fade_samples = int(self.sample_rate * 0.02)
        envelope[:fade_samples] = np.linspace(0, 1, fade_samples)
        envelope[-fade_samples:] = np.linspace(1, 0, fade_samples)
        wave *= envelope * Config.ALARM_VOLUME
        
        self.waveform = wave.astype(np.float32)
        self._create_wav_file()
    
    def _create_wav_file(self):
        # Save a wav so we can use afplay on mac
        import wave
        
        self.wav_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "alarm.wav")
        audio_16bit = (self.waveform * 32767).astype(np.int16)
        
        try:
            with wave.open(self.wav_path, 'w') as wav_file:
                wav_file.setnchannels(1)
                wav_file.setsampwidth(2)
                wav_file.setframerate(self.sample_rate)
                wav_file.writeframes(audio_16bit.tobytes())
        except Exception:
            self.wav_path = None
    
    def _play_afplay(self):
        # macOS audio playback
        system_sounds = [
            "/System/Library/Sounds/Funk.aiff",
            "/System/Library/Sounds/Glass.aiff",
            "/System/Library/Sounds/Ping.aiff"
        ]
        
        sound_file = None
        for sound in system_sounds:
            if os.path.exists(sound):
                sound_file = sound
                break
        
        if not sound_file and self.wav_path and os.path.exists(self.wav_path):
            sound_file = self.wav_path
        
        if not sound_file:
            self._play_beep()
            return
            
        while not self.stop_flag:
            try:
                proc = subprocess.Popen(["afplay", sound_file],
                                       stdout=subprocess.DEVNULL,
                                       stderr=subprocess.DEVNULL)
                proc.wait()
                time.sleep(0.3)
            except Exception:
                break
    
    def _play_beep(self):
        # Fallback if nothing else works
        while not self.stop_flag:
            try:
                print('\a', end='', flush=True)
                time.sleep(0.8)
            except Exception:
                break
    
    def play(self):
        if self.is_playing:
            return
        
        self.is_playing = True
        self.stop_flag = False
        
        if self.audio_method == "afplay":
            self.play_thread = threading.Thread(target=self._play_afplay, daemon=True)
        else:
            self.play_thread = threading.Thread(target=self._play_beep, daemon=True)
        
        self.play_thread.start()
    
    def stop(self):
        self.stop_flag = True
        self.is_playing = False
    
    def cleanup(self):
        self.stop()
        if self.wav_path and os.path.exists(self.wav_path):
            try:
                os.remove(self.wav_path)
            except Exception:
                pass


# Helper functions

def download_model():
    model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), Config.MODEL_PATH)
    
    if not os.path.exists(model_path):
        print(f"Downloading face landmarker model...")
        print(f"This is a one-time download (~4MB)")
        try:
            urllib.request.urlretrieve(Config.MODEL_URL, model_path)
            print("✓ Model downloaded successfully")
        except Exception as e:
            print(f"Error downloading model: {e}")
            raise
    
    return model_path


def calculate_ear(eye_landmarks):
    # EAR formula - measures how open the eye is
    vertical_1 = distance.euclidean(eye_landmarks[1], eye_landmarks[5])
    vertical_2 = distance.euclidean(eye_landmarks[2], eye_landmarks[4])
    horizontal = distance.euclidean(eye_landmarks[0], eye_landmarks[3])
    
    if horizontal == 0:
        return 0.0
    
    return (vertical_1 + vertical_2) / (2.0 * horizontal)


def get_eye_landmarks_from_detection(face_landmarks, eye_indices, frame_width, frame_height):
    landmarks = []
    for idx in eye_indices:
        lm = face_landmarks[idx]
        x = int(lm.x * frame_width)
        y = int(lm.y * frame_height)
        landmarks.append((x, y))
    return landmarks


# Head pose landmark indices (MediaPipe FaceLandmarker)
NOSE_TIP_INDEX = 1
FOREHEAD_INDEX = 10
CHIN_INDEX = 152
LEFT_EYE_OUTER = 33
RIGHT_EYE_OUTER = 263


def detect_head_pose(face_landmarks, frame_height):
    # Check if the user is looking down (e.g. reading notes)
    # Returns (is_looking_down, pitch_indicator)
    try:
        # Get key landmarks
        nose_tip = face_landmarks[NOSE_TIP_INDEX]
        forehead = face_landmarks[FOREHEAD_INDEX]
        chin = face_landmarks[CHIN_INDEX]
        left_eye = face_landmarks[LEFT_EYE_OUTER]
        right_eye = face_landmarks[RIGHT_EYE_OUTER]
        
        # Calculate eye center (normalized y)
        eye_center_y = (left_eye.y + right_eye.y) / 2
        
        # Calculate face height (forehead to chin)
        face_height = abs(chin.y - forehead.y)
        
        if face_height < 0.05:  # Face too small or not detected properly
            return False, 0
        
        # Nose tip relative to eye center (normalized by face height)
        # When looking down, nose tip moves down relative to eyes
        nose_to_eye_ratio = (nose_tip.y - eye_center_y) / face_height
        
        # Typically when looking straight: nose_to_eye_ratio ~ 0.3-0.4
        # When looking down significantly: nose_to_eye_ratio > 0.5
        # When looking up: nose_to_eye_ratio < 0.25
        
        LOOKING_DOWN_THRESHOLD = 0.50  # Nose is far below eyes
        
        is_looking_down = nose_to_eye_ratio > LOOKING_DOWN_THRESHOLD
        
        # Return pitch indicator for display: negative = down, positive = up
        pitch_indicator = 0.35 - nose_to_eye_ratio  # 0 when neutral
        
        return is_looking_down, pitch_indicator
        
    except (IndexError, AttributeError):
        return False, 0


def send_notification(title, message):
    try:
        subprocess.run([
            'osascript', '-e',
            f'display notification "{message}" with title "{title}"'
        ], capture_output=True, timeout=2)
    except Exception:
        pass


def draw_status_overlay(frame, fatigue_score, ear_value, blink_count, 
                         session_time, break_reminder, alarm_active,
                         focus_mode, pomodoro_status, calibrating, calibration_progress,
                         is_looking_down=False):
    # All the UI drawing happens here
    height, width = frame.shape[:2]
    
    # Create semi-transparent overlay for status bar
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (width, 100), Config.COLOR_BACKGROUND, -1)
    frame[:] = cv2.addWeighted(overlay, 0.7, frame, 0.3, 0)
    
    # Focus mode indicator
    if focus_mode:
        cv2.rectangle(frame, (0, 0), (width, 100), Config.COLOR_FOCUS_MODE, 3)
        cv2.putText(frame, "FOCUS MODE (Paused) - Press F to resume", 
                    (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, Config.COLOR_FOCUS_MODE, 1)
    
    # Calibration mode
    if calibrating:
        cv2.rectangle(frame, (0, 0), (width, 100), (0, 255, 255), 3)
        cv2.putText(frame, "CALIBRATING - Keep eyes open!", 
                    (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        
        # Progress bar
        bar_y = 35
        bar_width = width - 20
        cv2.rectangle(frame, (10, bar_y), (10 + bar_width, bar_y + 15), (60, 60, 60), -1)
        progress_width = int(calibration_progress * bar_width)
        cv2.rectangle(frame, (10, bar_y), (10 + progress_width, bar_y + 15), (0, 255, 255), -1)
        cv2.putText(frame, f"{int(calibration_progress*100)}%", (width//2 - 15, bar_y + 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, Config.COLOR_BACKGROUND, 1)
        return
    
    # Determine status color based on fatigue score
    if focus_mode:
        status_color = Config.COLOR_FOCUS_MODE
        status_text = "Paused"
    elif is_looking_down:
        status_color = (255, 200, 100)  # Light blue/cyan
        status_text = "Looking Down"
    elif fatigue_score > Config.ALARM_THRESHOLD:
        status_color = Config.COLOR_DANGER
        status_text = "DROWSY - WAKE UP!"
    elif fatigue_score > Config.WARNING_THRESHOLD:
        status_color = Config.COLOR_WARNING
        status_text = "Getting sleepy..."
    else:
        status_color = Config.COLOR_NORMAL
        status_text = "Alert"
    
    # Draw fatigue bar
    bar_width = 180
    bar_height = 15
    bar_x = 10
    bar_y = 25 if focus_mode else 10
    
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_width, bar_y + bar_height), (60, 60, 60), -1)
    fill_width = int((min(fatigue_score, 20) / 20) * bar_width)
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fill_width, bar_y + bar_height), status_color, -1)
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_width, bar_y + bar_height), Config.COLOR_INFO, 1)
    
    cv2.putText(frame, f"Fatigue: {fatigue_score:.1f}", (bar_x, bar_y + bar_height + 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, Config.COLOR_INFO, 1)
    
    cv2.putText(frame, status_text, (bar_x + bar_width + 15, bar_y + bar_height - 2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, status_color, 2)
    
    # Pomodoro timer (separate row below fatigue bar to avoid overlap)
    if pomodoro_status[0]:
        mode, remaining, progress = pomodoro_status
        pomo_minutes = int(remaining // 60)
        pomo_seconds = int(remaining % 60)
        
        pomo_color = Config.COLOR_POMODORO_BREAK if mode == "BREAK" else Config.COLOR_POMODORO_WORK
        pomo_text = f"Pomodoro {mode}: {pomo_minutes:02d}:{pomo_seconds:02d}"
        
        # Draw Pomodoro in its own row (row 2)
        pomo_y = 60
        cv2.putText(frame, pomo_text, (bar_x, pomo_y), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, pomo_color, 2)
        
        # Progress bar for Pomodoro
        pomo_bar_width = 100
        pomo_bar_x = bar_x + 180
        cv2.rectangle(frame, (pomo_bar_x, pomo_y - 10), 
                      (pomo_bar_x + pomo_bar_width, pomo_y), (60, 60, 60), -1)
        progress_fill = int(progress * pomo_bar_width)
        cv2.rectangle(frame, (pomo_bar_x, pomo_y - 10), 
                      (pomo_bar_x + progress_fill, pomo_y), pomo_color, -1)
        cv2.rectangle(frame, (pomo_bar_x, pomo_y - 10), 
                      (pomo_bar_x + pomo_bar_width, pomo_y), Config.COLOR_INFO, 1)
    
    # Stats (top right - positioned higher to avoid EAR graph overlap)
    stats_x = width - 100
    cv2.putText(frame, f"EAR: {ear_value:.3f}", (stats_x, 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, Config.COLOR_INFO, 1)
    cv2.putText(frame, f"Blinks: {blink_count}", (stats_x, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, Config.COLOR_INFO, 1)
    
    # Session time (positioned above EAR graph)
    sess_minutes, sess_seconds = divmod(int(session_time), 60)
    sess_hours, sess_minutes = divmod(sess_minutes, 60)
    cv2.putText(frame, f"Session: {sess_hours:02d}:{sess_minutes:02d}:{sess_seconds:02d}", (stats_x - 40, 45),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, Config.COLOR_INFO, 1)
    
    # Break reminder
    if break_reminder:
        text = "TIME FOR A BREAK!"
        text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)[0]
        text_x = (width - text_size[0]) // 2
        text_y = height // 2
        
        padding = 15
        cv2.rectangle(frame, (text_x - padding, text_y - text_size[1] - padding),
                      (text_x + text_size[0] + padding, text_y + padding),
                      Config.COLOR_BACKGROUND, -1)
        cv2.rectangle(frame, (text_x - padding, text_y - text_size[1] - padding),
                      (text_x + text_size[0] + padding, text_y + padding),
                      Config.COLOR_WARNING, 2)
        cv2.putText(frame, text, (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, Config.COLOR_WARNING, 2)
        cv2.putText(frame, "Press SPACE to dismiss", (text_x + 30, text_y + 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, Config.COLOR_INFO, 1)
    
    # Alarm flashing border
    if alarm_active and not focus_mode:
        if int(time.time() * 4) % 2 == 0:
            cv2.rectangle(frame, (0, 0), (width - 1, height - 1), Config.COLOR_DANGER, 8)
    
    # Controls help (bottom)
    controls = "Q:Quit | SPACE:Dismiss | C:Calibrate | P:Pomodoro | F:Focus"
    cv2.putText(frame, controls, (10, height - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (120, 120, 120), 1)


# Main detector class

class DrowsinessDetector:
    
    def __init__(self):
        print("=" * 60)
        print("ROWSY - Drowsiness Detection System")
        print("=" * 60)
        print("\nInitializing components...")
        
        # Download model
        model_path = download_model()
        
        # Initialize MediaPipe FaceLandmarker
        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False
        )
        self.face_landmarker = vision.FaceLandmarker.create_from_options(options)
        print("✓ MediaPipe FaceLandmarker initialized")
        
        # Initialize camera
        self.cap = cv2.VideoCapture(Config.CAMERA_INDEX)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, Config.FRAME_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, Config.FRAME_HEIGHT)
        self.cap.set(cv2.CAP_PROP_FPS, Config.TARGET_FPS)
        
        if not self.cap.isOpened():
            raise RuntimeError("Error: Could not open webcam!")
        print("✓ Webcam initialized")
        
        # Initialize components
        self.alarm = AudioAlarm()
        print(f"✓ Audio system initialized (using: {self.alarm.audio_method})")
        
        self.logger = SessionLogger()
        self.calibrator = Calibrator()
        self.pomodoro = PomodoroTimer()
        self.ear_graph = EARGraph()
        
        # Current EAR threshold (can be calibrated)
        self.ear_threshold = Config.EAR_THRESHOLD
        
        # State variables
        self.fatigue_score = 0.0
        self.blink_count = 0
        self.eye_closed_frames = 0
        self.is_eye_closed = False
        self.alarm_active = False
        self.alarm_cooldown = 0
        self.focus_mode = False
        self.focus_mode_start = None
        self.is_looking_down = False  # Head pose detection
        
        # Session management
        self.session_start = time.time()
        self.last_break_reminder = time.time()
        self.break_reminder_active = False
        self.drowsy_events = 0
        
        # Frame timing
        self.timestamp_ms = 0
        self.frame_count = 0
        
        # Help overlay
        self.show_help = False
        
        self._print_help()
    
    def _print_help(self):
        print("\n" + "=" * 60)
        print("System ready! Position your face in front of the camera.")
        print("=" * 60)
        print("\nControls:")
        print("  Q     - Quit the application")
        print("  SPACE - Dismiss break reminder / silence alarm")
        print("  C     - Start calibration (personalize EAR threshold)")
        print("  P     - Toggle Pomodoro timer")
        print("  +/-   - Cycle Pomodoro presets (when stopped)")
        print("  F     - Toggle Focus mode (pause detection)")
        print("  R     - Reset session stats")
        print(f"\nCurrent EAR threshold: {self.ear_threshold:.3f}")
        print(f"Pomodoro preset: {self.pomodoro.get_preset_info()}")
        print("=" * 60 + "\n")
    
    def process_frame(self, frame):
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        
        self.timestamp_ms += 33
        results = self.face_landmarker.detect_for_video(mp_image, self.timestamp_ms)
        
        ear_value = 0.0
        eyes_detected = False
        is_looking_down = False
        
        if results.face_landmarks and len(results.face_landmarks) > 0:
            face_landmarks = results.face_landmarks[0]
            h, w = frame.shape[:2]
            
            # Detect head pose (looking down detection)
            is_looking_down, pitch_indicator = detect_head_pose(face_landmarks, h)
            self.is_looking_down = is_looking_down
            
            left_eye = get_eye_landmarks_from_detection(face_landmarks, LEFT_EYE_INDICES, w, h)
            right_eye = get_eye_landmarks_from_detection(face_landmarks, RIGHT_EYE_INDICES, w, h)
            
            left_ear = calculate_ear(left_eye)
            right_ear = calculate_ear(right_eye)
            ear_value = (left_ear + right_ear) / 2.0
            eyes_detected = True
            
            # Add to EAR graph
            self.ear_graph.add_value(ear_value)
            
            # Log EAR for statistics
            self.logger.update_stats(ear_value)
            
            # Calibration mode - only calibrate when looking straight
            if self.calibrator.is_calibrating and not is_looking_down:
                self.calibrator.add_sample(ear_value)
        else:
            self.is_looking_down = False
        
        return frame, ear_value, eyes_detected
    
    def update_fatigue_score(self, ear_value, eyes_detected):
        if not eyes_detected or self.focus_mode:
            return
        
        # IMPORTANT: Ignore low EAR when looking down (prevents false positives)
        if self.is_looking_down:
            # Slowly decrease fatigue when looking down (not sleeping)
            self.fatigue_score = max(0, self.fatigue_score - Config.FATIGUE_DECREMENT * 0.5)
            return
        
        if ear_value < self.ear_threshold:
            self.fatigue_score += Config.FATIGUE_INCREMENT
            self.eye_closed_frames += 1
            
            if not self.is_eye_closed:
                self.is_eye_closed = True
        else:
            self.fatigue_score = max(0, self.fatigue_score - Config.FATIGUE_DECREMENT)
            
            if self.is_eye_closed:
                if Config.BLINK_FRAMES_THRESHOLD <= self.eye_closed_frames <= Config.CONSECUTIVE_FRAMES_FOR_CLOSURE:
                    self.blink_count += 1
                    self.logger.stats['total_blinks'] = self.blink_count
                self.is_eye_closed = False
                self.eye_closed_frames = 0
    
    def manage_alerts(self):
        if self.focus_mode:
            if self.alarm_active:
                self.alarm.stop()
                self.alarm_active = False
            return
        
        if self.alarm_cooldown > 0:
            self.alarm_cooldown -= 1
        
        if self.fatigue_score > Config.ALARM_THRESHOLD:
            if not self.alarm_active and self.alarm_cooldown == 0:
                self.alarm_active = True
                self.alarm.play()
                self.drowsy_events += 1
                self.logger.stats['drowsy_events'] = self.drowsy_events
                self.logger.log_event('drowsy_alarm', self.fatigue_score)
                send_notification("Drowsiness Alert!", "Wake up! You're getting too sleepy!")
                print("⚠️  ALARM: Drowsiness detected!")
        else:
            if self.alarm_active:
                self.alarm_active = False
                self.alarm_cooldown = 60
                self.alarm.stop()
    
    def check_break_reminder(self):
        if self.focus_mode:
            return
            
        current_time = time.time()
        time_since_break = current_time - self.last_break_reminder
        
        if time_since_break >= Config.BREAK_INTERVAL_MINUTES * 60:
            self.break_reminder_active = True
            send_notification("Break Time!", "You've been studying for 45 minutes. Take a break!")
    
    def toggle_focus_mode(self):
        self.focus_mode = not self.focus_mode
        
        if self.focus_mode:
            self.focus_mode_start = time.time()
            print("🎯 Focus mode ENABLED - Detection paused")
            self.logger.log_event('focus_mode', 'enabled')
        else:
            if self.focus_mode_start:
                duration = time.time() - self.focus_mode_start
                self.logger.stats['focus_mode_time'] += duration
            print("🎯 Focus mode DISABLED - Detection resumed")
            self.logger.log_event('focus_mode', 'disabled')
    
    def reset_stats(self):
        self.fatigue_score = 0.0
        self.blink_count = 0
        self.drowsy_events = 0
        self.session_start = time.time()
        self.last_break_reminder = time.time()
        print("📊 Session stats reset!")
    
    def draw_help_overlay(self, frame):
        height, width = frame.shape[:2]
        
        # Create semi-transparent background
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (width, height), (0, 0, 0), -1)
        frame[:] = cv2.addWeighted(overlay, 0.85, frame, 0.15, 0)
        
        # Title
        title = "CONTROLS"
        title_size = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)[0]
        title_x = (width - title_size[0]) // 2
        cv2.putText(frame, title, (title_x, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
        
        # Controls list
        controls = [
            "Q         - Quit the application",
            "H         - Show/hide this help",
            "SPACE     - Dismiss break reminder or silence alarm",
            "C         - Start calibration",
            "P         - Toggle Pomodoro timer",
            "+/-       - Cycle Pomodoro presets",
            "F         - Toggle Focus mode",
            "R         - Reset session statistics",
        ]
        
        # Calculate starting position to center content
        line_height = 35
        total_lines = len(controls)
        total_content_height = total_lines * line_height
        start_y = (height - total_content_height) // 2
        
        y_pos = start_y
        for control in controls:
            cv2.putText(frame, control, (60, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
            y_pos += line_height
        
        # Close hint at bottom
        close_text = "Press H to close"
        close_size = cv2.getTextSize(close_text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)[0]
        close_x = (width - close_size[0]) // 2
        cv2.putText(frame, close_text, (close_x, height - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (100, 255, 100), 1)
    
    def run(self):
        try:
            while True:
                ret, frame = self.cap.read()
                if not ret:
                    print("Error: Could not read frame from webcam.")
                    break
                
                frame = cv2.flip(frame, 1)
                
                # Process frame
                frame, ear_value, eyes_detected = self.process_frame(frame)
                
                # Check calibration completion
                if self.calibrator.check_complete():
                    if self.calibrator.calibrated_threshold:
                        self.ear_threshold = self.calibrator.calibrated_threshold
                        self.ear_graph.update_threshold(self.ear_threshold)
                        self.logger.log_event('calibration', self.ear_threshold)
                
                # Update fatigue score
                self.update_fatigue_score(ear_value, eyes_detected)
                
                # Manage alerts
                self.manage_alerts()
                
                # Check break reminder
                self.check_break_reminder()
                
                # Get Pomodoro status
                pomodoro_status = self.pomodoro.get_status()
                
                # Calculate session time
                session_time = time.time() - self.session_start
                
                # Draw status overlay
                draw_status_overlay(
                    frame, 
                    self.fatigue_score,
                    ear_value,
                    self.blink_count,
                    session_time,
                    self.break_reminder_active,
                    self.alarm_active,
                    self.focus_mode,
                    pomodoro_status,
                    self.calibrator.is_calibrating,
                    self.calibrator.get_progress(),
                    self.is_looking_down
                )
                
                # Draw EAR graph
                if Config.SHOW_EAR_GRAPH and not self.calibrator.is_calibrating and not self.show_help:
                    self.ear_graph.draw(frame, frame.shape[1] - 160, 75)
                
                # Show "No face detected" message
                if not eyes_detected and not self.calibrator.is_calibrating and not self.show_help:
                    height, width = frame.shape[:2]
                    cv2.putText(frame, "No face detected - please face the camera", 
                                (width // 2 - 180, height // 2),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, Config.COLOR_WARNING, 1)
                
                # Draw help overlay if active
                if self.show_help:
                    self.draw_help_overlay(frame)
                
                # Display frame
                cv2.imshow(Config.WINDOW_NAME, frame)
                
                # Handle key presses
                key = cv2.waitKey(1) & 0xFF
                
                if key == ord('q') or key == ord('Q'):
                    print("\nQuitting...")
                    break
                elif key == ord(' '):
                    if self.break_reminder_active:
                        self.break_reminder_active = False
                        self.last_break_reminder = time.time()
                        print("📖 Break reminder dismissed.")
                    if self.alarm_active:
                        self.alarm_active = False
                        self.alarm_cooldown = 90
                        self.alarm.stop()
                        print("🔕 Alarm dismissed.")
                elif key == ord('c') or key == ord('C'):
                    if not self.calibrator.is_calibrating:
                        self.calibrator.start()
                elif key == ord('p') or key == ord('P'):
                    self.pomodoro.toggle()
                    if self.pomodoro.is_active:
                        self.logger.stats['pomodoro_sessions'] += 1
                elif key == ord('+') or key == ord('='):
                    # Cycle to next Pomodoro preset
                    self.pomodoro.cycle_preset(1)
                elif key == ord('-') or key == ord('_'):
                    # Cycle to previous Pomodoro preset
                    self.pomodoro.cycle_preset(-1)
                elif key == ord('f') or key == ord('F'):
                    self.toggle_focus_mode()
                elif key == ord('r') or key == ord('R'):
                    self.reset_stats()
                elif key == ord('h') or key == ord('H'):
                    self.show_help = not self.show_help
                    if self.show_help:
                        print("📖 Help overlay opened. Press H to close.")
                    else:
                        print("📖 Help overlay closed.")
                
                self.frame_count += 1
        
        except KeyboardInterrupt:
            print("\nInterrupted by user.")
        
        finally:
            self.cleanup()
    
    def cleanup(self):
        print("\nCleaning up...")
        
        if self.cap is not None:
            self.cap.release()
        
        cv2.destroyAllWindows()
        
        if hasattr(self, 'face_landmarker'):
            self.face_landmarker.close()
        
        if hasattr(self, 'alarm'):
            self.alarm.cleanup()
        
        # Save session summary
        session_duration = time.time() - self.session_start
        minutes, seconds = divmod(int(session_duration), 60)
        hours, minutes = divmod(minutes, 60)
        
        end_stats = {
            'duration_seconds': session_duration,
            'frames_processed': self.frame_count,
            'final_ear_threshold': self.ear_threshold,
            'pomodoro_completed': self.pomodoro.sessions_completed
        }
        self.logger.save_summary(end_stats)
        
        print("\n" + "=" * 60)
        print("SESSION SUMMARY")
        print("=" * 60)
        print(f"  Duration: {hours:02d}:{minutes:02d}:{seconds:02d}")
        print(f"  Total blinks: {self.blink_count}")
        print(f"  Drowsy events: {self.drowsy_events}")
        print(f"  Pomodoro sessions: {self.pomodoro.sessions_completed}")
        print(f"  Average EAR: {self.logger.stats['avg_ear']:.3f}")
        print(f"  Frames processed: {self.frame_count}")
        print(f"  Log saved to: {self.logger.csv_path}")
        print("=" * 60)
        print("\nGoodbye! Get some rest if you're tired. 😴")


def main():
    try:
        detector = DrowsinessDetector()
        detector.run()
    except RuntimeError as e:
        print(f"Error: {e}")
        print("\nTroubleshooting tips:")
        print("  1. Make sure your webcam is connected")
        print("  2. Check if another application is using the webcam")
        print("  3. Try changing CAMERA_INDEX in the Config class")
        return 1
    except Exception as e:
        print(f"Unexpected error: {e}")
        import traceback
        traceback.print_exc()
        return 1
    return 0


if __name__ == "__main__":
    exit(main())
