# 😴 Drowsiness Detection System

A lightweight, rule-based drowsiness detection system for late-night study sessions. Uses your laptop webcam to detect eye closure and alert you when you're getting sleepy.

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![OpenCV](https://img.shields.io/badge/OpenCV-4.8+-green.svg)
![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10+-orange.svg)


## ✨ Features

- **Real-time Eye Tracking**: Uses MediaPipe FaceMesh for accurate eye landmark detection
- **Fatigue Score System**: Prevents false alarms with gradual fatigue tracking
- **Progressive Alerts**: Visual warning → Audio alarm (not annoying constant beeping)
- **Break Reminders**: Automatic reminder every 45 minutes
- **Blink Counter**: Tracks blinks during your session
- **Low CPU Usage**: ~15-20% CPU on most systems
- **No ML Models**: Rule-based detection using Eye Aspect Ratio (EAR)


## 🚀 Quick Start

### 1. Prerequisites

- Python 3.8 or higher
- Webcam
- macOS, Windows, or Linux

### 2. Installation

```bash
# Navigate to the project directory
cd /Users/sourjyabiswas/Documents/rowser

# Create a virtual environment (recommended)
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 3. Run the Application

```bash
python drowsiness_detector.py
```


## 🎮 Controls

| Key | Action |
|-----|--------|
| `Q` | Quit the application |
| `SPACE` | Dismiss break reminder / Silence alarm |


## ⚙️ Configuration

All settings are in the `Config` class at the top of `drowsiness_detector.py`:

### Camera Settings

```python
CAMERA_INDEX = 0          # Change if you have multiple cameras
FRAME_WIDTH = 640         # Resolution (lower = better performance)
FRAME_HEIGHT = 480
TARGET_FPS = 30
```

### Detection Sensitivity

```python
EAR_THRESHOLD = 0.22      # Eye closure threshold
                          # Lower = more sensitive (more false positives)
                          # Higher = less sensitive (might miss drowsiness)
                          # Typical range: 0.18 - 0.28
```

**How to calibrate EAR_THRESHOLD:**
1. Run the app and watch the "EAR" value in the top-right corner
2. With eyes normally open, note the EAR value (usually 0.25-0.35)
3. Close your eyes halfway and note the EAR value
4. Set threshold between these two values (usually 0.20-0.24 works well)

### Fatigue Scoring

```python
FATIGUE_INCREMENT = 1.0   # How fast fatigue builds (eyes closed)
FATIGUE_DECREMENT = 0.5   # How fast fatigue recovers (eyes open)
WARNING_THRESHOLD = 8     # Show "Getting sleepy" warning
ALARM_THRESHOLD = 15      # Play audio alarm
```

### Break Reminders

```python
BREAK_INTERVAL_MINUTES = 45  # Reminder interval
```


## 🧠 How It Works

### Eye Aspect Ratio (EAR)

The system uses the Eye Aspect Ratio formula to detect eye closure:

```
EAR = (|p2 - p6| + |p3 - p5|) / (2 × |p1 - p4|)
```

Where:
- `p1, p4` = horizontal eye corners
- `p2, p3, p5, p6` = vertical eye points

**EAR drops significantly when eyes close:**
- Open eyes: ~0.25-0.35
- Closed eyes: ~0.05-0.15

### Fatigue Score Logic

Instead of triggering alerts on single eye closures (which would catch normal blinks), the system uses a fatigue score:

1. **Eyes closed** → Score increases by 1
2. **Eyes open** → Score decreases by 0.5
3. **Score never goes below 0**

This means:
- **Normal blinks** (< 0.5 seconds) → minimal score increase
- **Micro-sleeps** (2+ seconds) → significant score increase
- **Prolonged drowsiness** → triggers alerts

### Alert Levels

| Fatigue Score | Alert |
|--------------|-------|
| 0-8 | ✅ Normal (green) |
| 8-15 | ⚠️ Warning text "Getting sleepy..." |
| 15+ | 🔴 Audio alarm + flashing border |


## 📊 Performance Tips

1. **Ensure good lighting** - The system works best with even lighting on your face
2. **Position yourself properly** - Keep your face clearly visible to the camera
3. **Close unnecessary apps** - This helps maintain consistent performance
4. **Use a stable surface** - Camera movement can affect detection


## 🔧 Troubleshooting

### "Could not open webcam"

1. Check if your webcam is connected
2. Close other apps that might be using the webcam
3. Try changing `CAMERA_INDEX` to `1` or `2` in the Config

### Too many false alarms

1. Increase `EAR_THRESHOLD` (try 0.25)
2. Increase `ALARM_THRESHOLD` (try 20)
3. Ensure your face is well-lit

### Not detecting drowsiness

1. Decrease `EAR_THRESHOLD` (try 0.18)
2. Decrease `ALARM_THRESHOLD` (try 12)
3. Check if your eyes are clearly visible to the camera

### Audio not working

- The system generates its own alarm sound programmatically
- If audio fails to initialize, visual alerts will still work
- Check your system audio settings


## 📁 Project Structure

```
rowser/
├── drowsiness_detector.py  # Main application
├── requirements.txt        # Python dependencies
└── README.md              # This file
```


## 🔬 Technical Details

- **Detection**: MediaPipe FaceMesh (468 facial landmarks)
- **Eye Tracking**: 12 landmarks (6 per eye)
- **Resolution**: 640×480 (configurable)
- **Target FPS**: 30
- **CPU Usage**: ~15-20%
- **Memory**: ~100-150 MB


## 📝 License

MIT License - Feel free to modify and use for personal purposes.


## 💡 Tips for Late Night Studying

1. **Use the break reminders** - Take a 5-10 minute break every 45 minutes
2. **Stay hydrated** - Keep water nearby
3. **Good lighting** - Both for detection and eye health
4. **If consistently drowsy** - Perhaps it's time to sleep! No amount of studying beats proper rest.


*Stay alert, study smart, and don't forget to rest! 💪📚*
