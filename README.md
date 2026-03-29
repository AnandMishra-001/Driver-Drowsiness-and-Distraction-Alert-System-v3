## Driver Monitor v3

A real-time drowsiness and microsleep detection system using MediaPipe, Kalman filters, and a time-based scoring algorithm. The system monitors eye behavior, head position, and yawning to detect early signs of driver fatigue and microsleeps.

### Features

- Threaded Camera
- Adaptive EAR Thresholding
- Microsleep detection

### Installation

1. Install dependencies:

   ```bash
   pip install opencv-python mediapipe pygame numpy gTTS
   ```

### Crucial Note: Download `face_landmarker.task`

This project requires MediaPipe’s `face_landmarker.task` model file. It is too large for standard git tracking in this repository.

You must:

1. Download `face_landmarker.task` from Google’s MediaPipe/Face Landmarker resources.
2. Place `face_landmarker.task` in the project root folder (the same folder as `driver_monitor.py`).

The script expects the file at:

```python
MODEL_PATH = "face_landmarker.task"
```

### Usage

Run the script from the project root:

```bash
python driver_monitor.py
```

Press `ESC` to quit.

