## Driver Monitor v3 🚗💤

An advanced, real-time driver safety application that uses Computer Vision to monitor fatigue levels and alert drivers to prevent accidents. This system focuses on high-fidelity detection through **MediaPipe Face Landmarking** and **Kalman Filter** signal smoothing.

-----

### ✨ Key Features

  * **Microsleep Detection:** Differentiates between natural blinks and dangerous microsleeps by tracking sustained eye closure durations.
  * **Adaptive EAR Thresholding:** The system automatically calibrates the Eye Aspect Ratio (EAR) during the first 5 seconds to adjust for unique eye shapes and lighting conditions.
  * **Time-Based Drowsiness Scoring:** Uses a sliding 8-second window to measure sustained eye closure, ensuring the system is immune to standard blinking patterns.
  * **Multi-Factor Alerts:** Detects yawning (Mouth Aspect Ratio), repeated head nodding, and driver distraction (head orientation).
  * **Threaded Performance:** Utilizes a dedicated camera thread to ensure a lag-free 30 FPS experience by decoupling frame acquisition from model processing.
  * **Priority-Based Audio:** Features an intelligent audio mixer that prioritizes critical alerts (like microsleeps) over minor alerts (like yawning).

-----

### 🛠️ Tech Stack

  * **Vision:** MediaPipe (Face Landmarker), OpenCV
  * **Audio:** Pygame, gTTS (Google Text-to-Speech)
  * **Data Science:** NumPy, Kalman Filtering
  * **Threading:** Python `threading` for high-performance stream handling

-----

### 🚀 Installation & Setup

1.  **Clone the repository:**

    ```bash
    git clone https://github.com/YOUR_USERNAME/driver-monitor-v3.git
    cd driver-monitor-v3
    ```

2.  **Install dependencies:**

    ```bash
    pip install opencv-python mediapipe pygame numpy gTTS
    ```

3.  **Download the Model File:**

      * Download the `face_landmarker.task` file from the [MediaPipe Solutions](https://www.google.com/search?q=https://developers.google.com/mediapipe/solutions/vision/face_landmarker%23models) page.
      * Place the file in the root directory of this project.

-----

### 🚦 Usage

1.  **Run the monitor:**
    ```bash
    python driver_monitor.py
    ```
2.  **Calibration:** Look straight at the camera for the first **5 seconds** while the system establishes your baseline "eyes open" EAR.
3.  **Indicators:**
      * **Green/Yellow/Red Bar:** Represents your current EAR relative to the threshold.
      * **Drowsy %:** Represents the accumulated fatigue score in the current time window.
4.  **Exit:** Press the `ESC` key at any time to end the session.

-----

### 📂 Project Structure

  * `driver_monitor.py`: The main application logic.
  * `test_cam.py`: A utility script to verify your camera hardware connection.
  * `face_landmarker.task`: The MediaPipe model file (User must provide).
  * `*.mp3`: Auto-generated alert sounds created on the first run.

-----
