# Face Recognition Attendance System

A desktop attendance application built with Python, OpenCV, Tkinter, and Pandas. It detects faces from a webcam feed using a Haar Cascade classifier, matches them against registered face images via template matching, and logs daily attendance to a CSV file.

## Features

- **Real-time face detection & recognition** using OpenCV Haar Cascade (`haarcascade_frontalface_default.xml`) and normalized template matching (`cv2.TM_CCOEFF_NORMED`, threshold `0.7`).
- **Tkinter GUI dashboard** (`attendance_gui.py`) with:
  - Live webcam feed with bounding boxes and recognized labels
  - Daily attendance list and total present counter
  - **Start Attendance**, **Stop Attendance**, **Register New Person**, and **Exit** controls
- **Standalone registration script** (`register_person.py`) to capture 5 grayscale `100×100` face images per person.
- **CSV attendance logging** (`Attendance.csv`) with columns `Roll No, Name, Date, Time` and duplicate prevention per day.
- **Privacy-friendly Git config** — captured face images in `Images/` are ignored via `.gitignore`.

## Requirements

- Python 3.x (Windows recommended — uses `cv2.CAP_DSHOW` for webcam capture)
- Webcam
- Python packages:
  - `opencv-python`
  - `pandas`
  - `numpy`
  - `pillow`
  - `tkinter` (bundled with standard Python installations)

Install the dependencies:

```bash
pip install opencv-python pandas numpy pillow
```

## Project Structure

```text
Face-Recognition-Attendance-System/
├── attendance_gui.py    # Main Tkinter GUI dashboard for attendance and registration
├── register_person.py   # Standalone CLI script to capture face images
├── Attendance.csv       # Recorded attendance logs (Roll No, Name, Date, Time)
├── hero.txt             # Viva questions and answers for the project
├── .gitignore           # Ignores Images/ so face photos are not committed
└── Images/              # Local folder for stored face images (created automatically, gitignored)
```

## Usage

### 1. Register a New Person

**Option A — Standalone script:**

```bash
python register_person.py
```

1. Enter the person's **name** and **roll number**.
2. Position your face in front of the webcam.
3. Press **`c`** to capture face images (5 required). Press **`q`** to cancel.
4. Images are saved to `Images/{rollno}_{name}_{count}.jpg`.

**Option B — From the GUI:**

Click **Register New Person** in the dashboard, enter the name and roll number, and click **Capture Images** until 5 images are captured.

> **Note:** Face images are saved locally inside `Images/` and excluded from Git by `.gitignore`. Avoid using underscores (`_`) in names or roll numbers, as filenames follow the `{rollno}_{name}_{index}.jpg` format.

### 2. Run Attendance Tracking

```bash
python attendance_gui.py
```

- Attendance starts automatically on launch.
- Recognized faces (`score >= 0.7`) are recorded once per day in `Attendance.csv` and displayed under **Today's Attendance**.
- Use the **Controls** panel to start/stop tracking, register a new person, or exit cleanly.

## How It Works

1. **Load known faces** — Reads grayscale `.jpg` images from `Images/`, resizes each to `100×100`, and groups them by `{rollno}_{name}`.
2. **Detect faces** — Converts webcam frames to grayscale and runs `face_cascade.detectMultiScale(...)`.
3. **Match faces** — Compares each detected face (`100×100`) against stored templates using `cv2.matchTemplate(..., cv2.TM_CCOEFF_NORMED)` with a `0.7` similarity threshold.
4. **Mark attendance** — Appends new entries to `Attendance.csv` if the roll number has not already been marked for the current date.

## Notes & Limitations

- Uses `cv2.CAP_DSHOW`, which is Windows-specific; on Linux/macOS, change `cv2.VideoCapture(0, cv2.CAP_DSHOW)` to `cv2.VideoCapture(0)`.
- Template matching is sensitive to lighting, pose, scale, and expression changes.
- Does not include anti-spoofing (liveness detection).
