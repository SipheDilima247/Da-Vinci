# Da Vinci Vision System

A comprehensive computer vision application featuring face recognition, air writing, gesture control, and smart attendance tracking. Built with Python, OpenCV, MediaPipe, YOLO, and InsightFace.

Perfect for interactive art creation, biometric attendance systems, and gesture-based interfaces. Fully offline after initial setup.

---

## Features

### 🎨 Air Writing & Drawing
- Real-time finger tracking using webcam with YOLO pose detection and MediaPipe
- Draw art by moving your index finger in the air
- Voice-controlled drawing with color changes and commands
- Multiple drawing implementations (YOLO, MediaPipe, improved versions)
- Live camera feed with fingertip detection
- Save drawings as images

### 👤 Face Recognition & Attendance
- Smart attendance system using InsightFace face recognition
- User enrollment with face capture
- Real-time face detection and identification
- Automatic attendance logging with timestamps
- Prevents duplicate entries within 5-minute windows
- Text-to-speech feedback for recognition

### 🤖 Gesture & Hand Tracking
- Hand pose estimation and identification
- Multiple hand tracking algorithms
- Real-time keypoint detection
- Customizable confidence thresholds

### 🗣️ Voice Control
- Speech recognition integration
- Voice commands for drawing controls
- Color selection by voice
- Hands-free operation

### 🌐 Web Interface
- Modern Streamlit web application
- User-friendly interface
- Real-time video processing
- Cross-platform compatibility

---

## Requirements

- Python 3.10 or higher
- Webcam (built-in or external)
- Windows / macOS / Linux
- Good lighting for best results
- Microphone for voice control features

---

## Installation

1. **Clone or download the project**

2. **Create a virtual environment** (recommended):
   ```bash
   python -m venv venv
   ```

3. **Activate the virtual environment**:
   - Windows: `venv\Scripts\activate`
   - macOS/Linux: `source venv/bin/activate`

4. **Install dependencies**:
   ```bash
   pip install streamlit opencv-python numpy pandas ultralytics insightface scipy pyttsx3 mediapipe speechrecognition
   ```

5. **Download required models**:
   - YOLOv8 pose model (`yolov8n-pose.pt`) - included
   - MediaPipe hand landmarker task (`hand_landmarker.task`) - included
   - InsightFace models will download automatically

---

## Usage

### Web Application (Recommended)
1. Run the main application:
   ```bash
   streamlit run app.py
   ```
   Or use the provided batch file:
   ```bash
   run.bat
   ```

2. Open your browser to http://localhost:8501

3. Navigate through different features:
   - **Finger Drawing**: Air writing with finger tracking
   - **Attendance**: Face recognition and logging

### Individual Components

#### Face Enrollment
```bash
python enroll.py
```
Follow on-screen instructions to enroll new users.

#### Attendance Recognition
```bash
python recognize.py
```
Starts the attendance monitoring system.

#### Air Writing (Standalone)
```bash
python air_write.py
```
Basic air writing with YOLO.

```bash
python air_write_voice.py
```
Air writing with voice control.

---

## Project Structure

```
├── app.py                 # Main Streamlit web application
├── enroll.py              # Face enrollment script
├── recognize.py           # Face recognition and attendance
├── air_write.py           # Basic air writing (YOLO)
├── air_write_improved.py  # Improved air writing (MediaPipe)
├── air_write_voice.py     # Voice-controlled air writing
├── air_write_voice2.py    # Enhanced voice control version
├── air_write_mediapipe.py # MediaPipe-based air writing
├── hand_identify.py       # Hand identification utilities
├── hand_landmarker.task   # MediaPipe hand tracking model
├── yolov8n-pose.pt        # YOLOv8 pose estimation model
├── run.bat                # Windows startup script
├── data/                  # Face embeddings storage
├── logs/                  # Attendance logs (CSV files)
└── README.md             # This file
```

---

## How It Works

### Face Recognition
- Uses InsightFace for robust face detection and embedding extraction
- Compares face embeddings using cosine similarity
- Stores user data as pickle files in the `data/` directory
- Logs attendance with timestamps in `logs/` directory

### Air Writing
- **YOLO Method**: Uses YOLOv8 pose estimation to track hand keypoints
- **MediaPipe Method**: Uses MediaPipe Hands for precise finger tracking
- Tracks index finger tip (keypoint 8) movement
- Draws smooth trails following finger motion
- Voice integration allows color changes and commands

### Voice Control
- Uses SpeechRecognition library for audio input
- Supports various color commands (red, blue, green, etc.)
- Threaded processing for real-time voice commands
- Text-to-speech feedback using pyttsx3

---

## Configuration

- Adjust confidence thresholds in the code for different lighting conditions
- Modify trail lengths and drawing parameters in air writing scripts
- Configure voice recognition sensitivity in voice control modules
- Customize attendance logging intervals and duplicate prevention

---

## Troubleshooting

### Common Issues
- **Webcam not detected**: Ensure camera permissions and no other apps using it
- **Face recognition accuracy**: Improve lighting and face angles during enrollment
- **Voice commands not working**: Check microphone settings and background noise
- **Slow performance**: Lower confidence thresholds or use CPU-only mode

### Dependencies
If installation fails, try installing packages individually:
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
pip install insightface
```

---

## License

This project is open-source. Feel free to modify and distribute.

---

## Contributing

Contributions welcome! Please test changes across different environments and lighting conditions.
- Draws red lines on a virtual canvas following your finger's path
- Displays both the camera feed and the drawing canvas
- Save your artwork as PNG files

---

## Controls

- **Start Drawing**: Begins the camera and drawing session
- **Stop Drawing**: Ends the session (may require page refresh)
- **Clear Canvas**: Erases the current drawing
- **Save Drawing**: Saves the canvas as a timestamped PNG file

---

## Tips for Best Results

- Ensure good lighting on your hands
- Keep your hand steady and clearly visible
- Move slowly for smoother lines
- The system works best with one hand at a time

---

Built with ❤️ by Siphelele Dilima

## Installation

1. Clone or create the project folder:
   ```bash
   mkdir smart-attendance
   cd smart-attendance