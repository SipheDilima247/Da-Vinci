import cv2
import numpy as np
from collections import deque
import mediapipe as mp
import urllib.request
import os

# ====================== CONFIG ======================
TRAIL_LENGTH = 90          # Longer = smoother lines
THICKNESS = 12             # Line thickness
DRAW_COLOR = (0, 255, 100)  # Nice green
MIN_CONFIDENCE = 0.65
# ===================================================

# Auto-download model
model_path = "hand_landmarker.task"
if not os.path.exists(model_path):
    print("Downloading hand model (~5MB)... Please wait...")
    url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
    urllib.request.urlretrieve(url, model_path)
    print("✅ Model downloaded!")

# Initialize MediaPipe Tasks
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=VisionRunningMode.IMAGE,
    num_hands=1,
    min_hand_detection_confidence=MIN_CONFIDENCE,
    min_hand_presence_confidence=0.7
)

landmarker = HandLandmarker.create_from_options(options)

cap = cv2.VideoCapture(0)
trail = deque(maxlen=TRAIL_LENGTH)

print("🎨 Air Writing - Improved Version")
print("Commands:")
print("   C = Clear drawing")
print("   S = Save drawing as image")
print("   Q = Quit")
print("Move your index finger smoothly\n")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

    results = landmarker.detect(mp_image)

    fingertip = None

    if results.hand_landmarks and len(results.hand_landmarks) > 0:
        hand_landmarks = results.hand_landmarks[0]

        # Draw hand landmarks (optional - comment out if you don't want it)
        h, w, _ = frame.shape
        for lm in hand_landmarks:
            x = int(lm.x * w)
            y = int(lm.y * h)
            cv2.circle(frame, (x, y), 4, (255, 100, 0), -1)

        # Index finger tip
        index_tip = hand_landmarks[8]
        fingertip = (int(index_tip.x * w), int(index_tip.y * h))
        trail.append(fingertip)

    # Draw the trail
    if len(trail) > 1:
        points = np.array(list(trail), dtype=np.int32)
        cv2.polylines(frame, [points], False, DRAW_COLOR,
                      thickness=THICKNESS, lineType=cv2.LINE_AA)

    # Status text
    if fingertip:
        cv2.putText(frame, "Drawing ✍️", (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
    else:
        cv2.putText(frame, "Show hand - Index finger up", (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

    cv2.imshow("Air Writing - Improved", frame)

    key = cv2.waitKey(1) & 0xFF
    if key in (ord('c'), ord('C')):
        trail.clear()
        print("🧹 Drawing cleared")
    elif key in (ord('s'), ord('S')):
        timestamp = cv2.getTickCount()
        filename = f"air_drawing_{timestamp}.png"
        cv2.imwrite(filename, frame)
        print(f"💾 Drawing saved as {filename}")
    elif key in (ord('q'), ord('Q')):
        break

cap.release()
cv2.destroyAllWindows()
