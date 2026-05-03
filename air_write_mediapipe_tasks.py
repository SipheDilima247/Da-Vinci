import cv2
import numpy as np
from collections import deque
import mediapipe as mp
import urllib.request
import os

# Auto-download model if missing
model_path = "hand_landmarker.task"
if not os.path.exists(model_path):
    print("Downloading hand_landmarker.task (~5MB)...")
    url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
    urllib.request.urlretrieve(url, model_path)
    print("Download complete!")

# Rest of the code (same as before)
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=VisionRunningMode.IMAGE,
    num_hands=1,
    min_hand_detection_confidence=0.7,
    min_hand_presence_confidence=0.7
)

landmarker = HandLandmarker.create_from_options(options)

cap = cv2.VideoCapture(0)
trail = deque(maxlen=60)

print("🎨 MediaPipe Tasks Air Writing - Ready")
print("C = Clear | Q = Quit")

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

        # Draw landmarks
        h, w, _ = frame.shape
        for lm in hand_landmarks:
            x, y = int(lm.x * w), int(lm.y * h)
            cv2.circle(frame, (x, y), 4, (255, 0, 0), -1)

        # Index finger tip
        index_tip = hand_landmarks[8]
        fingertip = (int(index_tip.x * w), int(index_tip.y * h))
        trail.append(fingertip)

    if len(trail) > 1:
        points = np.array(list(trail), dtype=np.int32)
        cv2.polylines(frame, [points], False, (0, 255, 0), 8, cv2.LINE_AA)

    status = "Drawing ✍️" if fingertip else "Show hand (Index finger clear)"
    color = (0, 255, 0) if fingertip else (0, 0, 255)
    cv2.putText(frame, status, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    cv2.imshow("Air Writing", frame)

    key = cv2.waitKey(1) & 0xFF
    if key in (ord('c'), ord('C')):
        trail.clear()
    elif key in (ord('q'), ord('Q')):
        break

cap.release()
cv2.destroyAllWindows()
