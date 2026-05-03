import cv2
import numpy as np
from collections import deque
import mediapipe as mp
import urllib.request
import os
import speech_recognition as sr
import pyttsx3
import threading
import queue
import time

# ====================== CONFIG ======================
THICKNESS = 12

COLORS = {
    "red": (0, 0, 255),
    "green": (0, 255, 0),
    "blue": (255, 0, 0),
    "yellow": (0, 255, 255),
    "purple": (255, 0, 255),
    "cyan": (255, 255, 0),
    "white": (255, 255, 255),
    "orange": (0, 165, 255),
    "pink": (147, 20, 255),
    "black": (0, 0, 0)
}

current_color = (0, 255, 100)
# ===================================================

voice_queue = queue.Queue()
listening = True
engine = pyttsx3.init()


def speak(text):
    engine.say(text)
    engine.runAndWait()


def listen_voice():
    recognizer = sr.Recognizer()
    microphone = sr.Microphone()
    recognizer.energy_threshold = 350
    recognizer.pause_threshold = 0.7

    while listening:
        try:
            with microphone as source:
                audio = recognizer.listen(
                    source, timeout=1.5, phrase_time_limit=3)

            text = recognizer.recognize_google(audio).lower().strip()
            print(f"🎤 You said: {text}")

            if "color" in text:
                speak("What color should we use Spijo?")

                with microphone as source:
                    audio2 = recognizer.listen(
                        source, timeout=3, phrase_time_limit=2)

                color_text = recognizer.recognize_google(
                    audio2).lower().strip()
                print(f"🎨 Color heard: {color_text}")

                for color_name, color_value in COLORS.items():
                    if color_name in color_text:
                        voice_queue.put(color_value)
                        speak("Okay")
                        print(f"✅ Changed to {color_name.upper()}")
                        break
                else:
                    speak("Sorry, I didn't catch that color")
        except:
            time.sleep(0.1)


# ====================== MediaPipe Setup ======================
model_path = "hand_landmarker.task"
if not os.path.exists(model_path):
    print("Downloading model...")
    urllib.request.urlretrieve(
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
        model_path)

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

landmarker = HandLandmarker.create_from_options(
    HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path),
        running_mode=VisionRunningMode.IMAGE,
        num_hands=1,
        min_hand_detection_confidence=0.65
    )
)

cap = cv2.VideoCapture(0)
trail = deque(maxlen=None)   # No limit → drawing stays until cleared

# Start voice thread
voice_thread = threading.Thread(target=listen_voice, daemon=True)
voice_thread.start()

speak("Persistent drawing mode activated")

print("\n🎨 Persistent Air Writing Ready!")
print("Say 'color' to change color")
print("C = Clear drawing | S = Save | Q = Quit\n")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    results = landmarker.detect(mp_image)

    fingertip = None
    if results.hand_landmarks:
        hand = results.hand_landmarks[0]
        h, w, _ = frame.shape

        for lm in hand:
            cv2.circle(frame, (int(lm.x*w), int(lm.y*h)), 4, (255, 100, 0), -1)

        tip = hand[8]
        fingertip = (int(tip.x * w), int(tip.y * h))
        trail.append(fingertip)

    # Apply voice color change
    try:
        while not voice_queue.empty():
            current_color = voice_queue.get_nowait()
    except:
        pass

    # Draw persistent trail
    if len(trail) > 1:
        points = np.array(list(trail), dtype=np.int32)
        cv2.polylines(frame, [points], False, current_color,
                      thickness=THICKNESS, lineType=cv2.LINE_AA)

    # UI
    cv2.putText(frame, "Say 'color' to change", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    if fingertip:
        cv2.putText(frame, "DRAWING", (10, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.1, current_color, 2)

    cv2.imshow("Persistent Voice Air Writing", frame)

    key = cv2.waitKey(1) & 0xFF
    if key in (ord('c'), ord('C')):
        trail.clear()
        print("🧹 Canvas cleared")
    elif key in (ord('s'), ord('S')):
        cv2.imwrite(f"drawing_{int(time.time())}.png", frame)
        speak("Saved")
        print("💾 Drawing saved!")
    elif key in (ord('q'), ord('Q')):
        listening = False
        speak("Goodbye")
        break

cap.release()
cv2.destroyAllWindows()
