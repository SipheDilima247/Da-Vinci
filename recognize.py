import cv2
import numpy as np
import pickle
import os
import pandas as pd
from datetime import datetime
from insightface.app import FaceAnalysis
from scipy.spatial.distance import cosine
import pyttsx3  # Text-to-Speech

# Initialize InsightFace
app = FaceAnalysis(name='buffalo_l')
app.prepare(ctx_id=0, det_size=(640, 640))

# Initialize Text-to-Speech (offline)
engine = pyttsx3.init()
engine.setProperty('rate', 150)   # Speaking speed
engine.setProperty('volume', 0.9)

DATA_DIR = "data"
LOGS_DIR = "logs"
os.makedirs(LOGS_DIR, exist_ok=True)

# Load all enrolled users
known_faces = {}
for file in os.listdir(DATA_DIR):
    if file.endswith(".pkl"):
        with open(os.path.join(DATA_DIR, file), "rb") as f:
            data = pickle.load(f)
            known_faces[data["name"]] = np.array(data["embedding"])

print(f"✅ Loaded {len(known_faces)} people.")
print("Starting Smart Attendance System...\n")


def mark_attendance(name):
    today = datetime.now().strftime("%Y-%m-%d")
    log_file = os.path.join(LOGS_DIR, f"attendance_{today}.csv")

    now = datetime.now()
    timestamp_str = now.isoformat()

    # Prevent duplicate marking within 5 minutes
    if os.path.exists(log_file):
        try:
            df = pd.read_csv(log_file)
            if not df.empty and name in df["name"].values:
                last_entry = df[df["name"] == name].iloc[-1]
                last_time = pd.to_datetime(last_entry["timestamp"])
                if (now - last_time).total_seconds() < 300:  # 5 minutes
                    return False
        except:
            pass  # If CSV is corrupted, just continue

    # Mark attendance
    new_row = pd.DataFrame([{"name": name, "timestamp": timestamp_str}])
    if os.path.exists(log_file):
        new_row.to_csv(log_file, mode='a', header=False, index=False)
    else:
        new_row.to_csv(log_file, index=False)

    print(f"✅ Attendance marked: {name} at {now.strftime('%H:%M:%S')}")
    return True


# Real-time recognition loop
cap = cv2.VideoCapture(0)
print("🎥 Camera started. Press 'Q' to quit.\n")

last_spoken = {}  # To avoid repeating "Hello" too often

while True:
    ret, frame = cap.read()
    if not ret:
        break

    faces = app.get(frame)

    for face in faces:
        embedding = face.embedding
        box = face.bbox.astype(int)

        best_match = "Unknown"
        best_score = 0.0

        for name, known_emb in known_faces.items():
            similarity = 1 - cosine(embedding, known_emb)
            if similarity > best_score:
                best_score = similarity
                best_match = name

        # Display on screen
        color = (0, 255, 0) if best_score > 0.55 else (0, 165, 255)
        label = f"{best_match} ({best_score:.2f})"

        cv2.rectangle(frame, (box[0], box[1]), (box[2], box[3]), color, 2)
        cv2.putText(frame, label, (box[0], box[1] - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        # Responsive greeting + attendance
        if best_score > 0.55 and best_match != "Unknown":
            current_time = datetime.now()

            # Speak "Hello {name}" only once every 10 seconds per person
            if (best_match not in last_spoken or
                    (current_time - last_spoken[best_match]).total_seconds() > 10):

                # Use first name only for natural greeting
                greeting = f"Hello {best_match.split()[0]}"
                print(f"🗣️  {greeting}")
                engine.say(greeting)
                engine.runAndWait()

                last_spoken[best_match] = current_time

                # Mark attendance
                mark_attendance(best_match)

    cv2.imshow("Smart Attendance System - Press Q to quit", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("\nSystem stopped.")
