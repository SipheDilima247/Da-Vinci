import cv2
import numpy as np
import pickle
import os
from insightface.app import FaceAnalysis
from datetime import datetime

# Initialize InsightFace
app = FaceAnalysis(name='buffalo_l')
app.prepare(ctx_id=0, det_size=(640, 640))  # Use -1 for CPU only if needed

DATA_DIR = "data"
os.makedirs(DATA_DIR, exist_ok=True)


def enroll_person(name):
    print(f"\n=== Enrolling {name} ===")
    print("Look straight at the camera.")
    print("Press 's' to capture face when ready, 'q' to cancel.\n")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Error: Could not open webcam")
        return

    face_embedding = None

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        faces = app.get(frame)

        for face in faces:
            box = face.bbox.astype(int)
            cv2.rectangle(frame, (box[0], box[1]),
                          (box[2], box[3]), (0, 255, 0), 2)
            cv2.putText(frame, "Press 'S' to capture", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        cv2.imshow("Enrollment - Press S to save", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('s') and len(faces) > 0:
            face_embedding = faces[0].embedding
            print("✅ Face captured successfully!")
            break
        elif key == ord('q'):
            print("❌ Enrollment cancelled.")
            break

    cap.release()
    cv2.destroyAllWindows()

    if face_embedding is not None:
        user_data = {
            "name": name,
            "embedding": face_embedding.tolist(),
            "enrolled_date": datetime.now().isoformat()
        }

        file_path = os.path.join(DATA_DIR, f"{name.replace(' ', '_')}.pkl")
        with open(file_path, "wb") as f:
            pickle.dump(user_data, f)

        print(f"🎉 {name} enrolled successfully!\n")
    else:
        print("❌ No face detected. Try again.\n")


# === Main Enrollment Loop ===
if __name__ == "__main__":
    print("=== Smart Attendance System - Enrollment ===")
    print("Enroll your 5 users one by one.\n")

    while True:
        name = input("Enter full name (or type 'done' to finish): ").strip()
        if name.lower() == 'done':
            break
        if name:
            enroll_person(name)

    print("\n✅ Enrollment complete! Now run: python recognize.py")
