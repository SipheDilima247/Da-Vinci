import cv2
import numpy as np
import os
from datetime import datetime
import pickle
from ultralytics import YOLO

DATA_DIR = "data"
os.makedirs(DATA_DIR, exist_ok=True)

# Load YOLOv8 hand pose model
try:
    model = YOLO("yolov8n-pose.pt")
    print("✅ YOLOv8 hand detection model loaded")
except Exception as e:
    print(f"⚠️ Model loading warning: {e}")
    model = None


def detect_hands_yolo(frame):
    if model is None:
        return None, None

    results = model(frame, conf=0.5)
    if not results or len(results) == 0:
        return None, None

    detections = results[0]
    if not hasattr(detections, 'keypoints') or detections.keypoints is None:
        return None, None

    keypoints = detections.keypoints
    if len(keypoints) == 0:
        return None, None

    # Get first hand's keypoints
    hand_kpts = keypoints[0]
    if hand_kpts.xy is None or len(hand_kpts.xy) == 0:
        return None, None

    # Get all keypoint coordinates
    kpts = hand_kpts.xy[0].cpu().numpy() if hasattr(hand_kpts.xy[0], 'cpu') else hand_kpts.xy[0]
    
    if len(kpts) == 0:
        return None, None

    # Find fingertip (index finger tip is usually keypoint 8)
    fingertip = tuple(kpts[8].astype(int)) if len(kpts) > 8 else tuple(kpts[0].astype(int))
    return fingertip, kpts


def identify_hand():
    print("=== Hand Identification (YOLOv8) ===")
    print("Show your hand to the webcam.")
    print("Press 's' to sample when the hand is detected, or 'q' to quit.")

    if model is None:
        print("❌ Error: Model not loaded")
        return

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Error: Could not open webcam")
        return

    sampled = False
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        fingertip, keypoints = detect_hands_yolo(frame)

        if keypoints is not None:
            # Draw keypoints
            for kpt in keypoints:
                cv2.circle(frame, tuple(kpt.astype(int)), 3, (0, 255, 0), -1)

        if fingertip is not None:
            cv2.circle(frame, fingertip, 10, (0, 255, 0), -1)
            cv2.putText(frame, "Hand detected", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        else:
            cv2.putText(frame, "No hand detected", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

        cv2.imshow("Hand Identification (YOLOv8) - Press 's' to save", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('s') and fingertip is not None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            sample_file = os.path.join(DATA_DIR, f"hand_sample_{timestamp}.pkl")
            sample_data = {
                "timestamp": datetime.now().isoformat(),
                "hand_present": True,
                "fingertip": fingertip,
                "keypoints": keypoints.tolist() if keypoints is not None else None,
            }
            with open(sample_file, "wb") as f:
                pickle.dump(sample_data, f)
            print(f"✅ Hand sample saved: {sample_file}")
            sampled = True
            break
        elif key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

    if not sampled:
        print("Stopped without saving a hand sample.")


if __name__ == "__main__":
    identify_hand()
