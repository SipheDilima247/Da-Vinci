import cv2
import numpy as np
from collections import deque
from ultralytics import YOLO

model = YOLO("yolov8n-pose.pt")

cap = cv2.VideoCapture(0)
trail = deque(maxlen=40)

print("🎨 Air Writing - Try moving your hand slowly")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    results = model(frame, conf=0.25, verbose=False)   # Lower confidence

    fingertip = None

    if results and len(results) > 0 and results[0].keypoints is not None:
        kpts = results[0].keypoints.xy.cpu().numpy()
        if len(kpts) > 0 and kpts.shape[1] > 8:
            # Use index finger tip (keypoint 8)
            fingertip = tuple(map(int, kpts[0][8]))
            trail.append(fingertip)

    if len(trail) > 1:
        points = np.array(list(trail), dtype=np.int32)
        cv2.polylines(frame, [points], False, (0, 255, 0), 8, cv2.LINE_AA)

    status = "Hand Detected" if fingertip else "No detection - Move hand slowly"
    color = (0, 255, 0) if fingertip else (0, 0, 255)
    cv2.putText(frame, status, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    cv2.imshow("Air Writing", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('c') or key == ord('C'):
        trail.clear()
    elif key == ord('q') or key == ord('Q'):
        break

cap.release()
cv2.destroyAllWindows()
