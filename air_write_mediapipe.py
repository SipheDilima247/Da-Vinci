import cv2
import mediapipe as mp
import numpy as np
from collections import deque

# Initialize MediaPipe
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

cap = cv2.VideoCapture(0)
trail = deque(maxlen=60)  # Smoother longer trail

print("🎨 MediaPipe Air Writing Ready")
print("Index finger up to draw")
print("C = Clear drawing | Q = Quit\n")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb_frame)

    fingertip = None

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            # Draw the hand skeleton
            mp_draw.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS,
                mp_drawing_styles.get_default_hand_landmarks_style(),
                mp_drawing_styles.get_default_hand_connections_style()
            )

            # Index finger tip (landmark 8)
            h, w, _ = frame.shape
            index_tip = hand_landmarks.landmark[8]
            fingertip = (int(index_tip.x * w), int(index_tip.y * h))
            trail.append(fingertip)

    # Draw trail
    if len(trail) > 1:
        points = np.array(list(trail), dtype=np.int32)
        cv2.polylines(frame, [points], False, (0, 255, 0),
                      thickness=8, lineType=cv2.LINE_AA)

    # Status
    if fingertip:
        cv2.putText(frame, "Drawing ✍️", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    else:
        cv2.putText(frame, "Show hand - Index finger pointed",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    cv2.imshow("MediaPipe Air Writing", frame)

    key = cv2.waitKey(1) & 0xFF
    if key in (ord('c'), ord('C')):
        trail.clear()
        print("Trail cleared")
    elif key in (ord('q'), ord('Q')):
        break

cap.release()
cv2.destroyAllWindows()
