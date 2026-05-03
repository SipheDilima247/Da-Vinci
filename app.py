import streamlit as st
import cv2
import numpy as np
import pickle
import os
import pandas as pd
from datetime import datetime
from ultralytics import YOLO

# ------------------ Config ------------------
st.set_page_config(page_title="Finger Drawing Art", layout="wide")
st.title("🎨 Finger Drawing Art System")
st.caption("Follow your finger • Draw on screen • Webcam Art")

@st.cache_resource(show_spinner=False)
def load_yolo_model():
    try:
        return YOLO("yolov8n-pose.pt")
    except Exception as e:
        st.error(f"Failed to load YOLO model: {e}")
        return None

model = load_yolo_model()


def detect_hands_yolo(frame):
    if model is None:
        return None, frame

    results = model(frame, conf=0.5, verbose=False)
    if not results or len(results) == 0:
        return None, frame

    detection = results[0]
    if not hasattr(detection, "keypoints") or detection.keypoints is None:
        return None, frame

    keypoints = detection.keypoints.xy
    if keypoints is None:
        return None, frame

    if hasattr(keypoints, "cpu"):
        keypoints = keypoints.cpu().numpy()
    if isinstance(keypoints, np.ndarray) and keypoints.ndim == 3:
        keypoints = keypoints[0]
    if keypoints.size == 0:
        return None, frame

    fingertip = tuple(keypoints[8].astype(int)) if keypoints.shape[0] > 8 else tuple(keypoints[-1].astype(int))
    for pt in keypoints:
        cv2.circle(frame, tuple(pt.astype(int)), 4, (0, 255, 0), -1)

    return fingertip, frame


DATA_DIR = "data"
LOGS_DIR = "logs"
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(LOGS_DIR, exist_ok=True)

# No enrolled faces needed for drawing
st.sidebar.success("🎨 Ready to draw!")

page = st.sidebar.radio("Navigation",
                        ["🏠 Home", "🎨 Finger Drawing", "📊 Saved Drawings", "⚙️ About"])

# ================== HOME ==================
if page == "🏠 Home":
    st.header("Welcome to Finger Drawing Art")
    st.info("Use your webcam to draw art by following your finger movements!")
    st.write("**How to use:**")
    st.write("- Go to Finger Drawing page")
    st.write("- Position your hand in front of the camera")
    st.write("- Move your index finger to draw")
    st.write("- The system will follow your fingertip and draw lines")

# ================== FINGER DRAWING ==================
elif page == "🎨 Finger Drawing":
    st.header("🎨 Finger Drawing Mode")
    
    # Initialize drawing canvas
    if 'canvas' not in st.session_state:
        st.session_state.canvas = np.zeros((480, 640, 3), dtype=np.uint8)
        st.session_state.canvas[:] = (255, 255, 255)  # White background
        st.session_state.drawing_points = []
        st.session_state.is_drawing = False
    
    col1, col2 = st.columns([3, 1])
    
    with col1:
        canvas_display = st.empty()
        canvas_display.image(st.session_state.canvas, channels="BGR", use_container_width=True)
    
    with col2:
        st.write("**Controls:**")
        if st.button("🗑️ Clear Canvas", key="clear_canvas"):
            st.session_state.canvas = np.zeros((480, 640, 3), dtype=np.uint8)
            st.session_state.canvas[:] = (255, 255, 255)
            st.session_state.drawing_points = []
            st.session_state.is_drawing = False
            canvas_display.image(st.session_state.canvas, channels="BGR", use_container_width=True)
        
        if st.button("💾 Save Drawing", key="save_drawing"):
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"drawing_{timestamp}.png"
            filepath = os.path.join(LOGS_DIR, filename)
            cv2.imwrite(filepath, st.session_state.canvas)
            st.success(f"Drawing saved as {filename}")
    
    # Camera and drawing logic
    col_draw, col_stop = st.columns([2, 1])
    
    with col_draw:
        if st.button("▶️ Start Drawing", type="primary", key="start_drawing"):
            st.session_state.drawing_active = True
            st.session_state.prev_point = None
    
    with col_stop:
        if st.button("⏹️ Stop Drawing", key="stop_drawing"):
            st.session_state.drawing_active = False
            st.session_state.prev_point = None
    
    if st.session_state.get("drawing_active", False):
        cap = cv2.VideoCapture(0)
        frame_placeholder = st.empty()
        status = st.empty()
        
        st.info("💡 **Tips:** Show your hand with the palm facing the camera, keep your finger visible, and move slowly for stable drawing.")
        
        while st.session_state.get("drawing_active", False):
            ret, frame = cap.read()
            if not ret:
                status.error("Cannot access webcam")
                break
            
            frame = cv2.flip(frame, 1)
            fingertip, frame_with_keypoints = detect_hands_yolo(frame)

            if fingertip is not None:
                if st.session_state.get("prev_point") is not None:
                    cv2.line(st.session_state.canvas, st.session_state.prev_point, fingertip, (0, 0, 255), 5)
                st.session_state.prev_point = fingertip
                cv2.circle(frame_with_keypoints, fingertip, 10, (0, 255, 0), -1)
                cv2.putText(frame_with_keypoints, "Drawing!", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                status.success("✅ Drawing... move your finger slowly")
            else:
                st.session_state.prev_point = None
                cv2.putText(frame_with_keypoints, "No hand detected", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                status.warning("⚠️ Show your hand clearly to the camera")

            frame_placeholder.image(frame_with_keypoints, channels="BGR", use_container_width=True)
            canvas_display.image(st.session_state.canvas, channels="BGR", use_container_width=True)
        
        cap.release()

# ================== SAVED DRAWINGS ==================
elif page == "📊 Saved Drawings":
    st.header("📊 Saved Drawings")
    if os.listdir(LOGS_DIR):
        files = sorted([f for f in os.listdir(LOGS_DIR)
                       if f.endswith(".png")], reverse=True)
        if files:
            selected = st.selectbox("Select Drawing", files)
            if selected:
                img_path = os.path.join(LOGS_DIR, selected)
                img = cv2.imread(img_path)
                st.image(img, channels="BGR", use_container_width=True)
                with open(img_path, "rb") as f:
                    st.download_button("Download PNG", f, selected, key="download_drawing")
        else:
            st.info("No saved drawings yet.")
    else:
        st.info("No saved drawings yet.")

# ================== ABOUT ==================
elif page == "⚙️ About":
    st.header("About")
    st.write("Finger tracking drawing system using YOLOv8 hand pose detection.")
    st.info("Move your index finger in front of the camera to draw art!")

st.caption("Finger Drawing Art System — Siphelele Dilima © 2024")
