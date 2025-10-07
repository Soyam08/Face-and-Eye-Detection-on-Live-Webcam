"""
face_eye_detection.py
Real-time face and eye detection using OpenCV Haar Cascades.
Press:
  q -> quit
  s -> save snapshot image
  r -> toggle video recording
"""

import cv2
import time
import os

# --- Config ---
FACE_CASCADE = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
EYE_CASCADE  = cv2.data.haarcascades + "haarcascade_eye.xml"
OUTPUT_DIR   = "samples"
CAM_INDEX    = 0  # change to 1/2 if your webcam is on another index

os.makedirs(OUTPUT_DIR, exist_ok=True)

# --- Load cascades and validate ---
face_cascade = cv2.CascadeClassifier(FACE_CASCADE)
eye_cascade  = cv2.CascadeClassifier(EYE_CASCADE)

if face_cascade.empty() or eye_cascade.empty():
    raise IOError("Could not load Haar cascade files. Check OpenCV install / cascade paths.")

# --- Open webcam ---
# On Windows you can try cv2.VideoCapture(CAM_INDEX, cv2.CAP_DSHOW) to reduce delay
cap = cv2.VideoCapture(CAM_INDEX)
if not cap.isOpened():
    raise IOError("Unable to open webcam. Check camera index and permissions.")

# Recording variables
recording = False
video_writer = None

# FPS measuring
prev_time = time.time()
frame_count = 0

print("Starting webcam. Press 'q' to quit, 's' to save a snapshot, 'r' to toggle recording.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame.")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    # Face detection - tune scaleFactor and minNeighbors as needed:
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5, minSize=(60, 60))

    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
        roi_gray = gray[y:y + h, x:x + w]
        roi_color = frame[y:y + h, x:x + w]

        # Eye detection inside face ROI
        eyes = eye_cascade.detectMultiScale(roi_gray, scaleFactor=1.1, minNeighbors=3, minSize=(15, 15))
        for (ex, ey, ew, eh) in eyes:
            cv2.rectangle(roi_color, (ex, ey), (ex + ew, ey + eh), (0, 255, 0), 2)

    # FPS calculation
    frame_count += 1
    if time.time() - prev_time >= 1.0:
        fps = frame_count / (time.time() - prev_time)
        prev_time = time.time()
        frame_count = 0
    else:
        fps = None

    # Display FPS
    if fps:
        cv2.putText(frame, f"FPS: {fps:.2f}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

    cv2.imshow("Face & Eye Detection", frame)

    # Handle recording
    if recording and video_writer is None:
        fourcc = cv2.VideoWriter_fourcc(*"XVID")
        h, w = frame.shape[:2]
        timestamp = int(time.time())
        out_path = os.path.join(OUTPUT_DIR, f"recording_{timestamp}.avi")
        video_writer = cv2.VideoWriter(out_path, fourcc, 20.0, (w, h))
        print(f"Recording started: {out_path}")

    if video_writer is not None:
        video_writer.write(frame)

    # Key handling
    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    elif key == ord("s"):
        ts = int(time.time())
        snap_path = os.path.join(OUTPUT_DIR, f"snapshot_{ts}.jpg")
        cv2.imwrite(snap_path, frame)
        print(f"Snapshot saved: {snap_path}")
    elif key == ord("r"):
        recording = not recording
        if not recording and video_writer is not None:
            video_writer.release()
            print("Recording stopped.")
            video_writer = None

# Clean up
if video_writer is not None:
    video_writer.release()
cap.release()
cv2.destroyAllWindows()
