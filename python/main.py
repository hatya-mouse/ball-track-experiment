import numpy as np
import cv2
from motpy import Detection, MultiObjectTracker
from motpy.testing_viz import draw_detection, draw_track
import time
import detector as det

ball = det.BallConfig(
    lower_color=np.array([90, 60, 60]),
    upper_color=np.array([120, 230, 255])
)

detector = det.BallDetector(ball)

# Create a multi object tracker to track the detected balls over time
tracker = MultiObjectTracker(dt=0.1)

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_FPS, 60)
cap.set(cv2.CAP_PROP_AUTOFOCUS, 1)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print("Error: Could not read frame.")
        break

    # Detect balls in the image
    rects = detector.detect(frame)

    detections = [Detection(box=rect, score=0.9, class_id=1) for rect in rects]
    tracker.step(detections=detections)

    for detection in detections:
        draw_detection(frame, detection)

    for track in tracker.active_tracks():
        draw_track(frame, track)

    cv2.imshow('Ball Detection', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

print("Detection completed.")
