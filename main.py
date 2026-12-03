import numpy as np
import cv2
from motpy import Detection, MultiObjectTracker
import time
import detector as det
import visualizer

ball = det.BallConfig(
    lower_color=np.array([100, 100, 180]),
    upper_color=np.array([115, 190, 255])
)

detector = det.BallDetector(ball)

# Create a multi object tracker to track the detected balls over time
tracker = MultiObjectTracker(dt=0.1)

img = cv2.imread("ball.webp")

if img is None:
    print("Error: Could not read the image.")
    exit()

for step in range(10):
    # Detect balls in the image
    rects = detector.detect(img)

    tracker.step(detections=[Detection(box=rect) for rect in rects])
    tracks = tracker.active_tracks()

    print('MOT tracker tracks %d objects' % len(tracks))
    print('first track box: %s' % str(tracks[0].box))

for rect in rects:
    img = visualizer.visualize_rect(img, rect)

cv2.imshow("Detected Balls", img)
cv2.waitKey(0)
cv2.destroyAllWindows()

print("Detection completed.")
