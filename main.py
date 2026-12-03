import numpy as np
import cv2
import detector as det
import visualizer

ball = det.BallConfig(
    lower_color=np.array([120, 0, 0]),
    upper_color=np.array([180, 80, 100])
)
detector = det.BallDetector(ball)

img = cv2.imread("ball.webp")

if img is None:
    print("Error: Could not read the image.")
    exit()

rects = detector.detect(img)

for rect in rects:
    img = visualizer.visualize_rect(img, rect)

cv2.imshow("Detected Balls", img)
cv2.waitKey(0)
cv2.destroyAllWindows()

print("Detection completed.")
