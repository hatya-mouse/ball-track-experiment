from datacalsses import dataclass
import numpy as np
import cv2

@dataclass
class BallConfig:
    lower_color: np.ndarray
    upper_color: np.ndarray

class BallDetector:
    def __init__(self, ball: BallConfig):
        self.ball = ball

    def detect(self, img: np.ndarray) -> list[float]:
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, self.ball.lower_color, self.ball.upper_color)

        contours, _ = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

        ball_areas = []

        for contour in contours:
            area = cv2.contourArea(contour)
            # 小さい領域は除外する（ノイズ除去）
            if area > 100:
                ball_areas.append(area)

        return ball_areas
