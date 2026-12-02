from datacalsses import dataclass
import numpy as np

@dataclass
class BallConfig:
    lower_color: np.ndarray
    upper_color: np.ndarray

class BallDetector:
    def __init__(self, ball: BallConfig):
        self.ball = ball

    def detect(img: np.ndarray):
        pass
        