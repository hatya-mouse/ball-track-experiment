import numpy as np
import cv2

def visualize_rect(img: np.ndarray, rect: tuple[int, int, int, int]):
    cv2.rectangle(img, (rect[0], rect[1]), (rect[0] + rect[2], rect[1] + rect[3]), (0, 255, 255), 2)
    return img
